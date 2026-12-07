"""S4 run-2 diagnosis, founder tests (a)-(c) (2026-12-02). Pod only, numbers only.

(a) No peek: on a held-out window, change the model-audio and text input of the
    frame being predicted (and, separately, of all later frames). The predictions
    for that frame and every earlier frame (text logits; head velocity at h=0,
    t=0.5, fixed noise, guidance 1) must not move. A positive control shows the
    change does reach the next prediction. Run 2 best adapter and base.
(b) Block vs step by step: the same held-out input once as one block (the
    training forward) and once frame by frame through the server's streaming
    calls (``model.embed`` + ``model(emb, cache)`` after a chunked prefill, as
    ``DuplexSession``). Text logits and head output per frame; LoRA modules
    called per streaming step and per block forward.
(c) Late words: in the D9 grid of the training stretch (lead 1, EOP before),
    the text tokens whose frame lies after their word's audio onset, and after
    its audio end; a histogram of the lateness in frames.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from haruseq.grid import frame_of, segments

REL_DIVERGE = 0.05  # relative L2 difference of the hidden state counted as "diverged"
PREFILL_CHUNK = 512  # haru.session._PREFILL_CHUNK


# ---- (c) late words (pure) --------------------------------------------------------

def token_frames(words, n_frames: int, lead: int, eop: str, pause_min: float = 0.4):
    """Frame and word index of every word token, placed exactly as ``text_grid``."""
    frames, word_idx = [], []
    order = sorted(range(len(words)), key=lambda i: words[i].start)
    index = {id(words[i]): i for i in order}
    cursor = 0
    for seg in segments(words, pause_min):
        due = frame_of(seg[0].start) - lead
        e = max(due - 1 if eop == "before" else due, cursor)
        cursor = e + 1
        for w in seg:
            cursor = max(cursor, frame_of(w.start) - lead)
            for _ in w.ids:
                if cursor < n_frames:
                    frames.append(cursor)
                    word_idx.append(index[id(w)])
                cursor += 1
    return np.array(frames, np.int64), np.array(word_idx, np.int64)


def lateness(words, frames, word_idx, stretch) -> dict:
    a, b = stretch
    inside = (frames >= a) & (frames < b)
    fr, wi = frames[inside], word_idx[inside]
    onset = np.array([frame_of(words[i].start) for i in wi], np.int64)
    end = np.array([frame_of(words[i].end) for i in wi], np.int64)
    late = fr - onset
    n = int(len(fr))
    hist = {"<=0": int((late <= 0).sum()), "1": int((late == 1).sum()), "2": int((late == 2).sum()),
            "3-5": int(((late >= 3) & (late <= 5)).sum()), "6+": int((late >= 6).sum())}
    return {"tokens": n, "after_onset": int((late > 0).sum()),
            "after_onset_share": float((late > 0).mean()) if n else None,
            "after_end": int((fr > end).sum()), "after_end_share": float((fr > end).mean()) if n else None,
            "max_late_frames": int(late.max()) if n else None, "hist": hist}


def first_beyond(rel, threshold: float):
    idx = np.nonzero(np.asarray(rel) > threshold)[0]
    return int(idx[0]) if len(idx) else None


# ---- pod ---------------------------------------------------------------------------

def _say(obj) -> None:
    print(json.dumps(obj), flush=True)


def _readout(model, hidden, noise):
    """Text logits and head velocity (h=0, t=0.5, guidance 1) for hidden ``[T, H]``."""
    import torch

    head = model.head
    cond = head.cond_proj(hidden.to(model.dtype))
    g = torch.ones(hidden.shape[0], device=hidden.device)
    v = head.velocity((0.5 * noise[: hidden.shape[0]]).to(model.dtype), cond, 0.5, 0.0, g).float()
    return model.logits(hidden).float(), v


def _block(model, seq):
    import torch

    def t(x, dt=None):
        return torch.as_tensor(np.asarray(x), device=model.device, dtype=dt)[None]

    emb = model.embed(t(seq.tokens, torch.long), t(seq.model_latents, torch.float32),
                      t(seq.user_latents, torch.float32), t(seq.model_mask), t(seq.user_mask))
    return model.lm(inputs_embeds=emb, use_cache=False).last_hidden_state[0]


def no_peek(model, seq, frame: int, noise) -> dict:
    """Max |change| of the predictions for frames <= ``frame`` when the inputs of
    ``frame`` (case "frame") or of all later frames (case "later") change."""
    from haruseq.sequence import Streams

    s = seq.start
    pos = s + frame                       # input position of the frame being predicted
    upto = slice(s - 1, pos)              # predictors of frames 0..frame
    rng = np.random.default_rng(1)

    def changed(lo, hi):
        tok = seq.tokens.copy()
        lat = seq.model_latents.copy()
        tok[lo:hi] = rng.integers(1000, 50000, hi - lo)  # ordinary text tokens, all in the vocabulary
        lat[lo:hi] = lat[lo:hi] + 3.0 * rng.standard_normal(lat[lo:hi].shape).astype(np.float32)
        return Streams(tok, lat, seq.user_latents, seq.model_mask, seq.user_mask, start=s)

    base_l, base_v = _readout(model, _block(model, seq), noise)
    again_l, again_v = _readout(model, _block(model, seq), noise)
    out = {"repeat_noise": {"logits": float((again_l - base_l).abs().max()), "head": float((again_v - base_v).abs().max())}}
    for case, (lo, hi) in {"frame": (pos, pos + 1), "later": (pos + 1, len(seq))}.items():
        cl, cv = _readout(model, _block(model, changed(lo, hi)), noise)
        out[case] = {"logits": float((cl[upto] - base_l[upto]).abs().max()),
                     "head": float((cv[upto] - base_v[upto]).abs().max())}
        if case == "frame":  # positive control: the next prediction must see the change
            out[case]["next_logits"] = float((cl[pos] - base_l[pos]).abs().max())
            out[case]["next_head"] = float((cv[pos] - base_v[pos]).abs().max())
    return out


def lora_counter(model):
    """Forward hooks on every LoRA-wrapped layer; returns (counts dict, remove fn)."""
    from peft.tuners.tuners_utils import BaseTunerLayer

    counts = {}
    hooks = []
    for name, m in model.lm.named_modules():
        if isinstance(m, BaseTunerLayer):
            counts[name] = 0

            def hook(mod, inp, out, name=name):
                counts[name] += 1
            hooks.append(m.register_forward_hook(hook))
    return counts, lambda: [h.remove() for h in hooks]


def block_vs_stream(model, seq, n_frames: int, noise) -> dict:
    """Training block forward vs the server's streaming calls on the same inputs."""
    import torch

    s = seq.start
    n = min(n_frames, len(seq) - s)
    counts, remove = lora_counter(model)
    block = _block(model, seq)[s - 1:s - 1 + n]      # predictors of frames 0..n-1
    per_block = dict(counts)
    for k in counts:
        counts[k] = 0

    def t(x, dt=None):
        return torch.as_tensor(np.asarray(x), device=model.device, dtype=dt)[None]

    cache = model.new_cache()
    hidden = None
    for a in range(0, s, PREFILL_CHUNK):      # prefill as DuplexSession.start
        b = min(s, a + PREFILL_CHUNK)
        emb = model.embed(t(seq.tokens[a:b], torch.long), t(seq.model_latents[a:b], torch.float32),
                          t(seq.user_latents[a:b], torch.float32), t(seq.model_mask[a:b]), t(seq.user_mask[a:b]))
        hidden = model(emb, cache)[:, -1]
    stream = [hidden[0]]
    for k in counts:
        counts[k] = 0
    step_calls = []
    for f in range(n - 1):                    # then one position per frame, as DuplexSession.step
        p = s + f
        emb = model.embed(t(seq.tokens[p:p + 1], torch.long), t(seq.model_latents[p:p + 1], torch.float32),
                          t(seq.user_latents[p:p + 1], torch.float32))
        before = sum(counts.values())
        stream.append(model(emb, cache)[0, -1])
        step_calls.append(sum(counts.values()) - before)
    called_in_step = sum(1 for v in counts.values() if v > 0)
    remove()
    stream = torch.stack(stream)
    bl, bv = _readout(model, block, noise)
    sl, sv = _readout(model, stream, noise)
    rel = ((stream.float() - block.float()).norm(dim=-1) / block.float().norm(dim=-1)).cpu().numpy()
    dl = (sl - bl).abs()
    dv = (sv - bv).abs()
    return {"frames": n, "lora_modules": len(counts),
            "lora_calls_block": int(sum(per_block.values())),
            "lora_modules_called_block": sum(1 for v in per_block.values() if v > 0),
            "lora_calls_per_step": [int(min(step_calls)), int(max(step_calls))] if step_calls else None,
            "lora_modules_called_stream": called_in_step,
            "logits_max": float(dl.max()), "logits_mean": float(dl.mean()),
            "head_max": float(dv.max()), "head_mean": float(dv.mean()),
            "hidden_rel_max": float(rel.max()), "hidden_rel_mean": float(rel.mean()),
            "first_diverged_frame": first_beyond(rel, REL_DIVERGE), "threshold_rel": REL_DIVERGE}


def main(argv=None) -> None:
    import torch
    from haru import load_model

    from haruseq.cache import _write
    from haruseq.grid import VARIANTS
    from haruseq.run import Word, haru_encoder, latent_stage, load_call, words_for

    from .diag import OTHER, OWN, zero_state
    from .lora import load_adapter, lora_state, set_lora_state
    from .prompt import load_prompt
    from .run import SPEAKERS, stretch_examples, stretches_for

    p = argparse.ArgumentParser()
    p.add_argument("recording_id")
    p.add_argument("--calls", default="/workspace/calls")
    p.add_argument("--s3", default="/workspace/s3")
    p.add_argument("--out", default="/workspace/s4")
    p.add_argument("--model-dir", default="/workspace/models/Haru-4B")
    p.add_argument("--frames", type=int, default=300, help="held-out frames for (a) and (b)")
    a = p.parse_args(argv)
    if not (a.recording_id.isascii() and a.recording_id.isdigit()):
        p.error("recording_id must be digits only")
    t0 = time.time()
    base = Path(a.out) / a.recording_id
    summary = json.loads((base / "run2" / "results.json").read_text())
    cfg = summary["config"]
    best = base / "run2" / OWN / "best"

    model = load_model(a.model_dir)
    call = load_call(Path(a.calls) / a.recording_id)
    s3 = Path(a.s3) / a.recording_id
    lat = latent_stage(call, s3, haru_encoder(model))
    n = min(len(lat[s]) for s in SPEAKERS)
    stretches = stretches_for(call, n, cfg)
    res = {}

    # (c) late words, both directions, training stretch (and the whole call)
    v = VARIANTS[cfg["variant"]]
    res["late_words"] = {}
    for spk in SPEAKERS:
        words = [Word(w["start"], w["end"], model.tokenizer.encode(" " + w["word"], add_special_tokens=False).ids)
                 for w in words_for(call, s3, spk)]
        frames, word_idx = token_frames(words, n, v["lead"], v["eop"])
        res["late_words"][spk] = {"train": lateness(words, frames, word_idx, stretches[0]),
                                  "call": lateness(words, frames, word_idx, (0, n)),
                                  "tokens_per_word": float(np.mean([len(w.ids) for w in words]))}
        _say({"test": "c", "speaker": spk, **res["late_words"][spk]["train"]})

    # (a) and (b): run-2 best adapter and base, first frames of the held-out stretch
    prefix = load_prompt(best)
    _, held, _ = stretch_examples(model, call, s3, lat, OWN, prefix, stretches, cfg)
    ex = held[0]
    seq = ex.sequence(model.codec.config.latent_std, 0)
    keep = seq.start + a.frames
    from haruseq.sequence import Streams
    seq = Streams(seq.tokens[:keep], seq.model_latents[:keep], seq.user_latents[:keep], seq.model_mask[:keep],
                  seq.user_mask[:keep], start=seq.start)
    g = torch.Generator(device=model.device).manual_seed(0)
    noise = torch.randn(keep, model.config.latent_dim, device=model.device, generator=g)  # one row per position
    load_adapter(model, best, merge=False)
    model.requires_grad_(False)
    model.lm.eval()
    states = {"run2_best": lora_state(model)}
    states["base"] = zero_state(states["run2_best"])
    res["no_peek"], res["block_vs_stream"] = {}, {}
    with torch.no_grad():
        for name in ("run2_best", "base"):
            set_lora_state(model, states[name])
            res["no_peek"][name] = no_peek(model, seq, a.frames // 2, noise)
            _say({"test": "a", "model": name, **res["no_peek"][name]})
            res["block_vs_stream"][name] = block_vs_stream(model, seq, a.frames, noise)
            _say({"test": "b", "model": name, **res["block_vs_stream"][name]})
    res["minutes"] = round((time.time() - t0) / 60, 1)
    out = base / "diag"
    _write(out / "diag_tests.json", json.dumps(res, indent=1).encode())
    _say({"done": True, "minutes": res["minutes"], "other": OTHER})


if __name__ == "__main__":
    main()
