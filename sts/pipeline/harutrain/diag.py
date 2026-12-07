"""S4 run-2 diagnosis (founder 2026-12-02): the speaker_a direction talking freely.

Pod only. Each model (base, recreated steps 50 and 100, run-2 best and last,
run-1 final) runs the live streaming path of the server (``haru.session.
DuplexSession`` with the training prompt patched in exactly as
``haru_s1.serve.use_training_prompt`` does) for 3 x 60 s of the held-out
stretch, with speaker_b's track as the microphone. The model's own channel is
generated freely.

The generated audio is call-derived: it is written with mode 600 under
``/workspace/s4/<id>/diag`` (mode 700) for the Whisper pass (``diag_asr``) and
stays on the volume. stdout and ``diag.json`` hold numbers only.

Voice activity is energy based: a 133 ms frame is active when its RMS is above
``SPEECH_DB``. The user channel uses the S2 speaker turns of the call.
"""
from __future__ import annotations

import argparse
import gc
import io
import json
import time
from pathlib import Path

import numpy as np

from haruseq.grid import FRAME_S, FRAME_SAMPLES, SAMPLE_RATE

DB_FLOOR = -100.0
SPEECH_DB = -40.0       # frame RMS above this counts as voice activity
SILENT_RUN = 2          # the model has stopped after this many quiet frames in a row
SEGMENT_S = 60.0
SEGMENT_OFFSETS_S = (0.0, 100.0, 200.0)  # into the 300 s held-out stretch
OWN, OTHER = "speaker_a", "speaker_b"


# ---- metrics (pure) --------------------------------------------------------------

def frame_db(audio, frame: int = FRAME_SAMPLES) -> np.ndarray:
    x = np.asarray(audio, np.float64)
    n = len(x) // frame
    rms = np.sqrt(np.mean(x[: n * frame].reshape(n, frame) ** 2, axis=1))
    with np.errstate(divide="ignore"):
        db = 20 * np.log10(rms)
    return np.maximum(np.nan_to_num(db, neginf=DB_FLOOR), DB_FLOOR)


def active_frames(intervals, start_s: float, n: int) -> np.ndarray:
    """Frame k covers [start + k*FRAME_S, ...); it is active if its centre is in an interval."""
    centre = start_s + (np.arange(n) + 0.5) * FRAME_S
    on = np.zeros(n, bool)
    for s, e in intervals:
        on |= (centre >= s) & (centre < e)
    return on


def overlap_share(model_on, user_on):
    user_on = np.asarray(user_on, bool)
    if not user_on.any():
        return None
    return float((np.asarray(model_on, bool) & user_on).sum() / user_on.sum())


def stop_times(model_on, user_on, run: int = SILENT_RUN) -> list:
    """For each user speech onset while the model speaks: seconds until the model is
    quiet for ``run`` frames in a row (None if it never is)."""
    model_on, user_on = np.asarray(model_on, bool), np.asarray(user_on, bool)
    out = []
    for i in range(1, len(user_on)):
        if not (user_on[i] and not user_on[i - 1] and model_on[i]):
            continue
        stop = None
        for j in range(i, len(model_on) - run + 1):
            if not model_on[j:j + run].any():
                stop = (j - i) * FRAME_S
                break
        out.append(stop)
    return out


def summarize_stops(times) -> dict:
    done = [t for t in times if t is not None]
    return {"interruptions": len(times), "stopped": len(done),
            "stopped_within_1s": sum(t <= 1.0 for t in done),
            "median_stop_s": float(np.median(done)) if done else None}


def bleed(own_audio, own_on, other_on) -> dict:
    """Energy of one speaker's track while only the other speaks, and during its own speech."""
    db = frame_db(own_audio)
    n = min(len(db), len(own_on), len(other_on))
    db, own_on, other_on = db[:n], np.asarray(own_on[:n], bool), np.asarray(other_on[:n], bool)
    only = other_on & ~own_on
    return {"other_only_frames": int(only.sum()),
            "own_db_other_only": float(db[only].mean()) if only.any() else None,
            "share_active_other_only": float((db[only] > SPEECH_DB).mean()) if only.any() else None,
            "own_db_own_speech": float(db[own_on].mean()) if own_on.any() else None}


def turn_metrics(audio, tokens, user_on, silent_ids) -> dict:
    db = frame_db(audio)
    n = min(len(db), len(tokens), len(user_on))
    model_on = db[:n] > SPEECH_DB
    text_on = np.array([t not in silent_ids for t in tokens[:n]])
    user_on = np.asarray(user_on[:n], bool)
    return {"frames": n, "model_active_share": float(model_on.mean()),
            "text_active_share": float(text_on.mean()), "overlap_share": overlap_share(model_on, user_on),
            "mean_db_active": float(db[:n][model_on].mean()) if model_on.any() else None,
            **summarize_stops(stop_times(model_on, user_on))}


# ---- pod run -------------------------------------------------------------------

def _say(obj) -> None:
    print(json.dumps(obj), flush=True)


def _states(model, adapters: dict) -> dict:
    """LoRA states read into the attached LoRA: {name: state} for each adapter folder."""
    import torch
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    from .lora import ADAPTER, lora_state

    out = {}
    for name, path in adapters.items():
        meta = json.loads((Path(path) / "adapter_config.json").read_text())
        want = model._s4_lora_config
        if (meta["r"], meta["lora_alpha"], sorted(meta["target_modules"])) != (
                want.r, want.lora_alpha, sorted(want.target_modules)):
            _say({"adapter": name, "skipped": "different LoRA config"})
            continue
        sd = load_file(Path(path) / "adapter.safetensors", device=str(model.device))
        res = set_peft_model_state_dict(model.lm, sd, adapter_name=ADAPTER)
        if [k for k in res.missing_keys if "lora_" in k] or res.unexpected_keys:
            _say({"adapter": name, "skipped": "keys do not fit"})
            continue
        out[name] = lora_state(model)
    torch.cuda.empty_cache()
    return out


def zero_state(state: dict) -> dict:
    """LoRA B = 0: the model is exactly the base model (S4 C1)."""
    return {k: (v.new_zeros(v.shape) if "lora_B" in k else v) for k, v in state.items()}


def generate(model, session_mod, user_audio: np.ndarray, seed: int):
    """The server's streaming path: start() on the (patched) prompt, then one step per
    user frame. Returns (model audio, text token ids, seconds per frame)."""
    cfg = session_mod.DuplexConfig(seed=seed)
    s = session_mod.DuplexSession(model, "", None, cfg)
    frames = [s.start()]
    n = len(user_audio) // FRAME_SAMPLES
    for k in range(n - 1):
        frames.append(s.step(user_audio[k * FRAME_SAMPLES:(k + 1) * FRAME_SAMPLES]))
    audio = np.concatenate([np.asarray(f.audio, np.float32).reshape(-1) for f in frames])
    return audio, [int(f.token) for f in frames], [float(f.seconds) for f in frames[1:]]


def main(argv=None) -> None:
    import torch
    from haru import load_model
    from haru import session as session_mod

    from haru_s1.serve import use_training_prompt
    from haruseq.cache import _write
    from haruseq.run import haru_encoder, latent_stage, load_call

    from .lora import _private_dir, attach, load_adapter, lora_state, set_lora_state
    from .prompt import load_prompt, prompt_sha
    from .run import SPEAKERS, stretch_examples, stretches_for
    from .train import evaluate, train

    p = argparse.ArgumentParser()
    p.add_argument("recording_id")
    p.add_argument("--calls", default="/workspace/calls")
    p.add_argument("--s3", default="/workspace/s3")
    p.add_argument("--out", default="/workspace/s4")
    p.add_argument("--model-dir", default="/workspace/models/Haru-4B")
    p.add_argument("--recreate", type=int, nargs="*", default=[50, 100],
                   help="steps to recreate with the run-2 seed (none: skip)")
    a = p.parse_args(argv)
    if not (a.recording_id.isascii() and a.recording_id.isdigit()):
        p.error("recording_id must be digits only")
    t0 = time.time()
    base = Path(a.out) / a.recording_id
    run2 = base / "run2"
    summary = json.loads((run2 / "results.json").read_text())
    cfg = summary["config"]
    best = run2 / OWN / "best"
    diag_dir = _private_dir(base / "diag")

    torch.manual_seed(cfg["seed"])  # as run 2: the LoRA init draws from this stream
    model = load_model(a.model_dir)
    call = load_call(Path(a.calls) / a.recording_id)
    s3 = Path(a.s3) / a.recording_id
    lat = latent_stage(call, s3, haru_encoder(model))
    n = min(len(lat[s]) for s in SPEAKERS)
    stretches = stretches_for(call, n, cfg)
    prefix = load_prompt(best)
    res = {"prompt_sha_ok": prompt_sha(prefix) == summary["directions"][OWN]["prompt"]["sha"],
           "stretches_s": {k: [round(f * FRAME_S, 1) for f in s] for k, s in zip(("train", "held"), stretches)}}
    _say({"step": "setup", **res})

    # recreated early checkpoints: same seed, data and settings as run 2, stopped early
    states, recreated = {}, {}
    steps = sorted(a.recreate or [])
    if steps:
        tr, held, kind = stretch_examples(model, call, s3, lat, OWN, prefix, stretches, cfg)
        std = model.codec.config.latent_std
        attach(model, cfg["r"], cfg["alpha"], cfg["dropout"])

        def ev(exs, seeds=tuple(cfg["eval_seeds"])):
            return evaluate(model, exs, kind, std, seeds)

        def on_best(step):
            if step in steps:
                states[f"step{step}"] = lora_state(model)

        def log(row):
            if "held" in row:
                recreated[row["step"]] = {"held_audio": round(row["held"]["audio_loss"], 5),
                                          "held_text_ce_word": round(row["held"]["text_ce_word"], 5)}
                _say({"step": row["step"], "recreated_held_audio": recreated[row["step"]]["held_audio"]})

        train(model, tr, std, lr=cfg["lr"], max_steps=max(steps), seed=cfg["seed"], grad_clip=cfg["grad_clip"],
              eval_every=cfg["eval_every"],
              eval_fn=lambda: {"train": ev(tr, tuple(cfg["train_curve_seeds"])), "held": ev(held)},
              select=lambda row: row["held"]["audio_loss"], patience=cfg["patience"], on_best=on_best, log=log)
        del tr, held
        gc.collect()
        torch.cuda.empty_cache()
    else:
        load_adapter(model, best, merge=False)
    res["recreated"] = recreated
    model.requires_grad_(False)
    model.lm.eval()

    adapters = {"run2_best": best, "run2_last": run2 / OWN / "last", "run1_final": base / OWN}
    states.update(_states(model, {k: v for k, v in adapters.items() if (v / "adapter.safetensors").exists()}))
    any_state = next(iter(states.values()))
    order = ["base", *[f"step{s}" for s in steps if f"step{s}" in states], "run2_best", "run2_last", "run1_final"]
    states["base"] = zero_state(any_state)

    # the server's prompt patch, then the server's streaming path
    use_training_prompt(session_mod, str(best))
    held_start_s = stretches[1][0] * FRAME_S
    other = call.track(OTHER)
    own = call.track(OWN)
    silent = {model.config.pad_token_id, model.config.eop_token_id}
    res["models"] = {}
    for name in order:
        if name not in states:
            continue
        set_lora_state(model, states[name])
        rows, secs = [], []
        for k, off in enumerate(SEGMENT_OFFSETS_S):
            s0 = held_start_s + off
            a0, a1 = round(s0 * SAMPLE_RATE), round((s0 + SEGMENT_S) * SAMPLE_RATE)
            user = np.ascontiguousarray(other[a0:a1], np.float32)
            audio, tokens, seconds = generate(model, session_mod, user, seed=k)
            user_on = active_frames(_turns(call, OTHER), s0, len(tokens))
            m = turn_metrics(audio, tokens, user_on, silent)
            m["frame_ms_mean"] = round(1000 * float(np.mean(seconds)), 1)
            rows.append(m)
            secs += seconds
            buf = io.BytesIO()
            np.save(buf, audio)
            _write(diag_dir / f"{name}_seg{k}.npy", buf.getvalue())
            _say({"model": name, "segment": k, **{x: (round(y, 4) if isinstance(y, float) else y)
                                                    for x, y in m.items()}})
        res["models"][name] = {"segments": rows, "frame_ms_mean": round(1000 * float(np.mean(secs)), 1),
                               "frame_ms_p95": round(1000 * float(np.percentile(secs, 95)), 1)}
        torch.cuda.empty_cache()

    # the real speaker_a track on the same segments, as a reference for the metrics
    ref_rows = []
    for k, off in enumerate(SEGMENT_OFFSETS_S):
        s0 = held_start_s + off
        a0, a1 = round(s0 * SAMPLE_RATE), round((s0 + SEGMENT_S) * SAMPLE_RATE)
        nf = (a1 - a0) // FRAME_SAMPLES
        user_on = active_frames(_turns(call, OTHER), s0, nf)
        own_on = active_frames(_turns(call, OWN), s0, nf)
        audio = np.ascontiguousarray(own[a0:a1], np.float32)
        m = turn_metrics(audio, [1 if o else 0 for o in own_on], user_on, {0})  # text: S2 turns
        ref_rows.append(m)
    res["models"]["call_speaker_a"] = {"segments": ref_rows}

    # bleed on the training stretch
    t0f, t1f = stretches[0]
    a0, a1 = t0f * FRAME_SAMPLES, t1f * FRAME_SAMPLES
    nf = t1f - t0f
    on = {s: active_frames(_turns(call, s), t0f * FRAME_S, nf) for s in SPEAKERS}
    tracks = {OWN: own, OTHER: other}
    res["bleed_train"] = {f"{s}_track": bleed(tracks[s][a0:a1], on[s], on[o])
                          for s, o in ((OWN, OTHER), (OTHER, OWN))}

    # sampler settings: live vs training loss
    hc = model.head.config
    res["sampler"] = {"live": {"steps": int(hc.num_steps), "h": 1.0 / int(hc.num_steps), "t_start": 0.0,
                               "guidance": float(session_mod.DuplexConfig().guidance_scale),
                               "interval_embed": float(hc.interval_embed),
                               "temperature": float(session_mod.DuplexConfig().temperature),
                               "top_k": int(session_mod.DuplexConfig().top_k)},
                      "training_loss": {"h": 0.0, "guidance": 1.0, "t": [0.1, 0.3, 0.5, 0.7, 0.9],
                                        "interval_embed": float(hc.interval_embed)}}
    res["minutes"] = round((time.time() - t0) / 60, 1)
    _write(diag_dir / "diag.json", json.dumps(res, indent=1).encode())
    _say({"done": True, "minutes": res["minutes"], "sampler": res["sampler"], "bleed_train": res["bleed_train"]})


def _turns(call, spk):
    return call.speech[spk]


if __name__ == "__main__":
    main()
