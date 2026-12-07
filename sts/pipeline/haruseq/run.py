"""S3 on the pod: teacher-force the frozen Haru-4B over one S2 call.

Two steps, each in its own Python environment, so the ASR models never share
GPU memory with Haru:

    /workspace/venv-s2/bin/python -m haruseq.run asr   <id>   # Whisper + wav2vec2
    /workspace/venv/bin/python    -m haruseq.run score <id>   # encode + 6 layouts x 2 directions x 5 seeds

Words and latents are call data: they stay under ``/workspace/s3/<id>/`` (mode
600) and are reused on the next run (C9). Only numbers reach stdout and
``results.json`` (C8, RunPod logs are Performance Data).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from audio_common.timemap import TimeMap
from audio_common.wav import read_wav

from .cache import _write, cached_json, cached_npy
from .coverage import coverage
from .grid import FRAME_SAMPLES, FRAME_S, SAMPLE_RATE, VARIANTS, CONTROLS, FALLBACK, Word, frame_of, text_grid
from .metrics import aggregate_seeds, frame_metrics, pick_winner
from .reference import pick_reference

SPEAKERS = ("speaker_a", "speaker_b")
PRESETS = {"speaker_a": "s1-1_speaker_a_hochdeutsch", "speaker_b": "s1-2_speaker_b_hochdeutsch"}
ASR_VERSION = "whisper-large-v3+w2v2-de-ctc/regions-v1"
CODEC_VERSION = "haru-7fe6b76/codecstream-450"
JOIN_GAP = 0.4  # C4: word spans closer than a segment pause count as one stretch
INPUT_SEED = {"model": 11, "user": 12}
SEEDS = range(5)  # option D: same noise seeds for every variant -> paired differences
REF_SEED = 7


@dataclass
class Call:
    dir: Path
    speech: dict          # speaker -> [(s, e)] in kept time
    duration: float       # kept seconds (track length)
    key: str              # S2 state keys + track sizes

    def track(self, spk: str) -> np.ndarray:
        x, sr = read_wav(self.dir / f"{spk}.wav")
        assert sr == SAMPLE_RATE, sr
        return x


def _sha(*parts) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:16]


def load_call(call_dir) -> Call:
    d = Path(call_dir)
    diar = json.loads((d / "state" / "diarize.json").read_text())
    clip = json.loads((d / "state" / "clip.json").read_text())
    tm = TimeMap([tuple(k) for k in clip["result"]["kept"]])
    turns = diar["result"]["turns"]
    speech = {s: tm.map_intervals([tuple(t) for t in turns[s]]) for s in SPEAKERS}
    sizes = [(d / f"{s}.wav").stat().st_size for s in SPEAKERS]
    n = (sizes[0] - 44) // 2  # 16-bit mono PCM after a 44-byte header
    return Call(d, speech, n / SAMPLE_RATE, _sha(diar["key"], clip["key"], sizes))


# ---- step 1: words (venv-s2) ---------------------------------------------------

def asr_stage(call: Call, out: Path, make_transcriber) -> dict:
    """Words per speaker (cached) -> numbers-only stats, also saved as asr_stats.json."""
    out = Path(out)
    tr = None
    stats = {}
    for spk in SPEAKERS:
        def fn(spk=spk):
            nonlocal tr
            tr = tr or make_transcriber()
            return tr.words(call.track(spk), call.speech[spk], call.duration)
        words = cached_json(out / f"words_{spk}.json", words_key(call, spk), fn)
        spans = [(w["start"], w["end"]) for w in words]
        shift = [abs(w["start"] - w["whisper_start"]) for w in words if w["aligned"]]
        stats[spk] = {
            "words": len(words),
            "aligned_share": round(len(shift) / len(words), 4) if words else 0.0,
            "median_align_shift_s": round(statistics.median(shift), 3) if shift else 0.0,
            "speech_s": round(sum(e - s for s, e in call.speech[spk]), 1),
            "coverage": round(coverage(spans, call.speech[spk], join_gap=JOIN_GAP), 4),
            "coverage_raw": round(coverage(spans, call.speech[spk]), 4),
        }
    _write(out / "asr_stats.json", json.dumps(stats, indent=1).encode())
    return stats


def words_key(call: Call, spk: str) -> str:
    return _sha(call.key, spk, ASR_VERSION)


def words_for(call: Call, out: Path, spk: str) -> list[dict]:
    """The cached words of ``spk``; refuses words made for another S2 state."""
    saved = json.loads((Path(out) / f"words_{spk}.json").read_text())
    if saved.get("key") != words_key(call, spk):
        raise ValueError(f"words_{spk}.json is stale: run the asr step again")
    return saved["result"]


# ---- step 2: latents + scoring (Haru venv) ----------------------------------------

def latent_stage(call: Call, out: Path, encode) -> dict:
    """Codec latent means per speaker track [n_frames, D], cached as .npz (mode 600)."""
    res = {}
    for spk in SPEAKERS:
        def fn(spk=spk):
            x = call.track(spk)
            return encode(x[: len(x) // FRAME_SAMPLES * FRAME_SAMPLES])
        res[spk] = cached_npy(Path(out) / f"latents_{spk}.npz", _sha(call.key, spk, CODEC_VERSION), fn)
    return res


def haru_encoder(model, chunk_frames: int = 450):
    """Causal streaming encode (as the live session hears the user), in chunks."""
    import torch
    from haru.models.vibevoice_codec import CodecStream

    def encode(x):
        st = CodecStream(model.codec, 1)
        step = chunk_frames * FRAME_SAMPLES
        parts = [st.encode(torch.from_numpy(np.ascontiguousarray(x[a:a + step]))[None])[0].float().cpu().numpy()
                 for a in range(0, len(x), step)]
        return np.concatenate(parts)
    return encode


def score_direction(model, call: Call, out: Path, lat: dict, own: str, card_text: str,
                    variants=VARIANTS, window: int = 2250, seeds=SEEDS) -> dict:
    import torch

    from .sequence import build_prefix, build_sequence, card_ids
    from .teacher import noisy, score_window, scored, windows

    other = next(s for s in SPEAKERS if s != own)
    pad, eop = model.config.pad_token_id, model.config.eop_token_id
    n = min(len(lat[own]), len(lat[other]))
    a, b = pick_reference(call.speech[own], call.speech[other], n * FRAME_S)
    x = call.track(own)[round(a * SAMPLE_RATE):round(b * SAMPLE_RATE)]
    g = torch.Generator(model.codec.device).manual_seed(REF_SEED)
    ref = model.codec.sample(model.codec.encode(torch.from_numpy(np.ascontiguousarray(x))), g)
    prefix = build_prefix(card_ids(model.tokenizer, card_text), ref[0].float().cpu().numpy(), pad, eop)
    ref_frames = (frame_of(a), frame_of(a) + round((b - a) / FRAME_S))

    tok = model.tokenizer
    words = [Word(w["start"], w["end"], tok.encode(" " + w["word"], add_special_tokens=False).ids)
             for w in words_for(call, out, own)]
    std = model.codec.config.latent_std
    mask = scored(n, ref_frames)
    res = {"_meta": {"frames": n, "prefix_len": len(prefix), "ref_start_s": round(a, 2),
                     "words": len(words), "tokens": int(sum(len(w.ids) for w in words)),
                     "seeds": list(seeds)}}
    inputs = {s: (noisy(lat[own][:n], std, 1000 * s + INPUT_SEED["model"]),
                  noisy(lat[other][:n], std, 1000 * s + INPUT_SEED["user"])) for s in seeds}
    for name, v in variants.items():
        t0 = time.time()
        ids, kind = text_grid(words, n, v["lead"], v["eop"], pad, eop)
        per_seed = []
        for s in seeds:
            m_in, u_in = inputs[s]
            parts = []
            for i, (wa, wb) in enumerate(windows(n, window)):
                seq = build_sequence(prefix, ids[wa:wb], m_in[wa:wb], u_in[wa:wb])
                parts.append(score_window(model, seq, lat[own][wa:wb], (pad, eop), seed=1000 * s + i))
            o = {k: np.concatenate([p[k] for p in parts])[mask] for k in parts[0]}
            per_seed.append(frame_metrics(o["logp_target"], kind[mask], o["pad_logit"], o["eop_logit"],
                                          o["argmax_ok"], o["audio_mse"]))
        res[name] = aggregate_seeds(per_seed)
        res[name]["seconds"] = round(time.time() - t0, 1)
        print(json.dumps({"direction": own, "variant": name,
                          **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in res[name].items()
                             if k != "audio_loss_seeds"}}),
              flush=True)
    return res


def cards(card_file) -> dict:
    from haru.prompt import card_templates, render_card

    presets = json.loads(Path(card_file).read_text())
    tpl = card_templates()["templates"]["de"]
    return {spk: render_card(presets[p], tpl) for spk, p in PRESETS.items()}


def score_stage(call: Call, out: Path, model_dir: str, card_file: str) -> dict:
    from haru import load_model

    t0 = time.time()
    model = load_model(model_dir)
    lat = latent_stage(call, out, haru_encoder(model))
    card = cards(card_file)
    per_dir = {spk: score_direction(model, call, out, lat, spk, card[spk]) for spk in SPEAKERS}
    results = {v: {spk: per_dir[spk][v] for spk in SPEAKERS} for v in VARIANTS}
    win = pick_winner(results, CONTROLS, FALLBACK)
    summary = {"results": results, "meta": {s: per_dir[s]["_meta"] for s in SPEAKERS},
               "winner": win, "minutes": round((time.time() - t0) / 60, 1)}
    _write(Path(out) / "results.json", json.dumps(summary, indent=1).encode())
    return summary


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["asr", "score"])
    p.add_argument("recording_id")
    p.add_argument("--calls", default="/workspace/calls")
    p.add_argument("--out", default="/workspace/s3")
    p.add_argument("--model-dir", default="/workspace/models/Haru-4B")
    p.add_argument("--cards", default="/workspace/s1/card_de.json")
    a = p.parse_args(argv)
    if not (a.recording_id.isascii() and a.recording_id.isdigit()):  # it becomes a path: call data must stay under --out
        p.error("recording_id must be digits only")
    call = load_call(Path(a.calls) / a.recording_id)
    out = Path(a.out) / a.recording_id
    if a.step == "asr":
        from .asr import Transcriber
        print(json.dumps(asr_stage(call, out, Transcriber)), flush=True)
    else:
        s = score_stage(call, out, a.model_dir, a.cards)
        print(json.dumps({"winner": s["winner"], "minutes": s["minutes"]}), flush=True)


if __name__ == "__main__":
    main()
