"""S4b C5/C6: the automatic free-running test (the S4 diagnosis method, widened).

Pod only, three steps, numbers only on stdout and in the JSON files:

    /workspace/venv/bin/python    -m harutrain.freerun <id> generate   # Haru venv: free-running audio
    /workspace/venv-s2/bin/python -m harutrain.freerun <id> asr        # Whisper large-v3 scores
    /workspace/venv/bin/python    -m harutrain.freerun <id> summary    # table + pass bar (no GPU)

speaker_a direction. The held-out 300 s become 5 clips of 60 s; each clip runs with
seeds 0-2 (15 runs per model). speaker_b's recorded track is the microphone; the model
talks freely through the server's frame-by-frame path (``haru.session.
DuplexSession``, the training card and voice patched in as the server does, LoRA
not merged). Models: the untrained model (LoRA B = 0), the S4 run-2 best adapter,
and the best checkpoints of A, B and C. Real speaker_a is the recorded track on the
same clips (one run per clip; its text share is the D9 grid's).

Per run: Whisper German probability, mean log-prob, no-speech probability,
compression ratio and words per minute (``diag_asr.Scorer``, 30 s windows), share
of frames with a text token, share of frames the model speaks (RMS above -40 dB),
speech during speaker_b's speech, interruptions (a speaker_b onset while the model speaks),
stops within 1 s (2 quiet frames), stop times and frame time (``diag``). C6: a
variant passes when its mean German probability is at least 90 % of the untrained
model's and its text-token share at least the untrained model's; the S4 run-2
adapter must fail the bar, else the test is not trusted.

The generated audio is call-derived: ``/workspace/s4b/<id>/freerun/`` (mode 700,
files 600). It stays on the volume and is not backed up.
"""
from __future__ import annotations

import argparse
import io
import json
import time
from pathlib import Path

import numpy as np

from haruseq.grid import FRAME_S, FRAME_SAMPLES, SAMPLE_RATE

CLIP_S = 60.0
N_CLIPS = 5
SEEDS = (0, 1, 2)
MODELS = ("untrained", "s4_run2_best", "A", "B", "C")
VARIANT_NAMES = ("A", "B", "C")
REAL = "call_speaker_a"
GERMAN_SHARE = 0.9  # C6: at least 90 % of the untrained model's German probability
MEAN_KEYS = ("p_de", "avg_logprob", "no_speech", "compression_ratio", "words_per_min", "text_active_share",
             "model_active_share", "overlap_share")


def clip_starts(held_start_s: float) -> list[float]:
    return [held_start_s + k * CLIP_S for k in range(N_CLIPS)]


def summarize(runs: list[dict]) -> dict:
    """Means over the runs (a run without a value is skipped); events pooled."""
    out = {"runs": len(runs)}
    for k in MEAN_KEYS:
        vals = [r[k] for r in runs if r.get(k) is not None]
        out[k] = float(np.mean(vals)) if vals else None
    stops = [t for r in runs for t in r.get("stop_times", [])]
    done = [t for t in stops if t is not None]
    out["interruptions"] = int(sum(r["interruptions"] for r in runs))
    out["stopped_within_1s"] = int(sum(r["stopped_within_1s"] for r in runs))
    out["never_stopped"] = len(stops) - len(done)
    out["median_stop_s"] = float(np.median(done)) if done else None
    secs = [s for r in runs for s in r.get("frame_s", [])]
    out["frame_ms_mean"] = round(1000 * float(np.mean(secs)), 1) if secs else None
    out["frame_ms_p95"] = round(1000 * float(np.percentile(secs, 95)), 1) if secs else None
    out["p_de_runs"] = [r["p_de"] for r in runs if r.get("p_de") is not None]
    return out


def pass_bar(table: dict, variants=VARIANT_NAMES, control: str | None = "s4_run2_best",
             base: str = "untrained") -> dict:
    """C6 on ``table[model] = {"p_de", "text_active_share", ...}``: each of ``variants``
    against ``base``; ``control`` must fail, else the test is not trusted (S4c P1:
    no control)."""
    base_row = table[base]
    th = {"p_de": GERMAN_SHARE * base_row["p_de"], "text_active_share": base_row["text_active_share"]}

    def ok(m):
        return table[m]["p_de"] >= th["p_de"] and table[m]["text_active_share"] >= th["text_active_share"]

    passes = {m: ok(m) for m in ((control,) if control else ()) + tuple(variants) if m in table}
    trusted = not passes.get(control, False) if control else True
    winners = sorted((m for m in variants if passes.get(m)), key=lambda m: -table[m]["p_de"])
    winner = winners[0] if trusted and winners else None
    ask = None if winner else ("s4 adapter passes" if not trusted else "no variant passes")
    return {"thresholds": th, "passes": passes, "trusted": trusted, "winner": winner, "ask_founder": ask}


# ---- pod ---------------------------------------------------------------------------

def _say(obj) -> None:
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in obj.items()}), flush=True)


def _run_row(audio, tokens, user_on, silent, seconds=None) -> dict:
    from .diag import SPEECH_DB, frame_db, stop_times, turn_metrics

    m = turn_metrics(audio, tokens, user_on, silent)
    db = frame_db(audio)
    n = min(len(db), len(tokens), len(user_on))
    m["stop_times"] = stop_times(db[:n] > SPEECH_DB, np.asarray(user_on[:n], bool))
    if seconds is not None:
        m["frame_s"] = [round(float(s), 5) for s in seconds]
    return m


def model_dirs(s4: Path, out: Path) -> dict:
    d = {"s4_run2_best": s4 / "run2" / "speaker_a" / "best"}
    d.update({v: out / v / "best" for v in VARIANT_NAMES})
    return d


def generate_main(a, base: Path) -> None:
    import torch
    from haru import load_model
    from haru import session as session_mod

    from haru_s1.serve import use_training_prompt
    from haruseq.cache import _write
    from haruseq.run import haru_encoder, latent_stage, load_call

    from .diag import _states, active_frames, generate, zero_state
    from .lora import _private_dir, load_adapter, set_lora_state
    from .prompt import load_prompt, prompt_sha
    from .run import SPEAKERS, stretches_for
    from .s4b import OWN, grid_for, variant_config, words_of

    t0 = time.time()
    cfg = variant_config("B")
    dirs = model_dirs(Path(a.s4) / a.recording_id, base)
    missing = [m for m, d in dirs.items() if not (d / "adapter.safetensors").exists()]
    if missing:
        raise SystemExit(f"no best checkpoint for {missing}: train first")
    shas = {m: prompt_sha(load_prompt(d)) for m, d in dirs.items()}
    if len(set(shas.values())) != 1:
        raise SystemExit("the models were trained on different prompts")
    out_dir = _private_dir(base / "freerun")

    torch.manual_seed(cfg["seed"])
    model = load_model(a.model_dir)
    call = load_call(Path(a.calls) / a.recording_id)
    s3 = Path(a.s3) / a.recording_id
    lat = latent_stage(call, s3, haru_encoder(model))
    n = min(len(lat[s]) for s in SPEAKERS)
    stretches = stretches_for(call, n, cfg)
    load_adapter(model, dirs["A"], merge=False)
    model.requires_grad_(False)
    model.lm.eval()
    states = _states(model, dirs)
    if set(states) != set(dirs):
        raise SystemExit(f"adapters not loaded: {sorted(set(dirs) - set(states))}")
    states["untrained"] = zero_state(states["A"])
    info = use_training_prompt(session_mod, str(dirs["A"]))
    held_start = stretches[1][0] * FRAME_S
    starts = clip_starts(held_start)
    other, own = call.track("speaker_b"), call.track(OWN)
    silent = {model.config.pad_token_id, model.config.eop_token_id}
    res = {"prompt": info, "clips_s": [round(s, 1) for s in starts], "seeds": list(SEEDS), "models": {}}
    _say({"step": "setup", "prompt_positions": info["positions"], "prompt_sha": info["sha"],
          "held_start_s": round(held_start, 1)})

    for name in MODELS:
        set_lora_state(model, states[name])
        rows = []
        for k, s0 in enumerate(starts):
            a0, a1 = round(s0 * SAMPLE_RATE), round((s0 + CLIP_S) * SAMPLE_RATE)
            user = np.ascontiguousarray(other[a0:a1], np.float32)
            for seed in SEEDS:
                audio, tokens, seconds = generate(model, session_mod, user, seed=seed)
                user_on = active_frames(call.speech["speaker_b"], s0, len(tokens))
                row = {"clip": k, "seed": seed, **_run_row(audio, tokens, user_on, silent, seconds)}
                rows.append(row)
                buf = io.BytesIO()
                np.save(buf, audio)
                _write(out_dir / f"{name}_clip{k}_seed{seed}.npy", buf.getvalue())
                _say({"model": name, "clip": k, "seed": seed,
                      **{x: y for x, y in row.items() if x not in ("stop_times", "frame_s", "clip", "seed")},
                      "frame_ms_mean": round(1000 * float(np.mean(seconds)), 1)})
        res["models"][name] = rows
        torch.cuda.empty_cache()

    # the real speaker_a track on the same clips; its text is the D9 grid of the S3 words
    ids, _ = grid_for("d9", words_of(model, call, s3, OWN), n, model.config.pad_token_id, model.config.eop_token_id)
    rows = []
    for k, s0 in enumerate(starts):
        a0, a1 = round(s0 * SAMPLE_RATE), round((s0 + CLIP_S) * SAMPLE_RATE)
        nf = (a1 - a0) // FRAME_SAMPLES
        f0 = round(s0 / FRAME_S)
        user_on = active_frames(call.speech["speaker_b"], s0, nf)
        rows.append({"clip": k, "seed": None,
                     **_run_row(np.ascontiguousarray(own[a0:a1], np.float32), ids[f0:f0 + nf].tolist(), user_on, silent)})
    res["models"][REAL] = rows
    res["minutes"] = round((time.time() - t0) / 60, 1)
    _write(base / "freerun.json", json.dumps(res, indent=1).encode())
    _say({"done": "generate", "minutes": res["minutes"]})


def asr_main(a, base: Path) -> None:
    from haruseq.cache import _write
    from haruseq.run import load_call

    from .diag_asr import Scorer

    res = json.loads((base / "freerun.json").read_text())
    scorer = Scorer()
    own = load_call(Path(a.calls) / a.recording_id).track("speaker_a")
    out = {}
    for name, rows in res["models"].items():
        scored = []
        for row in rows:
            k, seed = row["clip"], row["seed"]
            if name == REAL:
                s0 = res["clips_s"][k]
                audio = own[round(s0 * SAMPLE_RATE):round((s0 + CLIP_S) * SAMPLE_RATE)]
            else:
                audio = np.load(base / "freerun" / f"{name}_clip{k}_seed{seed}.npy")
            r = {"clip": k, "seed": seed, **scorer.clip(audio)}
            scored.append(r)
            _say({"model": name, **r})
        out[name] = scored
    _write(base / "freerun_asr.json", json.dumps(out, indent=1).encode())
    _say({"done": "asr"})


def summary_main(base: Path) -> dict:
    from haruseq.cache import _write

    gen = json.loads((base / "freerun.json").read_text())
    asr = json.loads((base / "freerun_asr.json").read_text())
    table = {}
    for name, rows in gen["models"].items():
        by = {(r["clip"], r["seed"]): r for r in asr[name]}
        table[name] = summarize([{**r, **by[(r["clip"], r["seed"])]} for r in rows])
    bar = pass_bar(table)
    out = {"table": table, "pass_bar": bar}
    _write(base / "freerun_summary.json", json.dumps(out, indent=1).encode())
    for name, s in table.items():
        _say({"model": name, **{k: v for k, v in s.items() if k != "p_de_runs"}})
    _say({"pass_bar": True, **{f"pass_{m}": p for m, p in bar["passes"].items()}, "trusted": bar["trusted"],
          "winner": bar["winner"], "ask_founder": bar["ask_founder"]})
    return out


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("recording_id")
    p.add_argument("step", choices=["generate", "asr", "summary"])
    p.add_argument("--calls", default="/workspace/calls")
    p.add_argument("--s3", default="/workspace/s3")
    p.add_argument("--s4", default="/workspace/s4")
    p.add_argument("--out", default="/workspace/s4b")
    p.add_argument("--model-dir", default="/workspace/models/Haru-4B")
    a = p.parse_args(argv)
    if not (a.recording_id.isascii() and a.recording_id.isdigit()):
        p.error("recording_id must be digits only")
    base = Path(a.out) / a.recording_id
    if a.step == "generate":
        generate_main(a, base)
    elif a.step == "asr":
        asr_main(a, base)
    else:
        summary_main(base)


if __name__ == "__main__":
    main()
