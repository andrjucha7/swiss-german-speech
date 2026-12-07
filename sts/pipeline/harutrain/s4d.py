"""S4d on the pod: train the sound the way Haru was built (speaker_a direction only).

    /workspace/venv/bin/python    -m harutrain.s4d <id> precheck               # C2 numbers, iMF step time
    /workspace/venv/bin/python    -m harutrain.s4d <id> repeat                 # one untrained run vs S4c
    /workspace/venv/bin/python    -m harutrain.s4d <id> train [M1 M2]
    /workspace/venv/bin/python    -m harutrain.s4d <id> freerun <job> generate # job: screen | full | full_all
    /workspace/venv-s2/bin/python -m harutrain.s4d <id> freerun <job> asr      # Whisper large-v3
    /workspace/venv/bin/python    -m harutrain.s4d <id> freerun <job> summary
    /workspace/venv/bin/python    -m harutrain.s4d <id> silence                # C4 (no generation)
    /workspace/venv-s2/bin/python -m harutrain.s4d <id> voices [<job>]         # two-voice check (C5)

Everything is as S4c (call 100000001, same stretches, seed, LoRA r16 alpha 32 on all
backbone Linears, frozen head and other parts, text CE and audio loss 1:1, PAD not
down-weighted, chunk layout lead 1 = the S4c P2 winner) except:

- **The audio loss** is the iMF boundary-v loss through the frozen head
  (``imf.py``; guidance 1 in training). The ``h=0`` loss is logged, not trained.
- **M1** = V2's settings (lr 1e-5, the S4 10-min stretch); **M2** = V3's (lr 5e-5,
  the whole call without the held-out stretch and both S3 voice reference clips).
- **Held-out boundary** (C2): the training windows take a chunk layout built without
  the words that touch the held-out stretch (``chunk.cut_words``); the held-out
  windows keep the full layout, as S4c.
- **300 steps**, saves at 100, 200, 300; the held-out text CE, word CE, ``h=0`` audio
  loss, iMF loss and live one-step error every 50 steps (information only).
- **Screen** (job ``screen``): every save, 5 held-out clips x seed 0, live setting;
  the highest German probability per variant goes on (tie: earlier).
- **Full** (job ``full``): the screened M1 and M2 saves, 5 clips x seeds 0-2. The
  untrained, S4 run-2, V2 @600 and V3 @300 rows and real speaker_a come from S4c's
  full test when ``repeat`` shows one untrained run repeats exactly; else job
  ``full_all`` reruns them all here.
- **Silence check** (``silence``, the S4b check): one-step live output over 8 noise
  seeds on the held-out stretch: spread across seeds and shrink toward the mean
  latent, for the untrained model, V2, V3 and the screened M1, M2 saves.
- **Two-voice check** (``voices``): each model speech window (frames above -40 dB,
  1 to 3 s) is embedded with pyannote ``wespeaker-voxceleb-resnet34-LM`` (the S2
  model, pyannote.audio 3.3.2) and compared with the S3 voice reference clips of
  speaker_a and speaker_b (cosine); the duration share closer to speaker_b is reported.

Outputs go to ``/workspace/s4d/<id>/`` (mode 700, files 600). S3, S4, S4b and S4c
outputs are only read. stdout and the JSON files hold numbers only.
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np

from haruseq.grid import FRAME_S, SAMPLE_RATE

from . import s4c
from .chunk import cut_words, leaked_tokens  # noqa: F401  (re-exported for the report and tests)
from .freerun import CLIP_S, REAL, pass_bar
from .imf import IMF
from .run import CONFIG
from .s4c import OTHER, OWN, _private, _say, label, pick_saves, train_grid  # noqa: F401

VARIANTS = {"M1": {"lr": 1e-5, "data": "stretch"},  # V2's settings
            "M2": {"lr": 5e-5, "data": "call"}}     # V3's settings
S4D = {"layout": "chunk1", "cut_held": True, "loss_kw": {"audio_loss": "imf"}, "imf": IMF, "eval_imf": True,
       "max_steps": 300, "saves": [100, 200, 300], "eval_every": 50, "select": None, "live_weight": 0.0,
       "live_guidance": 1.5, "min_call_window": 75}
S4C_DIRS = {"V2": ("V2", 600), "V3": ("V3", 300)}  # the S4c saves its screen picked
SILENCE_MODELS = ("untrained", "V2", "V3", "M1", "M2")
VOICE_MODELS = (REAL, "untrained", "V2", "V3", "M1", "M2")
JOB_SEEDS = {"screen": (0,), "full": (0, 1, 2), "full_all": (0, 1, 2)}
TIMING_STEPS = 4
POD_RATE = 0.57  # $/h, RTX PRO 4000 (the brief's first choice)


# ---- pure parts -----------------------------------------------------------------

def variant_config(name: str, **over) -> dict:
    cfg = {**CONFIG, **S4D, **VARIANTS[name], "variant_name": name}
    cfg.pop("merge_tol", None)
    cfg.update(over)
    return cfg


def full_bar(table: dict) -> dict:
    return pass_bar(table, variants=tuple(v for v in VARIANTS if v in table), control="s4_run2_best",
                    base="untrained")


def speech_windows(db, min_frames: int = 8, max_frames: int = 22, gap: int = 2, speech_db: float = -40.0):
    """Frame ranges of model speech: runs of frames above ``speech_db`` (gaps of at most
    ``gap`` quiet frames bridged), runs shorter than ``min_frames`` (about 1 s) dropped,
    longer ones split into near-equal pieces of at most ``max_frames`` (about 3 s)."""
    on = np.asarray(db) > speech_db
    runs, start, quiet = [], None, 0
    for i, x in enumerate(on):
        if x:
            if start is None:
                start = i
            quiet = 0
        elif start is not None:
            quiet += 1
            if quiet > gap:
                runs.append((start, i - quiet + 1))
                start, quiet = None, 0
    if start is not None:
        runs.append((start, len(on) - quiet))
    out = []
    for a, b in runs:
        if b - a < min_frames:
            continue
        out.extend(s4c.even_windows(a, b, max_frames))
    return out


def cosine(a, b) -> float:
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def voice_share(rows: list[dict]) -> dict:
    """``rows``: one per speech window ``{"seconds", "cos_speaker_a", "cos_speaker_b"}``. The
    duration share of model speech closer to speaker_b's voice than speaker_a's."""
    secs = float(sum(r["seconds"] for r in rows))
    speaker_b = float(sum(r["seconds"] for r in rows if r["cos_speaker_b"] > r["cos_speaker_a"]))
    return {"windows": len(rows), "seconds": round(secs, 2), "speaker_b_share": speaker_b / secs if secs else None,
            "cos_speaker_a_mean": float(np.mean([r["cos_speaker_a"] for r in rows])) if rows else None,
            "cos_speaker_b_mean": float(np.mean([r["cos_speaker_b"] for r in rows])) if rows else None}


def merge_reused(own: dict, s4c_table: dict) -> dict:
    """The full table: S4d's own rows plus the reused S4c rows (S4c labels kept:
    untrained, s4_run2_best, V2, V3, real speaker_a)."""
    keep = ("untrained", "s4_run2_best", "V2", "V3", REAL)
    return {**{k: s4c_table[k] for k in keep if k in s4c_table}, **own}


def pod_estimate(seconds_per_step: float, steps: int = 300, evals: int = 6, eval_s: float = 60.0,
                 other_min: float = 150.0, rate: float = POD_RATE) -> dict:
    """Pod time and cost for training M1 and M2 plus the rest (screen, full, checks,
    session; ``other_min`` from S4c's timings scaled to two variants)."""
    train_min = 2 * (steps * seconds_per_step + evals * eval_s) / 60
    hours = (train_min + other_min) / 60
    return {"train_min": round(train_min, 1), "total_h": round(hours, 2), "cost": round(hours * rate, 2)}


# ---- pod: precheck (C2 numbers, iMF step time) ------------------------------------

def _load(a, cfg):
    import torch
    from haru import load_model

    from haruseq.run import load_call

    torch.manual_seed(cfg["seed"])  # as S4: the LoRA init draws from this stream after the load
    model = load_model(a.model_dir)
    call = load_call(Path(a.calls) / a.recording_id)
    s3 = Path(a.s3) / a.recording_id
    lat, n, stretches, refs, words = s4c.setup(model, call, s3, cfg)
    return model, call, s3, lat, n, stretches, refs, words


def c2_numbers(words, n: int, stretches, refs, window: int, min_window: int, pad: int, eop: int) -> dict:
    """Held-out tokens in training frames, without (S4c) and with (S4d) the cut; and how
    much of the training text the cut changes."""
    v3, _ = s4c.call_windows(n, [stretches[1], *refs], window, min_window)
    cut = cut_words(words, stretches[1])
    full_ids, _ = s4c.grid_for("chunk1", words, n, pad, eop)
    cut_ids, _ = train_grid("chunk1", words, n, pad, eop, stretches[1])

    def diff(wins):
        return int(sum((full_ids[a:b] != cut_ids[a:b]).sum() for a, b in wins))

    a, b = stretches[0]
    return {"held_words": len(words) - len(cut),
            "leaked_v3_uncut": leaked_tokens(words, words, n, 1, stretches[1], v3),
            "leaked_m2_cut": leaked_tokens(words, cut, n, 1, stretches[1], v3),
            "leaked_m1_cut": leaked_tokens(words, cut, n, 1, stretches[1], [stretches[0]]),
            "m1_frames_changed": diff([(a, b)]), "m2_frames_changed": diff(v3),
            "c2_ok": leaked_tokens(words, cut, n, 1, stretches[1], [*v3, stretches[0]]) == 0}


def precheck(a, card: str) -> dict:
    import torch

    from .lora import attach
    from .prompt import describe, prompt_sha
    from .run import training_prefix
    from .train import train

    cfg = variant_config("M1")
    model, call, s3, lat, n, stretches, refs, words = _load(a, cfg)
    pad, eop = model.config.pad_token_id, model.config.eop_token_id
    res = {"frames": n, "stretches_s": {k: [round(f * FRAME_S, 1) for f in s]
                                        for k, s in zip(("train", "held"), stretches)},
           "refs_s": [[round(f * FRAME_S, 1) for f in r] for r in refs]}
    res["c2"] = c2_numbers(words, n, stretches, refs, cfg["window"], cfg["min_call_window"], pad, eop)
    _say({"precheck": "c2", **res["c2"]})
    prefix = training_prefix(model, call, lat, OWN, card)
    res["prompt"] = {**describe(prefix), "sha": prompt_sha(prefix)}
    tr, _, _, _ = s4c.variant_examples(model, lat, n, words, prefix, stretches, refs, cfg)
    std = model.codec.config.latent_std
    model.requires_grad_(False)
    attach(model, cfg["r"], cfg["alpha"], cfg["dropout"])
    timing = {}
    for name, kw in (("fm", None), ("imf", cfg["loss_kw"])):
        torch.cuda.reset_peak_memory_stats()
        run = train(model, tr, std, lr=0.0, max_steps=TIMING_STEPS, min_steps=TIMING_STEPS + 1, seed=99,
                    grad_clip=cfg["grad_clip"], loss_kw=kw)
        secs = [c["seconds"] for c in run["curve"][1:]]  # the first step warms up
        timing[name] = {"seconds_per_step": round(float(np.mean(secs)), 3),
                        "peak_gpu_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                        "finite": all(np.isfinite(c["loss"]) for c in run["curve"])}
    timing["estimate"] = pod_estimate(timing["imf"]["seconds_per_step"])
    res["timing"] = timing
    _say({"precheck": "timing", **{f"{k}_{x}": v for k, d in timing.items() for x, v in d.items()}})
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return res


# ---- pod: free-running jobs --------------------------------------------------------

def s4c_dirs(s4c_out: Path) -> dict:
    return {m: s4c_out / v / f"step{k}" for m, (v, k) in S4C_DIRS.items()}


def job_plan(job: str, out: Path, s4: Path, s4c_out: Path):
    """(runs [(label, model, sampler)], adapter dirs, seeds, with the real track)."""
    s4_best = s4 / "run2" / OWN / "best"
    if job == "repeat":
        return [("untrained", "untrained", "live")], {"s4_run2_best": s4_best}, (0,), False
    if job == "screen":
        runs, d = [], {}
        for v in VARIANTS:
            for step in S4D["saves"]:
                runs.append((label(v, step), label(v, step), "live"))
                d[label(v, step)] = out / v / f"step{step}"
        return runs, d, JOB_SEEDS["screen"], False
    if job in ("full", "full_all"):
        picks = json.loads((out / "screen" / "summary.json").read_text())["picks"]
        d = {v: out / v / f"step{k}" for v, k in picks.items()}
        models = list(picks)
        if job == "full_all":
            d = {"s4_run2_best": s4_best, **s4c_dirs(s4c_out), **d}
            models = ["untrained", "s4_run2_best", *S4C_DIRS, *picks]
        return [(m, m, "live") for m in models], d, JOB_SEEDS[job], job == "full_all"
    raise SystemExit(f"unknown job {job!r}")


def repeat_check(a, out: Path) -> dict:
    """One untrained run (clip 0, seed 0, live) against S4c's full test, sample for sample."""
    from haruseq.cache import _write

    plan = job_plan("repeat", out, Path(a.s4) / a.recording_id, Path(a.s4c) / a.recording_id)
    s4c.generate_job(a, out, "repeat", plan=plan, clips=[0])
    new = np.load(out / "repeat" / "freerun" / "untrained_clip0_seed0.npy")
    old_dir = Path(a.s4c) / a.recording_id / "full"
    old = np.load(old_dir / "freerun" / "untrained_clip0_seed0.npy")
    old_row = next(r for r in json.loads((old_dir / "freerun.json").read_text())["models"]["untrained"]
                   if r["clip"] == 0 and r["seed"] == 0)
    new_row = json.loads((out / "repeat" / "freerun.json").read_text())["models"]["untrained"][0]
    keys = [k for k in old_row if k not in ("frame_s", "seconds")]
    res = {"same_length": len(new) == len(old),
           "max_abs_diff": float(np.abs(new - old).max()) if len(new) == len(old) else None,
           "audio_equal": bool(len(new) == len(old) and np.array_equal(new, old)),
           "rows_equal": all(new_row.get(k) == old_row[k] for k in keys)}
    res["repeats"] = res["audio_equal"] and res["rows_equal"]
    _write(out / "repeat" / "check.json", json.dumps(res, indent=1).encode())
    _say({"repeat": res["repeats"], **res})
    return res


def summary_job(out: Path, job: str, s4c_out: Path) -> dict:
    from haruseq.cache import _write

    from .freerun import summarize

    base = out / job
    gen = json.loads((base / "freerun.json").read_text())
    asr = json.loads((base / "freerun_asr.json").read_text())
    table = {}
    for lab, rows in gen["models"].items():
        by = {(r["clip"], r["seed"]): r for r in asr[lab]}
        table[lab] = summarize([{**r, **by[(r["clip"], r["seed"])]} for r in rows])
        table[lab]["rms_db"] = float(np.mean([r["rms_db"] for r in rows]))
    res = {"job": job, "own": sorted(table)}
    if job == "screen":
        res["picks"] = pick_saves(table)
    else:
        if job == "full":
            reused = json.loads((s4c_out / "full" / "summary.json").read_text())["table"]
            table = merge_reused(table, reused)
            res["reused_from_s4c"] = sorted(set(table) - set(res["own"]))
        res["pass_bar"] = full_bar(table)
    res["table"] = table
    _write(base / "summary.json", json.dumps(res, indent=1).encode())
    for lab, s in table.items():
        _say({"job": job, "model": lab, **{k: v for k, v in s.items() if k != "p_de_runs"}})
    if job == "screen":
        _say({"job": job, "picks": res["picks"]})
    else:
        bar = res["pass_bar"]
        _say({"job": job, **{f"pass_{m}": p for m, p in bar["passes"].items()}, "trusted": bar["trusted"],
              "winner": bar["winner"], "ask_founder": bar["ask_founder"]})
    return res


# ---- pod: silence check (C4) ---------------------------------------------------------

def silence(a, out: Path) -> dict:
    import torch

    from .diag import _states, zero_state
    from .lora import load_adapter, set_lora_state
    from .prompt import load_prompt, prompt_sha
    from .run import training_prefix
    from .s4b_check import SEEDS, check_model, decode_levels
    from .train import evaluate

    cfg = variant_config("M1")
    picks = json.loads((out / "screen" / "summary.json").read_text())["picks"]
    dirs = {**s4c_dirs(Path(a.s4c) / a.recording_id), **{v: out / v / f"step{k}" for v, k in picks.items()}}
    model, call, s3, lat, n, stretches, refs, words = _load(a, cfg)
    prefix = training_prefix(model, call, lat, OWN, a.card)
    if any(prompt_sha(load_prompt(d)) != prompt_sha(prefix) for d in dirs.values()):
        raise SystemExit("a model was trained on another prompt")
    _, held, kind, _ = s4c.variant_examples(model, lat, n, words, prefix, stretches, refs, cfg)
    load_adapter(model, next(iter(dirs.values())), merge=False)
    model.requires_grad_(False)
    model.lm.eval()
    states = _states(model, dirs)
    if set(states) != set(dirs):
        raise SystemExit(f"adapters not loaded: {sorted(set(dirs) - set(states))}")
    states["untrained"] = zero_state(next(iter(states.values())))
    std = model.codec.config.latent_std
    res = {"seeds": list(SEEDS), "dirs": {m: str(d) for m, d in dirs.items()}, "models": {}, "held_eval": {}}
    for name in SILENCE_MODELS:
        set_lora_state(model, states[name])
        r, x1 = check_model(model, held, std)
        res["models"][name] = r
        _say({"silence": name, **{k: v for k, v in r.items() if not isinstance(v, dict)},
              "out_db": r["level_out_seed0"]["rms_db"]})
        if name in ("untrained", *S4C_DIRS):  # their iMF loss on the held-out stretch, as M1/M2 log it
            res["held_eval"][name] = evaluate(model, held, kind, std, tuple(cfg["eval_seeds"]), live=True, imf=True)
            _say({"held_eval": name, **res["held_eval"][name]})
    with torch.no_grad():
        mu = x1.mean(0)
        res["target_level"] = decode_levels(model, x1)
        res["mean_latent_level"] = decode_levels(model, mu.expand_as(x1).contiguous())
    return res


# ---- pod: two-voice check (C5, venv-s2) ------------------------------------------------

def voices(a, out: Path, job: str) -> dict:
    from audio_common.embedding import EMBEDDING, embed

    from haruseq.run import load_call

    from .diag import frame_db

    results = json.loads((out / "results.json").read_text())
    refs_s = results["precheck"]["refs_s"]  # [speaker_a, speaker_b] as SPEAKERS orders them
    call = load_call(Path(a.calls) / a.recording_id)
    ref = {}
    for spk, (s0, s1) in zip(("speaker_a", "speaker_b"), refs_s):
        ref[spk] = embed(call.track(spk)[round(s0 * SAMPLE_RATE):round(s1 * SAMPLE_RATE)], SAMPLE_RATE)
    own_gen = json.loads((out / job / "freerun.json").read_text())
    old = Path(a.s4c) / a.recording_id / "full"
    sources = {m: out / job for m in own_gen["models"] if m != REAL}
    if job == "full":
        sources.update({m: old for m in ("untrained", *S4C_DIRS)})
    clips_s = own_gen["clips_s"]
    seeds = own_gen["seeds"]
    res = {"embedding": EMBEDDING, "refs_s": refs_s, "ref_cos_speaker_a_speaker_b": cosine(ref["speaker_a"], ref["speaker_b"]),
           "models": {}}
    for m in VOICE_MODELS:
        if m != REAL and m not in sources:
            continue
        rows = []
        runs = ([(k, None) for k in range(len(clips_s))] if m == REAL
                else [(k, s) for k in range(len(clips_s)) for s in seeds])
        for k, seed in runs:
            if m == REAL:
                s0 = clips_s[k]
                audio = call.track(OWN)[round(s0 * SAMPLE_RATE):round((s0 + CLIP_S) * SAMPLE_RATE)]
            else:
                audio = np.load(sources[m] / "freerun" / f"{m}_clip{k}_seed{seed}.npy")
            fs = len(audio) // len(frame_db(audio))
            for wa, wb in speech_windows(frame_db(audio)):
                e = embed(np.ascontiguousarray(audio[wa * fs:wb * fs], np.float32), SAMPLE_RATE)
                rows.append({"seconds": (wb - wa) * FRAME_S, "cos_speaker_a": cosine(e, ref["speaker_a"]),
                             "cos_speaker_b": cosine(e, ref["speaker_b"])})
        res["models"][m] = voice_share(rows)
        _say({"voices": m, **res["models"][m]})
    return res


# ---- CLI ----------------------------------------------------------------------------

def _save(path: Path, key: str, value) -> dict:
    from haruseq.cache import _write

    summary = json.loads(path.read_text()) if path.exists() else {}
    summary[key] = value
    _write(path, json.dumps(summary, indent=1).encode())
    return summary


def train_main(a, out: Path, card: str, path: Path) -> None:
    import torch

    t0 = time.time()
    for name in a.variants:
        cfg = variant_config(name)
        old = json.loads(path.read_text()).get("config", {}) if path.exists() else {}
        _save(path, "config", {**old, name: cfg})
        model, call, s3, lat, n, stretches, refs, words = _load(a, cfg)
        tv = time.time()
        res = s4c.train_variant(model, call, lat, n, words, card, stretches, refs, cfg, out, name)
        res["minutes"] = round((time.time() - tv) / 60, 1)
        res["total_params"] = int(sum(p.numel() for p in model.parameters()))
        summary = json.loads(path.read_text())
        summary.setdefault("variants", {})[name] = res
        _save(path, "variants", summary["variants"])
        del model
        gc.collect()
        torch.cuda.empty_cache()
    _say({"done": "train", "variants": a.variants, "minutes": round((time.time() - t0) / 60, 1)})


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("recording_id")
    p.add_argument("step", choices=["precheck", "repeat", "train", "freerun", "silence", "voices"])
    p.add_argument("args", nargs="*")
    p.add_argument("--calls", default="/workspace/calls")
    p.add_argument("--s3", default="/workspace/s3")
    p.add_argument("--s4", default="/workspace/s4")
    p.add_argument("--s4b", default="/workspace/s4b")
    p.add_argument("--s4c", default="/workspace/s4c")
    p.add_argument("--out", default="/workspace/s4d")
    p.add_argument("--model-dir", default="/workspace/models/Haru-4B")
    p.add_argument("--cards", default="/workspace/s1/card_de.json")
    a = p.parse_args(argv)
    if not (a.recording_id.isascii() and a.recording_id.isdigit()):  # it becomes a path
        p.error("recording_id must be digits only")
    out = Path(a.out) / a.recording_id
    _private(out.parent)
    _private(out)
    path = out / "results.json"
    s4c_out = Path(a.s4c) / a.recording_id
    if a.step == "freerun":
        if len(a.args) != 2 or a.args[0] not in JOB_SEEDS or a.args[1] not in ("generate", "asr", "summary"):
            p.error("freerun screen|full|full_all generate|asr|summary")
        job, what = a.args
        if what == "generate":
            s4c.generate_job(a, out, job, plan=job_plan(job, out, Path(a.s4) / a.recording_id, s4c_out))
        elif what == "asr":
            from .freerun import asr_main

            asr_main(a, out / job)
        else:
            _save(path, f"freerun_{job}", summary_job(out, job, s4c_out))
        return
    if a.step == "voices":
        job = a.args[0] if a.args else "full"
        t0 = time.time()
        res = voices(a, out, job)
        res["minutes"] = round((time.time() - t0) / 60, 1)
        _save(path, "voices", res)
        return
    if a.step == "repeat":
        _save(path, "repeat", repeat_check(a, out))
        return

    from haruseq.run import cards

    card = cards(a.cards)[OWN]
    if a.step == "precheck":
        t0 = time.time()
        res = precheck(a, card)
        res["minutes"] = round((time.time() - t0) / 60, 1)
        _save(path, "precheck", res)
        _say({"done": "precheck", "minutes": res["minutes"]})
    elif a.step == "silence":
        a.card = card
        t0 = time.time()
        res = silence(a, out)
        res["minutes"] = round((time.time() - t0) / 60, 1)
        _save(path, "silence", res)
        _say({"done": "silence", "minutes": res["minutes"]})
    else:
        a.variants = a.args or list(VARIANTS)
        if any(v not in VARIANTS for v in a.variants):
            p.error(f"variants must be among {sorted(VARIANTS)}")
        train_main(a, out, card, path)


if __name__ == "__main__":
    main()
