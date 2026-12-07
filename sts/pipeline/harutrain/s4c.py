"""S4c on the pod: a gentler, better-aligned LoRA that keeps talking (speaker_a direction only).

    /workspace/venv/bin/python    -m harutrain.s4c <id> precheck               # C1 numbers, P2 (no training)
    /workspace/venv/bin/python    -m harutrain.s4c <id> freerun <job> generate # free-running audio
    /workspace/venv-s2/bin/python -m harutrain.s4c <id> freerun <job> asr      # Whisper large-v3
    /workspace/venv/bin/python    -m harutrain.s4c <id> freerun <job> summary  # table, bars, picks
    /workspace/venv/bin/python    -m harutrain.s4c <id> train [V1 V2 V3]

Everything is as S4 run 2 / S4b (call 100000001, the same stretches, seed, LoRA r16
alpha 32 on all backbone Linears, frozen parts, text CE + h=0 flow matching weighted
1:1, PAD not down-weighted, no live term) except:

- **P1** (job ``p1``, no training): the free-running test of the untrained model and
  the S4b-A best adapter at guidance 1.0 (1 step) and at guidance 1.5 with 4 head
  steps (``sampler.SAMPLERS``). If the S4b-A adapter passes the C6 bar at either, stop.
- **P2** (``precheck``, no training): the frozen model teacher-forced (S3 scorer,
  seeds 0-4) on the held-out stretch in four text layouts: D9, S4b layout A, and the
  chunk layout (``chunk.py``) at leads 1 and 2. Winner: lowest mean audio loss, clear
  only if it beats the runner-up in every seed (S3 rule); a tie goes to
  ``TIE_FALLBACK``.
- **Variants** on the P2 winner layout: V1 lr 5e-5 and V2 lr 1e-5 on the S4 training
  stretch; V3 lr 5e-5 on the whole call without the held-out stretch and both S3
  voice reference clips (``call_windows``). 600 steps; saves at 150, 300, 600; the
  held-out text CE, h=0 audio loss and live-setting error every 50 steps, for
  information only (they do not pick or stop).
- **Screen** (job ``screen``): every save, 5 held-out clips x seed 0 at the live
  setting; the save with the highest German probability per variant goes on.
- **Full** (job ``full``, or ``full_g10`` / ``full_s4`` at a P1 setting): real speaker_a,
  the untrained model, the S4 run-2 adapter and the screened save of V1-V3, 5 clips x
  seeds 0-2; the C6 bar (``full_bar``).

Outputs go to ``/workspace/s4c/<id>/`` (mode 700, files 600): ``results.json``,
``<variant>/step<k>/`` (adapter + training prompt), ``<job>/freerun.json``,
``<job>/freerun/`` (generated audio), ``<job>/freerun_asr.json``,
``<job>/summary.json``. S3, S4 and S4b outputs are only read. stdout and the JSON
files hold numbers only.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path

import numpy as np

from haruseq.grid import FRAME_S, SAMPLE_RATE, frame_of, text_grid

from .chunk import chunk_grid, late_stats
from .freerun import CLIP_S, REAL, clip_starts, pass_bar, summarize
from .layout import ontime_grid
from .run import CONFIG
from .sampler import SAMPLERS

OWN, OTHER = "speaker_a", "speaker_b"  # founder 2026-12-05: speaker_a direction only
LAYOUTS = ("d9", "ontime", "chunk1", "chunk2")
# P2 tie (founder 2026-12-05): between the two chunk layouts -> chunk lead 1; a chunk
# layout tied with D9 or layout A -> the chunk layout. D9 tied with A: not covered (ask).
TIE_FALLBACK = "chunk1"
# "Better" P1 setting (founder 2026-12-05): the S4b-A adapter's German probability over the
# untrained model's at the same setting beats this ratio at guidance 1.5 / 1 step (S4b C5);
# if both settings do, the higher ratio.
S4B_LIVE = {"s4b_A": 0.294, "untrained": 0.818}  # rounded, from docs/spikes/s4b-fix-report.md
VARIANTS = {"V1": {"lr": 5e-5, "data": "stretch"},
            "V2": {"lr": 1e-5, "data": "stretch"},
            "V3": {"lr": 5e-5, "data": "call"}}
S4C = {"max_steps": 600, "saves": [150, 300, 600], "eval_every": 50, "select": None, "live_weight": 0.0,
       "live_guidance": 1.5, "min_call_window": 75}
P2_SEEDS = (0, 1, 2, 3, 4)
JOB_SEEDS = {"p1": (0, 1, 2), "screen": (0,), "full": (0, 1, 2)}
P1_SETTINGS = ("g10", "s4")


# ---- pure parts -----------------------------------------------------------------

def grid_for(layout: str, words, n: int, pad: int, eop: int):
    if layout == "d9":
        return text_grid(words, n, 1, "before", pad, eop)
    if layout == "ontime":
        return ontime_grid(words, n, 1, pad, eop)
    if layout in ("chunk1", "chunk2"):
        return chunk_grid(words, n, int(layout[-1]), pad, eop)
    raise ValueError(f"unknown layout {layout!r}")


def variant_config(name: str, layout: str, **over) -> dict:
    cfg = {**CONFIG, **S4C, **VARIANTS[name], "variant_name": name, "layout": layout}
    cfg.pop("merge_tol", None)
    cfg.update(over)
    return cfg


def free_ranges(n: int, exclude) -> list[tuple[int, int]]:
    """The frame ranges of ``[0, n)`` outside every ``exclude`` range."""
    out, cursor = [], 0
    for a, b in sorted((max(0, a), min(n, b)) for a, b in exclude):
        if a > cursor:
            out.append((cursor, a))
        cursor = max(cursor, b)
    if cursor < n:
        out.append((cursor, n))
    return out


def even_windows(a: int, b: int, window: int) -> list[tuple[int, int]]:
    """``[a, b)`` split into the fewest windows of at most ``window`` frames, near equal."""
    k = math.ceil((b - a) / window)
    edges = [a + (i * (b - a)) // k for i in range(k + 1)]
    return list(zip(edges[:-1], edges[1:]))


def call_windows(n: int, exclude, window: int, min_frames: int = 75):
    """V3's training windows: the whole call without ``exclude``; ranges shorter than
    ``min_frames`` (10 s) are dropped and counted."""
    ranges = free_ranges(n, exclude)
    kept = [r for r in ranges if r[1] - r[0] >= min_frames]
    wins = [w for a, b in kept for w in even_windows(a, b, window)]
    return wins, {"ranges": len(kept), "windows": len(wins), "frames": sum(b - a for a, b in wins),
                  "dropped_frames": sum(b - a for a, b in ranges if b - a < min_frames)}


def tie_winner(best: str, runner_up: str | None):
    tied = [x for x in (best, runner_up) if x and x.startswith("chunk")]
    if len(tied) == 2:
        return TIE_FALLBACK
    return tied[0] if tied else None


def c1_ok(late):
    """C1: no chunk-layout token after its word's end in the training data (the V1/V2 stretch
    and the V3 windows). The whole call is reported too, but it holds the held-out stretch
    and the reference clips, which are not trained on."""
    return all(late[p][lay]["after_end"] == 0 for p in ("train", "v3_data") for lay in ("chunk1", "chunk2"))


def pick_layout(results: dict) -> dict:
    """P2: ``results[layout]`` = S3 metrics with ``audio_loss_seeds`` (paired seeds)."""
    from haruseq.metrics import pick_winner

    out = pick_winner({k: {OWN: v} for k, v in results.items()}, controls=(), fallback=None)
    if out["rule"] and out["rule"].startswith("tie"):
        out["winner"] = tie_winner(out["best"], out["runner_up"])
        out["rule"] = "tie: " + (f"chunk rule -> {out['winner']}" if out["winner"] else "the founder decides")
    return out


def better_setting(table: dict, live=S4B_LIVE) -> dict:
    """The P1 setting for a second full test, or None (founder's ratio rule)."""
    base = live["s4b_A"] / live["untrained"]
    ratio = {s: table[label("s4b_A", sampler=s)]["p_de"] / table[label("untrained", sampler=s)]["p_de"]
             for s in P1_SETTINGS}
    better = [s for s in P1_SETTINGS if ratio[s] > base]
    return {"live_ratio": base, "ratio": ratio, "setting": max(better, key=lambda s: ratio[s]) if better else None}


def label(model: str, step: int | None = None, sampler: str | None = None) -> str:
    return model + (f"@{step}" if step is not None else "") + (f"@{sampler}" if sampler else "")


def pick_saves(table: dict) -> dict:
    """Screen: per variant the save with the highest German probability (tie: earlier)."""
    by = {}
    for name, row in table.items():
        v, _, step = name.partition("@")
        by.setdefault(v, []).append((-row["p_de"], int(step)))
    return {v: min(c)[1] for v, c in sorted(by.items())}


def full_bar(table: dict) -> dict:
    return pass_bar(table, variants=tuple(v for v in VARIANTS if v in table), control="s4_run2_best",
                    base="untrained")


def p1_bar(table: dict) -> dict:
    out = {}
    for s in P1_SETTINGS:
        sub = {"untrained": table[label("untrained", sampler=s)], "s4b_A": table[label("s4b_A", sampler=s)]}
        out[s] = pass_bar(sub, variants=("s4b_A",), control=None)
    out["stop"] = any(out[s]["passes"]["s4b_A"] for s in P1_SETTINGS)
    return out


# ---- pod: shared --------------------------------------------------------------

def _say(obj) -> None:
    def r(v):
        if isinstance(v, float):
            return round(v, 5)
        return {k: r(x) for k, x in v.items()} if isinstance(v, dict) else v

    print(json.dumps(r(obj)), flush=True)


def _private(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    path.chmod(0o700)
    return path


def ref_frames(call, n: int) -> list[tuple[int, int]]:
    """The two S3 voice reference clips (frames), as ``run.stretches_for`` avoids them."""
    from haruseq.reference import pick_reference

    from .run import SPEAKERS

    refs = []
    for s in SPEAKERS:
        o = next(x for x in SPEAKERS if x != s)
        ra, rb = pick_reference(call.speech[s], call.speech[o], n * FRAME_S)
        refs.append((frame_of(ra), frame_of(ra) + round((rb - ra) / FRAME_S)))
    return refs


def setup(model, call, s3: Path, cfg: dict):
    """(latents, n, stretches, reference clips, words) for the speaker_a direction."""
    from haruseq.run import haru_encoder, latent_stage

    from .run import SPEAKERS, stretches_for
    from .s4b import words_of

    lat = latent_stage(call, s3, haru_encoder(model))
    n = min(len(lat[s]) for s in SPEAKERS)
    return lat, n, stretches_for(call, n, cfg), ref_frames(call, n), words_of(model, call, s3, OWN)


def train_grid(layout: str, words, n: int, pad: int, eop: int, held):
    """S4d: the layout built without the words that touch the held-out stretch, so no
    chunk carries a held-out word's token into training frames (``chunk.cut_words``)."""
    from .chunk import cut_words

    return grid_for(layout, cut_words(words, held), n, pad, eop)


def variant_examples(model, lat: dict, n: int, words, prefix, stretches, refs, cfg: dict):
    """(training examples, held-out examples, frame kinds, data info) in the variant's layout.
    With ``cut_held`` (S4d) the training windows come from ``train_grid``; the held-out
    windows and the returned kinds stay the full layout's."""
    from .batch import Example, examples

    pad, eop = model.config.pad_token_id, model.config.eop_token_id
    ids, kind = grid_for(cfg["layout"], words, n, pad, eop)
    tr_ids, tr_kind = (train_grid(cfg["layout"], words, n, pad, eop, stretches[1]) if cfg.get("cut_held")
                       else (ids, kind))
    own, other = lat[OWN][:n], lat[OTHER][:n]
    held = examples(prefix, ids, own, other, stretches[1], cfg["window"])
    if cfg["data"] == "stretch":
        tr = examples(prefix, tr_ids, own, other, stretches[0], cfg["window"])
        info = {"windows": len(tr), "frames": sum(b - a for a, b in (e.frames for e in tr))}
    else:
        wins, info = call_windows(n, [stretches[1], *refs], cfg["window"], cfg["min_call_window"])
        tr = [Example(prefix, tr_ids[a:b], own[a:b], other[a:b], (a, b)) for a, b in wins]
    info["word_frames"] = int(sum((tr_kind[a:b] == 2).sum() for a, b in (e.frames for e in tr)))
    return tr, held, kind, info


# ---- pod: P2 + C1 ---------------------------------------------------------------

def score_layouts_held(model, lat: dict, words, prefix, held, seeds=P2_SEEDS) -> dict:
    """The S3 scorer (``score_window``, ``frame_metrics``) on the held-out stretch in each
    layout; the same input noise per seed for every layout (paired)."""
    from haruseq.metrics import aggregate_seeds, frame_metrics
    from haruseq.run import INPUT_SEED
    from haruseq.sequence import build_sequence
    from haruseq.teacher import noisy, score_window

    a, b = held
    pad, eop = model.config.pad_token_id, model.config.eop_token_id
    n = min(len(lat[OWN]), len(lat[OTHER]))
    std = model.codec.config.latent_std
    res = {}
    for layout in LAYOUTS:
        ids, kind = grid_for(layout, words, n, pad, eop)
        per_seed = []
        for s in seeds:
            m_in = noisy(lat[OWN][a:b], std, 1000 * s + INPUT_SEED["model"])
            u_in = noisy(lat[OTHER][a:b], std, 1000 * s + INPUT_SEED["user"])
            o = score_window(model, build_sequence(prefix, ids[a:b], m_in, u_in), lat[OWN][a:b], (pad, eop),
                             seed=1000 * s)
            per_seed.append(frame_metrics(o["logp_target"], kind[a:b], o["pad_logit"], o["eop_logit"],
                                          o["argmax_ok"], o["audio_mse"]))
        res[layout] = aggregate_seeds(per_seed)
        _say({"p2": layout, **{k: v for k, v in res[layout].items() if k != "audio_loss_seeds"}})
    return res


def precheck(model_dir: str, call, s3: Path, card_text: str) -> dict:
    import torch
    from haru import load_model

    from .prompt import describe, prompt_sha
    from .run import training_prefix

    cfg = variant_config("V1", "d9")
    torch.manual_seed(cfg["seed"])
    model = load_model(model_dir)
    model.requires_grad_(False)
    lat, n, stretches, refs, words = setup(model, call, s3, cfg)
    res = {"frames": n, "stretches_s": {k: [round(f * FRAME_S, 1) for f in s]
                                        for k, s in zip(("train", "held"), stretches)},
           "refs_s": [[round(f * FRAME_S, 1) for f in r] for r in refs]}
    v3, _ = call_windows(n, [stretches[1], *refs], cfg["window"], cfg["min_call_window"])
    parts = {"train": stretches[0], "held": stretches[1], "call": (0, n)}
    res["late_words"] = {p: late_stats(words, n, s) for p, s in parts.items()}
    v3_late = [late_stats(words, n, w) for w in v3]
    res["late_words"]["v3_data"] = {lay: {"tokens": sum(x[lay]["tokens"] for x in v3_late),
                                          "after_onset": sum(x[lay]["after_onset"] for x in v3_late),
                                          "after_end": sum(x[lay]["after_end"] for x in v3_late)}
                                    for lay in ("d9", "chunk1", "chunk2")}
    for x in res["late_words"]["v3_data"].values():
        x["after_onset_share"] = x["after_onset"] / x["tokens"] if x["tokens"] else None
    res["c1_ok"] = c1_ok(res["late_words"])
    _say({"precheck": "c1", "c1_ok": res["c1_ok"],
          **{f"{p}_{lay}_{k}": res["late_words"][p][lay][k] for p in ("train", "call", "v3_data")
             for lay in ("d9", "chunk1", "chunk2") for k in ("after_onset_share", "after_end")}})
    prefix = training_prefix(model, call, lat, OWN, card_text)
    res["prompt"] = {**describe(prefix), "sha": prompt_sha(prefix)}
    res["p2"] = score_layouts_held(model, lat, words, prefix, stretches[1])
    res["p2_pick"] = pick_layout(res["p2"])
    _say({"precheck": "p2_pick", "winner": res["p2_pick"]["winner"], "rule": res["p2_pick"]["rule"],
          "ranked": res["p2_pick"]["ranked"],
          **{f"mean_audio_{k}": v for k, v in res["p2_pick"]["mean_audio_loss"].items()}})
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return res


# ---- pod: training --------------------------------------------------------------

def train_variant(model, call, lat: dict, n: int, words, card_text: str, stretches, refs, cfg: dict,
                  out: Path, name: str) -> dict:
    import torch

    from .lora import attach, checksums, save_adapter, trainable
    from .prompt import describe, prompt_sha, save_prompt
    from .run import training_prefix
    from .train import evaluate, train

    prefix = training_prefix(model, call, lat, OWN, card_text)
    tr, held, kind, info = variant_examples(model, lat, n, words, prefix, stretches, refs, cfg)
    std = model.codec.config.latent_std
    seeds = tuple(cfg["eval_seeds"])

    def ev(exs):
        return evaluate(model, exs, kind, std, seeds, live=True, **({"imf": True} if cfg.get("eval_imf") else {}))

    res = {"variant": name, "layout": cfg["layout"], "lr": cfg["lr"], "data": info,
           "prompt": {**describe(prefix), "sha": prompt_sha(prefix)}}
    _say({"variant": name, "layout": cfg["layout"], "lr": cfg["lr"], **{f"data_{k}": v for k, v in info.items()}})
    sums = checksums(model)
    no_lora = {"train": ev(tr), "held": ev(held)}
    attach(model, cfg["r"], cfg["alpha"], cfg["dropout"])
    params = trainable(model)
    res["lora_params"] = int(sum(k for _, k in params))
    res["lora_tensors"] = len(params)
    res["before"] = {"train": ev(tr), "held": ev(held)}
    c4 = {"fresh_equals_no_lora": res["before"] == no_lora,
          "only_lora": all("lora_" in p for p, _ in params) and bool(params)}
    _say({"variant": name, "step": 0, **{f"{p}_{k}": v for p in ("train", "held")
                                          for k, v in res["before"][p].items() if "frames" not in k},
          "fresh_equals_no_lora": c4["fresh_equals_no_lora"]})

    saves = {}

    def log(row):
        if "held" in row:
            _say({"variant": name, "step": row["step"],
                  **{f"held_{k}": v for k, v in row["held"].items() if "frames" not in k}})
            return
        if row["step"] % 10 == 0:
            _say({"variant": name, **row})
        if row["step"] in cfg["saves"]:
            d = out / name / f"step{row['step']}"
            save_adapter(model, d)
            save_prompt(prefix, d)
            saves[row["step"]] = str(d)

    torch.cuda.reset_peak_memory_stats()
    run = train(model, tr, std, lr=cfg["lr"], max_steps=cfg["max_steps"], min_steps=cfg["max_steps"] + 1,
                seed=cfg["seed"], grad_clip=cfg["grad_clip"], eval_every=cfg["eval_every"],
                eval_fn=lambda: {"held": ev(held)}, log=log, loss_kw=cfg.get("loss_kw"))
    res["peak_gpu_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    res["peak_gpu_reserved_gib"] = round(torch.cuda.max_memory_reserved() / 2**30, 2)
    res["train"] = run
    res["seconds_per_step"] = round(float(np.mean([c["seconds"] for c in run["curve"]])), 3)
    res["saves"] = saves
    res["after"] = {"train": ev(tr), "held": ev(held)}  # the last save
    after = checksums(model)
    c4["frozen_tensors"] = len(sums)
    c4["frozen_changed"] = sum(after.get(k) != h for k, h in sums.items())
    c4["frozen_ok"] = after.keys() == sums.keys() and c4["frozen_changed"] == 0
    c4["ok"] = c4["fresh_equals_no_lora"] and c4["only_lora"] and c4["frozen_ok"]
    res["c4"] = c4
    _say({"variant": name, "c4_ok": c4["ok"], "frozen_changed": c4["frozen_changed"], "steps": run["steps"],
          "saves": sorted(saves), "peak_gpu_gib": res["peak_gpu_gib"], "seconds_per_step": res["seconds_per_step"]})
    return res


def train_main(a, call, s3: Path, out: Path, card: str, summary: dict, path: Path) -> None:
    import torch
    from haru import load_model

    from haruseq.cache import _write

    layout = a.layout or summary.get("precheck", {}).get("p2_pick", {}).get("winner")
    if layout not in LAYOUTS:
        raise SystemExit("no P2 winner layout: run precheck first, or name one with --layout")
    summary.setdefault("variants", {})
    summary["layout"] = layout
    t0 = time.time()
    for name in a.variants:
        cfg = variant_config(name, layout)
        summary.setdefault("config", {})[name] = cfg
        torch.manual_seed(cfg["seed"])  # as S4: the LoRA init draws from this stream after the load
        model = load_model(a.model_dir)
        lat, n, stretches, refs, words = setup(model, call, s3, cfg)
        tv = time.time()
        res = train_variant(model, call, lat, n, words, card, stretches, refs, cfg, out, name)
        res["minutes"] = round((time.time() - tv) / 60, 1)
        res["total_params"] = int(sum(p.numel() for p in model.parameters()))
        summary["variants"][name] = res
        _write(path, json.dumps(summary, indent=1).encode())
        del model
        gc.collect()
        torch.cuda.empty_cache()
    _say({"done": "train", "variants": a.variants, "layout": layout, "minutes": round((time.time() - t0) / 60, 1)})


# ---- pod: free-running jobs -------------------------------------------------------

def job_runs(job: str, out: Path, s4: Path, s4b: Path) -> tuple[list, dict, tuple, bool]:
    """(runs [(label, model, sampler)], adapter dirs, seeds, with the real track)."""
    dirs = {"s4_run2_best": s4 / "run2" / OWN / "best", "s4b_A": s4b / "A" / "best"}
    if job == "p1":
        runs = [(label(m, sampler=s), m, s) for s in P1_SETTINGS for m in ("untrained", "s4b_A")]
        return runs, {"s4b_A": dirs["s4b_A"]}, JOB_SEEDS["p1"], False
    if job == "screen":
        runs, d = [], {}
        for v in VARIANTS:
            for step in S4C["saves"]:
                runs.append((label(v, step), label(v, step), "live"))
                d[label(v, step)] = out / v / f"step{step}"
        return runs, d, JOB_SEEDS["screen"], False
    if job in ("full", "full_g10", "full_s4"):
        sampler = "live" if job == "full" else job.split("_")[1]
        picks = json.loads((out / "screen" / "summary.json").read_text())["picks"]
        d = {"s4_run2_best": dirs["s4_run2_best"], **{v: out / v / f"step{k}" for v, k in picks.items()}}
        runs = [(m, m, sampler) for m in ("untrained", "s4_run2_best", *picks)]
        return runs, d, JOB_SEEDS["full"], job == "full"
    raise SystemExit(f"unknown job {job!r}")


def generate_job(a, out: Path, job: str, plan=None, clips=None) -> None:
    """``plan`` (S4d): (runs, adapter dirs, seeds, with_real) instead of ``job_runs``;
    ``clips``: only these clip indices (the file names keep the index)."""
    import io

    import torch
    from haru import load_model
    from haru import session as session_mod

    from haru_s1.serve import use_training_prompt
    from haruseq.cache import _write
    from haruseq.run import load_call

    from .diag import _states, active_frames, generate, zero_state
    from .freerun import _run_row
    from .lora import load_adapter, set_lora_state
    from .prompt import load_prompt, prompt_sha
    from .s4b_check import levels
    from .sampler import force_sampler

    t0 = time.time()
    runs, dirs, seeds, with_real = plan or job_runs(job, out, Path(a.s4) / a.recording_id,
                                                    Path(a.s4b) / a.recording_id)
    missing = [m for m, d in dirs.items() if not (d / "adapter.safetensors").exists()]
    if missing:
        raise SystemExit(f"no adapter for {missing}")
    shas = {m: prompt_sha(load_prompt(d)) for m, d in dirs.items()}
    if len(set(shas.values())) != 1:
        raise SystemExit("the models were trained on different prompts")
    base = _private(out / job)
    audio_dir = _private(base / "freerun")

    cfg = variant_config("V1", "d9")
    torch.manual_seed(cfg["seed"])
    model = load_model(a.model_dir)
    call = load_call(Path(a.calls) / a.recording_id)
    s3 = Path(a.s3) / a.recording_id
    lat, n, stretches, _, words = setup(model, call, s3, cfg)
    first = next(iter(dirs.values()))
    load_adapter(model, first, merge=False)
    model.requires_grad_(False)
    model.lm.eval()
    states = _states(model, dirs)
    if set(states) != set(dirs):
        raise SystemExit(f"adapters not loaded: {sorted(set(dirs) - set(states))}")
    states["untrained"] = zero_state(next(iter(states.values())))
    info = use_training_prompt(session_mod, str(first))
    starts = clip_starts(stretches[1][0] * FRAME_S)
    other, own = call.track(OTHER), call.track(OWN)
    silent = {model.config.pad_token_id, model.config.eop_token_id}
    res = {"job": job, "prompt": info, "clips_s": [round(s, 1) for s in starts], "seeds": list(seeds),
           "runs": {lab: {"model": m, "sampler": s, "guidance": SAMPLERS[s][0], "steps": SAMPLERS[s][1]}
                    for lab, m, s in runs},
           "dirs": {m: str(d) for m, d in dirs.items()}, "models": {}}
    _say({"job": job, "step": "setup", "prompt_sha": info["sha"], "runs": len(runs) * len(starts) * len(seeds)})

    for lab, m, sampler in runs:
        set_lora_state(model, states[m])
        restore = force_sampler(model.head, *SAMPLERS[sampler]) if sampler != "live" else None
        rows = []
        try:
            for k, s0 in enumerate(starts):
                if clips is not None and k not in clips:
                    continue
                a0, a1 = round(s0 * SAMPLE_RATE), round((s0 + CLIP_S) * SAMPLE_RATE)
                user = np.ascontiguousarray(other[a0:a1], np.float32)
                for seed in seeds:
                    audio, tokens, seconds = generate(model, session_mod, user, seed=seed)
                    user_on = active_frames(call.speech[OTHER], s0, len(tokens))
                    row = {"clip": k, "seed": seed, **_run_row(audio, tokens, user_on, silent, seconds),
                           "rms_db": levels(audio)["rms_db"]}
                    rows.append(row)
                    buf = io.BytesIO()
                    np.save(buf, audio)
                    _write(audio_dir / f"{lab}_clip{k}_seed{seed}.npy", buf.getvalue())
                    _say({"job": job, "run": lab, "clip": k, "seed": seed,
                          **{x: y for x, y in row.items() if x not in ("stop_times", "frame_s", "clip", "seed")},
                          "frame_ms_mean": round(1000 * float(np.mean(seconds)), 1)})
        finally:
            if restore:
                restore()
        res["models"][lab] = rows
        torch.cuda.empty_cache()

    if with_real:  # the recorded speaker_a track on the same clips; its text is the D9 grid
        from haruseq.grid import FRAME_SAMPLES

        ids, _ = grid_for("d9", words, n, model.config.pad_token_id, model.config.eop_token_id)
        rows = []
        for k, s0 in enumerate(starts):
            a0, a1 = round(s0 * SAMPLE_RATE), round((s0 + CLIP_S) * SAMPLE_RATE)
            nf = (a1 - a0) // FRAME_SAMPLES
            f0 = round(s0 / FRAME_S)
            x = np.ascontiguousarray(own[a0:a1], np.float32)
            rows.append({"clip": k, "seed": None, **_run_row(x, ids[f0:f0 + nf].tolist(),
                                                             active_frames(call.speech[OTHER], s0, nf), silent),
                         "rms_db": levels(x)["rms_db"]})
        res["models"][REAL] = rows
    res["minutes"] = round((time.time() - t0) / 60, 1)
    _write(base / "freerun.json", json.dumps(res, indent=1).encode())
    _say({"done": "generate", "job": job, "minutes": res["minutes"]})


def summary_job(out: Path, job: str) -> dict:
    from haruseq.cache import _write

    base = out / job
    gen = json.loads((base / "freerun.json").read_text())
    asr = json.loads((base / "freerun_asr.json").read_text())
    table = {}
    for lab, rows in gen["models"].items():
        by = {(r["clip"], r["seed"]): r for r in asr[lab]}
        table[lab] = summarize([{**r, **by[(r["clip"], r["seed"])]} for r in rows])
        table[lab]["rms_db"] = float(np.mean([r["rms_db"] for r in rows]))
    res = {"job": job, "table": table}
    if job == "p1":
        res["p1_bar"] = p1_bar(table)
        res["better_setting"] = better_setting(table)
    elif job == "screen":
        res["picks"] = pick_saves(table)
    else:
        res["pass_bar"] = full_bar(table)
    _write(base / "summary.json", json.dumps(res, indent=1).encode())
    for lab, s in table.items():
        _say({"job": job, "model": lab, **{k: v for k, v in s.items() if k != "p_de_runs"}})
    if job == "p1":
        _say({"job": job, "stop": res["p1_bar"]["stop"], "better_setting": res["better_setting"]["setting"],
              **{f"pass_{s}": res["p1_bar"][s]["passes"]["s4b_A"] for s in P1_SETTINGS}})
    elif job == "screen":
        _say({"job": job, "picks": res["picks"]})
    else:
        bar = res["pass_bar"]
        _say({"job": job, **{f"pass_{m}": p for m, p in bar["passes"].items()}, "trusted": bar["trusted"],
              "winner": bar["winner"], "ask_founder": bar["ask_founder"]})
    return res


# ---- CLI ----------------------------------------------------------------------------

def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("recording_id")
    p.add_argument("step", choices=["precheck", "train", "freerun"])
    p.add_argument("args", nargs="*")
    p.add_argument("--layout", choices=LAYOUTS, help="train on this layout instead of the P2 winner")
    p.add_argument("--calls", default="/workspace/calls")
    p.add_argument("--s3", default="/workspace/s3")
    p.add_argument("--s4", default="/workspace/s4")
    p.add_argument("--s4b", default="/workspace/s4b")
    p.add_argument("--out", default="/workspace/s4c")
    p.add_argument("--model-dir", default="/workspace/models/Haru-4B")
    p.add_argument("--cards", default="/workspace/s1/card_de.json")
    a = p.parse_args(argv)
    if not (a.recording_id.isascii() and a.recording_id.isdigit()):  # it becomes a path
        p.error("recording_id must be digits only")
    out = Path(a.out) / a.recording_id
    _private(out.parent)
    _private(out)
    if a.step == "freerun":
        if len(a.args) != 2 or a.args[1] not in ("generate", "asr", "summary"):
            p.error("freerun <job> generate|asr|summary")
        job, what = a.args
        if what == "generate":
            generate_job(a, out, job)
        elif what == "asr":
            from .freerun import asr_main

            asr_main(a, out / job)
        else:
            summary_job(out, job)
        return

    from haruseq.cache import _write
    from haruseq.run import cards, load_call

    call = load_call(Path(a.calls) / a.recording_id)
    s3 = Path(a.s3) / a.recording_id
    card = cards(a.cards)[OWN]
    path = out / "results.json"
    summary = json.loads(path.read_text()) if path.exists() else {}
    if a.step == "precheck":
        t0 = time.time()
        summary["precheck"] = precheck(a.model_dir, call, s3, card)
        summary["precheck"]["minutes"] = round((time.time() - t0) / 60, 1)
        _write(path, json.dumps(summary, indent=1).encode())
        _say({"done": "precheck", "minutes": summary["precheck"]["minutes"]})
        return
    a.variants = a.args or list(VARIANTS)
    if any(v not in VARIANTS for v in a.variants):
        p.error(f"variants must be among {sorted(VARIANTS)}")
    train_main(a, call, s3, out, card, summary, path)


if __name__ == "__main__":
    main()
