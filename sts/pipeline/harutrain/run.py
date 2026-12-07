"""S4 on the pod: train one LoRA adapter per direction on a ~10 min stretch.

    /workspace/venv/bin/python -m harutrain.run <id>           # both directions
    /workspace/venv/bin/python -m harutrain.run <id> --speakers speaker_b

Per direction (model speaker ``own``, user ``other``): C1 (a fresh LoRA scores
the whole call like S3 lead 1, and the stretch exactly like no LoRA), C2
(checksums of every frozen weight before and after), C4/C5 (train and held-out
stretch before and after), C6 (peak memory, seconds per step). Reuses the S3
words and latents under ``/workspace/s3/<id>/`` (C10).

Run 2 (founder 2026-12-02): every 50 steps the held-out stretch is scored
(seeds 0-2); the step with the lowest held-out audio loss is kept (tie: the
earlier step) and training stops after 3 evaluations without a new best, or at
step 500. Only two checkpoints stay: ``<run>/<own>/best`` and ``<run>/<own>/last``
under ``/workspace/s4/<id>/`` (mode 700/600), each with its adapter and the
training prompt (``prompt.npz``) the server must use. C4/C5 are measured on the
best checkpoint; then a fresh model with the best adapter merged, as the server
loads it, must give the same held-out losses within 1 %. stdout and
``results.json`` hold numbers only.
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np

from haruseq.cache import _write
from haruseq.grid import FRAME_S, SAMPLE_RATE, VARIANTS, frame_of, text_grid
from haruseq.reference import pick_reference
from haruseq.run import (REF_SEED, SPEAKERS, Word, cards, haru_encoder, latent_stage, load_call,
                         score_direction, words_for)

from .batch import examples
from .lora import attach, checksums, load_adapter, lora_state, save_adapter, set_lora_state, trainable
from .prompt import describe, prompt_sha, save_prompt
from .stretch import pick_stretches
from .train import evaluate, train

C1_REL_TOL = 0.005
C1_KEYS = ("text_ce_all", "text_ce_word", "audio_loss")
# Run 1 (2026-12-01): max_steps 1500, min_steps 200, stop when the training loss is flat
# (last 50 steps within 2 % of the 50 before); its config is in docs/spikes/s4-overfit-report.md.
CONFIG = {"variant": "lead1", "window": 2250, "train_frames": 4500, "heldout_frames": 2250,
          "r": 16, "alpha": 32, "dropout": 0.0, "lr": 2e-4, "max_steps": 500, "grad_clip": 1.0,
          "eval_every": 50, "eval_seeds": [0, 1, 2], "train_curve_seeds": [0],
          "select": "held audio_loss", "patience": 3, "merge_tol": 0.01, "seed": 0}


def c1_check(s3: dict, new: dict, keys=C1_KEYS, tol: float = C1_REL_TOL) -> dict:
    rel = {k: (new[k] - s3[k]) / abs(s3[k]) for k in keys}
    return {"rel_diff": rel, "ok": all(abs(v) <= tol for v in rel.values())}


def merge_check(unmerged: dict, merged: dict, tol: float = CONFIG["merge_tol"]) -> dict:
    """The merged adapter (as the server loads it) scores like the unmerged one."""
    return c1_check(unmerged, merged, tol=tol)


def beats_base(step0: dict, best: dict) -> bool:
    """Run 2, point 6: the best checkpoint's held-out audio loss is below the base model's."""
    return best["audio_loss"] < step0["audio_loss"]


def c4_check(before: dict, after: dict) -> dict:
    word = after["text_ce_word"] / before["text_ce_word"]
    audio = after["audio_loss"] / before["audio_loss"]
    return {"word_ce_ratio": word, "audio_ratio": audio, "ok": word <= 0.5 and audio <= 0.9}


def _say(obj) -> None:
    print(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in obj.items()}), flush=True)


def _flat(row: dict) -> dict:
    """An evaluation row ``{"step", "train": {...}, "held": {...}}`` as one flat line."""
    out = {}
    for k, v in row.items():
        if isinstance(v, dict):
            out.update({f"{k}_{kk}": vv for kk, vv in v.items() if kk in C1_KEYS})
        else:
            out[k] = v
    return out


def training_prefix(model, call, lat: dict, own: str, card_text: str):
    """Card + ~10 s voice reference of ``own``, cut from the call as in S3."""
    import torch

    from haruseq.sequence import build_prefix, card_ids

    other = next(s for s in SPEAKERS if s != own)
    n = min(len(lat[own]), len(lat[other]))
    a, b = pick_reference(call.speech[own], call.speech[other], n * FRAME_S)
    x = call.track(own)[round(a * SAMPLE_RATE):round(b * SAMPLE_RATE)]
    g = torch.Generator(model.codec.device).manual_seed(REF_SEED)
    ref = model.codec.sample(model.codec.encode(torch.from_numpy(np.ascontiguousarray(x))), g)
    return build_prefix(card_ids(model.tokenizer, card_text), ref[0].float().cpu().numpy(),
                        model.config.pad_token_id, model.config.eop_token_id)


def stretch_examples(model, call, s3: Path, lat: dict, own: str, prefix, stretches, cfg: dict):
    """(train examples, held-out examples, frame kinds) in the D9 layout behind ``prefix``."""
    other = next(s for s in SPEAKERS if s != own)
    pad, eop = model.config.pad_token_id, model.config.eop_token_id
    n = min(len(lat[own]), len(lat[other]))
    tok = model.tokenizer
    words = [Word(w["start"], w["end"], tok.encode(" " + w["word"], add_special_tokens=False).ids)
             for w in words_for(call, s3, own)]
    v = VARIANTS[cfg["variant"]]
    ids, kind = text_grid(words, n, v["lead"], v["eop"], pad, eop)
    tr, held = (examples(prefix, ids, lat[own][:n], lat[other][:n], s, cfg["window"]) for s in stretches)
    return tr, held, kind


def direction(model, call, s3: Path, lat: dict, own: str, card_text: str, stretches, cfg: dict,
              s3_results: dict, out: Path) -> tuple[dict, object]:
    import torch

    prefix = training_prefix(model, call, lat, own, card_text)
    tr, held, kind = stretch_examples(model, call, s3, lat, own, prefix, stretches, cfg)
    v = VARIANTS[cfg["variant"]]
    std = model.codec.config.latent_std

    def ev(exs, seeds=tuple(cfg["eval_seeds"])):
        return evaluate(model, exs, kind, std, seeds)

    res = {"prefix_len": len(prefix), "prompt": {**describe(prefix), "sha": prompt_sha(prefix)}}
    sums = checksums(model)
    no_lora = ev(tr)
    attach(model, cfg["r"], cfg["alpha"], cfg["dropout"])
    params = trainable(model)
    res["lora_params"] = int(sum(k for _, k in params))
    res["lora_tensors"] = len(params)
    res["total_params"] = int(sum(p.numel() for p in model.parameters()))
    res["before"] = {"train": ev(tr), "held": ev(held)}
    res["c1_fresh_equals_no_lora"] = res["before"]["train"] == no_lora
    _say({"direction": own, "step": "before", **_flat(res["before"])})

    c1 = score_direction(model, call, s3, lat, own, card_text, variants={cfg["variant"]: v})[cfg["variant"]]
    res["c1_whole_call"] = {k: c1[k] for k in C1_KEYS}
    res["c1_s3"] = {k: s3_results[cfg["variant"]][own][k] for k in C1_KEYS}
    res["c1"] = c1_check(res["c1_s3"], res["c1_whole_call"])
    _say({"direction": own, "c1_ok": res["c1"]["ok"], "c1_fresh_equals_no_lora": res["c1_fresh_equals_no_lora"],
          **{f"rel_{k}": d for k, d in res["c1"]["rel_diff"].items()}})

    best_dir, last_dir = out / own / "best", out / own / "last"
    best_state = {}

    def keep(directory):
        save_adapter(model, directory)
        save_prompt(prefix, directory)

    def on_best(step):
        best_state.clear()
        best_state.update(lora_state(model))
        keep(best_dir)

    def log(row):
        if "train" in row or row["step"] % 10 == 0:
            _say({"direction": own, **_flat(row)})

    torch.cuda.reset_peak_memory_stats()
    run = train(model, tr, std, lr=cfg["lr"], max_steps=cfg["max_steps"], seed=cfg["seed"],
                grad_clip=cfg["grad_clip"], eval_every=cfg["eval_every"],
                eval_fn=lambda: {"train": ev(tr, tuple(cfg["train_curve_seeds"])), "held": ev(held)},
                select=lambda row: row["held"]["audio_loss"], patience=cfg["patience"], on_best=on_best, log=log)
    res["peak_gpu_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    res["peak_gpu_reserved_gib"] = round(torch.cuda.max_memory_reserved() / 2**30, 2)
    res["train"] = run
    res["seconds_per_step"] = round(float(np.mean([c["seconds"] for c in run["curve"]])), 3)
    keep(last_dir)
    if not best_state:
        raise RuntimeError(f"{own}: no held-out evaluation became a best ({run['steps']} steps, "
                           f"evaluation every {cfg['eval_every']}); nothing to restore")
    set_lora_state(model, best_state)
    res["best_step"], res["last_step"] = run["best_step"], run["steps"]
    res["after"] = {"train": ev(tr), "held": ev(held)}  # the best checkpoint
    res["best_matches_selection"] = res["after"]["held"]["audio_loss"] == run["best"]
    res["c4"] = c4_check(res["before"]["train"], res["after"]["train"])
    res["beats_base"] = beats_base(res["before"]["held"], res["after"]["held"])
    after = checksums(model)
    res["c2_frozen_tensors"] = len(sums)
    res["c2_changed"] = sum(after.get(k) != h for k, h in sums.items())
    res["c2_ok"] = after.keys() == sums.keys() and res["c2_changed"] == 0
    _say({"direction": own, "c2_ok": res["c2_ok"], "c4_ok": res["c4"]["ok"],
          "word_ce_ratio": res["c4"]["word_ce_ratio"], "audio_ratio": res["c4"]["audio_ratio"],
          "best_step": run["best_step"], "steps": run["steps"], "stopped": run["stopped"],
          "beats_base": res["beats_base"], "held_audio_step0": res["before"]["held"]["audio_loss"],
          "held_audio_best": res["after"]["held"]["audio_loss"], "peak_gpu_gib": res["peak_gpu_gib"],
          "seconds_per_step": res["seconds_per_step"]})

    def held_eval(m):
        return evaluate(m, held, kind, std, tuple(cfg["eval_seeds"]))

    return res, held_eval


def server_check(load_fresh, call, s3: Path, lat: dict, own: str, stretches, cfg: dict, out: Path,
                 res: dict) -> dict:
    """Score the held-out stretch the way the server runs the best checkpoint: a fresh
    model, the saved adapter (not merged, and merged for comparison) and the saved
    training prompt. Both are compared with the training-time numbers of that checkpoint."""
    from .prompt import load_prompt

    best = out / own / "best"
    prefix = load_prompt(best)
    got = {"prompt_sha_ok": prompt_sha(prefix) == res["prompt"]["sha"]}
    for name, merge in (("unmerged", False), ("merged", True)):
        model = load_fresh()
        load_adapter(model, best, merge=merge)
        _, held, kind = stretch_examples(model, call, s3, lat, own, prefix, stretches, cfg)
        scored = evaluate(model, held, kind, model.codec.config.latent_std, tuple(cfg["eval_seeds"]))
        got[name] = {name: scored, **merge_check(res["after"]["held"], scored)}
        del model
        gc.collect()
    return got


def merged_check(load_fresh, adapter_dir: Path, held_eval, unmerged: dict) -> dict:
    """Load a fresh model, merge the adapter as the server does, score the held-out stretch."""
    model = load_fresh()
    load_adapter(model, adapter_dir, merge=True)
    merged = held_eval(model)
    del model
    return {"unmerged": unmerged, "merged": merged, **merge_check(unmerged, merged)}


def stretches_for(call, n: int, cfg: dict):
    """The training and held-out stretches (frames), away from both reference clips."""
    refs = []
    for s in SPEAKERS:
        o = next(x for x in SPEAKERS if x != s)
        ra, rb = pick_reference(call.speech[s], call.speech[o], n * FRAME_S)
        refs.append((frame_of(ra), frame_of(ra) + round((rb - ra) / FRAME_S)))
    return pick_stretches(call.speech, n, refs, cfg["train_frames"], cfg["heldout_frames"])


def check_main(a, call, s3: Path, out: Path, path: Path) -> None:
    """``--check``: score each saved best checkpoint the way the server loads it."""
    import torch
    from haru import load_model

    summary = json.loads(path.read_text())
    cfg = summary["config"]
    lat = latent_stage(call, s3, haru_encoder(None))  # cached since S3; no model needed
    n = min(len(lat[s]) for s in SPEAKERS)
    stretches = stretches_for(call, n, cfg)
    for own in a.speakers:
        res = summary["directions"][own]
        chk = server_check(lambda: load_model(a.model_dir), call, s3, lat, own, stretches, cfg, out, res)
        torch.cuda.empty_cache()
        res["server_check"] = chk
        _say({"direction": own, "check": "server", "prompt_sha_ok": chk["prompt_sha_ok"],
              **{f"{m}_ok": chk[m]["ok"] for m in ("unmerged", "merged")},
              **{f"{m}_rel_{k}": d for m in ("unmerged", "merged") for k, d in chk[m]["rel_diff"].items()}})
        _write(path, json.dumps(summary, indent=1).encode())


def main(argv=None) -> None:
    import torch
    from haru import load_model

    p = argparse.ArgumentParser()
    p.add_argument("recording_id")
    p.add_argument("--speakers", nargs="+", default=list(SPEAKERS), choices=SPEAKERS)
    p.add_argument("--calls", default="/workspace/calls")
    p.add_argument("--s3", default="/workspace/s3")
    p.add_argument("--out", default="/workspace/s4")
    p.add_argument("--model-dir", default="/workspace/models/Haru-4B")
    p.add_argument("--cards", default="/workspace/s1/card_de.json")
    p.add_argument("--run", default="run2", help="output folder under /workspace/s4/<id>/ (run 1 stays as it is)")
    p.add_argument("--check", action="store_true", help="score the saved best checkpoints as the server loads them")
    a = p.parse_args(argv)
    if not (a.recording_id.isascii() and a.recording_id.isdigit()):  # it becomes a path
        p.error("recording_id must be digits only")
    if not (a.run.isascii() and a.run.isalnum()):
        p.error("run must be letters and digits only")
    t0 = time.time()
    call = load_call(Path(a.calls) / a.recording_id)
    s3, out = Path(a.s3) / a.recording_id, Path(a.out) / a.recording_id / a.run
    out.mkdir(parents=True, exist_ok=True)
    for d in (out.parent.parent, out.parent, out):
        d.chmod(0o700)
    path = out / "results.json"
    if a.check:
        return check_main(a, call, s3, out, path)
    s3_results = json.loads((s3 / "results.json").read_text())["results"]
    card = cards(a.cards)
    cfg = dict(CONFIG)
    summary = {"config": cfg, "directions": {}}
    if path.exists():
        summary["directions"] = json.loads(path.read_text()).get("directions", {})
    stretches = None
    for own in a.speakers:
        torch.manual_seed(cfg["seed"])
        model = load_model(a.model_dir)
        lat = latent_stage(call, s3, haru_encoder(model))
        n = min(len(lat[s]) for s in SPEAKERS)
        if stretches is None:
            stretches = stretches_for(call, n, cfg)
            summary["stretches_s"] = {k: [round(f * FRAME_S, 1) for f in s] for k, s in zip(("train", "held"), stretches)}
            summary["frames"] = n
        res, held_eval = direction(model, call, s3, lat, own, card[own], stretches, cfg, s3_results, out)
        del model
        gc.collect()
        torch.cuda.empty_cache()
        res["merged"] = merged_check(lambda: load_model(a.model_dir), out / own / "best", held_eval,
                                     res["after"]["held"])
        _say({"direction": own, "merge_ok": res["merged"]["ok"],
              **{f"merge_rel_{k}": d for k, d in res["merged"]["rel_diff"].items()}})
        summary["directions"][own] = res
        summary["minutes"] = round((time.time() - t0) / 60, 1)
        _write(path, json.dumps(summary, indent=1).encode())
        gc.collect()
        torch.cuda.empty_cache()
    _say({"done": True, "minutes": summary["minutes"]})


if __name__ == "__main__":
    main()
