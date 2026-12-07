"""S4b on the pod: which fix keeps a trained LoRA talking (speaker_a direction only).

    /workspace/venv/bin/python -m harutrain.s4b <id> precheck      # information only, before training
    /workspace/venv/bin/python -m harutrain.s4b <id> train [A B C]

Three variants on S4 run 2's stretches, seed, LoRA settings and lr (founder
2026-12-05, no speaker_b adapter):

- **A, words on time:** the variant-A text layout (``layout.ontime_grid``) from the
  same S3 words; the loss is S4's.
- **B, sound trained like live:** D9 layout; the loss adds the live sampler's one-step
  error (``loss.live_error``: t=0, h=1, guidance 1.5) to the h=0 term, weight 1.
- **C:** A and B together.

Every 50 steps the held-out stretch is scored (seeds 0-2): text CE, h=0 audio loss
and the live-setting error. The checkpoint with the lowest held-out live-setting
error is kept (tie: the earlier step); training stops after 3 evaluations without a
new best, or at step 300 (C4). Best and last go to ``/workspace/s4b/<id>/<variant>/``
with the training prompt (mode 700/600). ``precheck`` scores, before any training,
the untrained model and the S4 run-2 best adapter at the live setting on the
held-out stretch, and the frozen model teacher-forced on layout A vs D9 with the S3
scorer (seeds 0-2). C1 numbers (late words) and C3 (step 0 = untrained; B at step 0 =
S4 run 2's step 0; only LoRA trainable; frozen parts bit-identical) go to
``results.json``. Words and latents come from the S3 cache (C9). stdout and the
JSON files hold numbers only.
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np

from haruseq.cache import _write
from haruseq.grid import FRAME_S, Word, text_grid
from haruseq.run import SPEAKERS, haru_encoder, latent_stage, load_call, words_for

from .batch import examples
from .diag_tests import lateness, token_frames
from .layout import ontime_frames, ontime_grid, shift_stats
from .lora import attach, checksums, load_adapter, lora_state, save_adapter, set_lora_state, trainable
from .prompt import describe, prompt_sha, save_prompt
from .run import C1_KEYS, C1_REL_TOL, CONFIG, c1_check, stretches_for, training_prefix
from .train import evaluate, train

OWN = "speaker_a"  # founder 2026-12-05: speaker_a as the model, speaker_b as the user, no speaker_b adapter
LEAD = 1
LATE_ONSET_MAX = 0.05  # C1: at most 5 % of the tokens after their word's onset, none after its end
VARIANTS = {"A": {"layout": "ontime", "live_weight": 0.0},
            "B": {"layout": "d9", "live_weight": 1.0},
            "C": {"layout": "ontime", "live_weight": 1.0}}
S4B = {"max_steps": 300, "select": "held live_error", "live_guidance": 1.5}
EVAL_KEYS = (*C1_KEYS, "live_error")


def variant_config(name: str, **over) -> dict:
    """S4 run 2's config (stretches, seed, LoRA, lr, evaluation) + the S4b changes + the variant."""
    cfg = {**CONFIG, **S4B, "variant_name": name, **VARIANTS[name]}
    cfg.update(over)
    return cfg


def grid_for(layout: str, words, n: int, pad: int, eop: int):
    if layout == "d9":
        return text_grid(words, n, LEAD, "before", pad, eop)
    if layout == "ontime":
        return ontime_grid(words, n, LEAD, pad, eop)
    raise ValueError(f"unknown layout {layout!r}")


def c1_ok(stats: dict) -> bool:
    return stats["after_end"] == 0 and stats["after_onset_share"] <= LATE_ONSET_MAX


def late_words(words, n: int, stretch) -> dict:
    """C1: late tokens in D9 and in variant A on ``stretch``, and how far A moved them."""
    d9 = lateness(words, *token_frames(words, n, LEAD, "before"), stretch)
    af, awi, _ = ontime_frames(words, n, LEAD)
    a = lateness(words, af, awi, stretch)
    return {"d9": d9, "ontime": a, "shift": shift_stats(words, n, LEAD, stretch), "c1_ok": c1_ok(a)}


def _say(obj) -> None:
    print(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in obj.items()}), flush=True)


def _flat(row: dict) -> dict:
    out = {}
    for k, v in row.items():
        if isinstance(v, dict):
            out.update({f"{k}_{kk}": vv for kk, vv in v.items() if kk in EVAL_KEYS})
        else:
            out[k] = v
    return out


def words_of(model, call, s3: Path, own: str) -> list[Word]:
    tok = model.tokenizer
    return [Word(w["start"], w["end"], tok.encode(" " + w["word"], add_special_tokens=False).ids)
            for w in words_for(call, s3, own)]


def layout_examples(model, call, s3: Path, lat: dict, own: str, prefix, stretches, cfg: dict):
    """(train examples, held-out examples, frame kinds) in the variant's layout behind ``prefix``."""
    other = next(s for s in SPEAKERS if s != own)
    n = min(len(lat[own]), len(lat[other]))
    ids, kind = grid_for(cfg["layout"], words_of(model, call, s3, own), n,
                         model.config.pad_token_id, model.config.eop_token_id)
    tr, held = (examples(prefix, ids, lat[own][:n], lat[other][:n], s, cfg["window"]) for s in stretches)
    return tr, held, kind


def _vs(ref: dict, got: dict) -> dict:
    return c1_check(ref, got, C1_KEYS, C1_REL_TOL)


def train_variant(model, call, s3: Path, lat: dict, own: str, card_text: str, stretches, cfg: dict,
                  out: Path, name: str, s4_step0: dict | None) -> dict:
    """Train one variant from a freshly loaded model; ``s4_step0`` = S4 run 2's
    ``before`` numbers ({"train", "held"}), compared for the D9 variant (C3)."""
    import torch

    prefix = training_prefix(model, call, lat, own, card_text)
    tr, held, kind = layout_examples(model, call, s3, lat, own, prefix, stretches, cfg)
    std = model.codec.config.latent_std
    seeds = tuple(cfg["eval_seeds"])

    def ev(exs, s=seeds):
        return evaluate(model, exs, kind, std, s, live=True)

    res = {"variant": name, "layout": cfg["layout"], "live_weight": cfg["live_weight"],
           "prompt": {**describe(prefix), "sha": prompt_sha(prefix)}}
    sums = checksums(model)
    no_lora = {"train": ev(tr), "held": ev(held)}
    attach(model, cfg["r"], cfg["alpha"], cfg["dropout"])
    params = trainable(model)
    res["lora_params"] = int(sum(k for _, k in params))
    res["lora_tensors"] = len(params)
    res["before"] = {"train": ev(tr), "held": ev(held)}
    c3 = {"fresh_equals_no_lora": res["before"] == no_lora,
          "only_lora": all("lora_" in n for n, _ in params) and bool(params),
          "vs_s4_step0": ({p: _vs(s4_step0[p], res["before"][p]) for p in ("train", "held")}
                          if s4_step0 is not None and cfg["layout"] == "d9" else None)}
    _say({"variant": name, "step": 0, **_flat(res["before"]), "fresh_equals_no_lora": c3["fresh_equals_no_lora"]})

    best_dir, last_dir = out / name / "best", out / name / "last"
    best_state = {}

    def keep(directory):
        save_adapter(model, directory)
        save_prompt(prefix, directory)

    def on_best(step):
        best_state.clear()
        best_state.update(lora_state(model))
        keep(best_dir)

    def log(row):
        if "held" in row or row["step"] % 10 == 0:
            _say({"variant": name, **_flat(row)})

    torch.cuda.reset_peak_memory_stats()
    run = train(model, tr, std, lr=cfg["lr"], max_steps=cfg["max_steps"], seed=cfg["seed"],
                grad_clip=cfg["grad_clip"], eval_every=cfg["eval_every"],
                eval_fn=lambda: {"train": ev(tr, tuple(cfg["train_curve_seeds"])), "held": ev(held)},
                select=lambda row: row["held"]["live_error"], patience=cfg["patience"], on_best=on_best,
                log=log, loss_kw={"live_weight": cfg["live_weight"], "live_guidance": cfg["live_guidance"]})
    res["peak_gpu_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    res["peak_gpu_reserved_gib"] = round(torch.cuda.max_memory_reserved() / 2**30, 2)
    res["train"] = run
    res["seconds_per_step"] = round(float(np.mean([c["seconds"] for c in run["curve"]])), 3)
    keep(last_dir)
    if not best_state:
        raise RuntimeError(f"{name}: no held-out evaluation became a best ({run['steps']} steps)")
    set_lora_state(model, best_state)
    res["best_step"], res["last_step"] = run["best_step"], run["steps"]
    res["after"] = {"train": ev(tr), "held": ev(held)}  # the best checkpoint
    res["best_matches_selection"] = res["after"]["held"]["live_error"] == run["best"]
    after = checksums(model)
    c3["frozen_tensors"] = len(sums)
    c3["frozen_changed"] = sum(after.get(k) != h for k, h in sums.items())
    c3["frozen_ok"] = after.keys() == sums.keys() and c3["frozen_changed"] == 0
    c3["ok"] = (c3["fresh_equals_no_lora"] and c3["only_lora"] and c3["frozen_ok"]
                and (c3["vs_s4_step0"] is None or all(v["ok"] for v in c3["vs_s4_step0"].values())))
    res["c3"] = c3
    _say({"variant": name, "c3_ok": c3["ok"], "frozen_changed": c3["frozen_changed"],
          "best_step": run["best_step"], "steps": run["steps"], "stopped": run["stopped"],
          "held_live_step0": res["before"]["held"]["live_error"], "held_live_best": res["after"]["held"]["live_error"],
          "peak_gpu_gib": res["peak_gpu_gib"], "seconds_per_step": res["seconds_per_step"]})
    return res


# ---- pre-training checks (information only) ------------------------------------------

def score_layouts(model, call, s3: Path, lat: dict, own: str, card_text: str, seeds=(0, 1, 2),
                  window: int = 2250) -> dict:
    """The S3 scorer (``haruseq.run.score_direction``'s loop) on the D9 and the variant-A
    text of the whole call, minus the reference clip; frozen model."""
    import torch

    from haruseq.metrics import aggregate_seeds, frame_metrics
    from haruseq.reference import pick_reference
    from haruseq.run import INPUT_SEED, REF_SEED
    from haruseq.grid import SAMPLE_RATE, frame_of
    from haruseq.sequence import build_prefix, build_sequence, card_ids
    from haruseq.teacher import noisy, score_window, scored, windows

    other = next(s for s in SPEAKERS if s != own)
    pad, eop = model.config.pad_token_id, model.config.eop_token_id
    n = min(len(lat[own]), len(lat[other]))
    a, b = pick_reference(call.speech[own], call.speech[other], n * FRAME_S)
    x = call.track(own)[round(a * SAMPLE_RATE):round(b * SAMPLE_RATE)]
    g = torch.Generator(model.codec.device).manual_seed(REF_SEED)
    ref = model.codec.sample(model.codec.encode(torch.from_numpy(np.ascontiguousarray(x))), g)
    prefix = build_prefix(card_ids(model.tokenizer, card_text), ref[0].float().cpu().numpy(), pad, eop)
    mask = scored(n, (frame_of(a), frame_of(a) + round((b - a) / FRAME_S)))
    words = words_of(model, call, s3, own)
    std = model.codec.config.latent_std
    inputs = {s: (noisy(lat[own][:n], std, 1000 * s + INPUT_SEED["model"]),
                  noisy(lat[other][:n], std, 1000 * s + INPUT_SEED["user"])) for s in seeds}
    res = {}
    for layout in ("d9", "ontime"):
        ids, kind = grid_for(layout, words, n, pad, eop)
        per_seed = []
        for s in seeds:
            m_in, u_in = inputs[s]
            parts = [score_window(model, build_sequence(prefix, ids[wa:wb], m_in[wa:wb], u_in[wa:wb]),
                                  lat[own][wa:wb], (pad, eop), seed=1000 * s + i)
                     for i, (wa, wb) in enumerate(windows(n, window))]
            o = {k: np.concatenate([p[k] for p in parts])[mask] for k in parts[0]}
            per_seed.append(frame_metrics(o["logp_target"], kind[mask], o["pad_logit"], o["eop_logit"],
                                          o["argmax_ok"], o["audio_mse"]))
        res[layout] = aggregate_seeds(per_seed)
        _say({"precheck": "s3_scorer", "layout": layout,
              **{k: v for k, v in res[layout].items() if k != "audio_loss_seeds"}})
    return res


def precheck(model_dir: str, call, s3: Path, s4_best: Path, cfg: dict, card_text: str) -> dict:
    import torch
    from haru import load_model

    from .diag import zero_state

    torch.manual_seed(cfg["seed"])
    model = load_model(model_dir)
    lat = latent_stage(call, s3, haru_encoder(model))
    n = min(len(lat[s]) for s in SPEAKERS)
    stretches = stretches_for(call, n, cfg)
    res = {"stretches_s": {k: [round(f * FRAME_S, 1) for f in s] for k, s in zip(("train", "held"), stretches)},
           "frames": n}
    words = words_of(model, call, s3, OWN)
    res["late_words"] = {"train": late_words(words, n, stretches[0]), "held": late_words(words, n, stretches[1]),
                         "call": late_words(words, n, (0, n))}
    _say({"precheck": "c1", **{f"{p}_{lay}_{k}": res["late_words"][p][lay][k] for p in ("train", "call")
                               for lay in ("d9", "ontime") for k in ("after_onset_share", "after_end_share")},
          "c1_ok": res["late_words"]["train"]["c1_ok"]})
    res["s3_scorer"] = score_layouts(model, call, s3, lat, OWN, card_text)

    # live-setting error on the held-out stretch (D9): untrained vs the S4 run-2 best adapter
    prefix = training_prefix(model, call, lat, OWN, card_text)
    s4_sha = json.loads((s4_best.parent.parent / "results.json").read_text())["directions"][OWN]["prompt"]["sha"]
    res["prompt"] = {**describe(prefix), "sha": prompt_sha(prefix), "equals_s4_run2": prompt_sha(prefix) == s4_sha}
    d9 = variant_config("B")
    _, held, kind = layout_examples(model, call, s3, lat, OWN, prefix, stretches, d9)
    std = model.codec.config.latent_std
    model.requires_grad_(False)
    untrained = evaluate(model, held, kind, std, tuple(cfg["eval_seeds"]), live=True)
    load_adapter(model, s4_best, merge=False)
    s4 = evaluate(model, held, kind, std, tuple(cfg["eval_seeds"]), live=True)
    set_lora_state(model, zero_state(lora_state(model)))
    again = evaluate(model, held, kind, std, tuple(cfg["eval_seeds"]), live=True)
    res["live_setting_held"] = {"untrained": untrained, "s4_run2_best": s4, "zeroed_equals_untrained": again == untrained}
    _say({"precheck": "live_setting_held", **{f"untrained_{k}": untrained[k] for k in EVAL_KEYS},
          **{f"s4best_{k}": s4[k] for k in EVAL_KEYS}, "zeroed_equals_untrained": again == untrained})
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main(argv=None) -> None:
    import torch
    from haru import load_model

    from haruseq.run import cards

    p = argparse.ArgumentParser()
    p.add_argument("recording_id")
    p.add_argument("step", choices=["precheck", "train"])
    p.add_argument("variants", nargs="*", default=list(VARIANTS))
    p.add_argument("--calls", default="/workspace/calls")
    p.add_argument("--s3", default="/workspace/s3")
    p.add_argument("--s4", default="/workspace/s4")
    p.add_argument("--out", default="/workspace/s4b")
    p.add_argument("--model-dir", default="/workspace/models/Haru-4B")
    p.add_argument("--cards", default="/workspace/s1/card_de.json")
    a = p.parse_args(argv)
    if not (a.recording_id.isascii() and a.recording_id.isdigit()):  # it becomes a path
        p.error("recording_id must be digits only")
    if any(v not in VARIANTS for v in a.variants):
        p.error(f"variants must be among {sorted(VARIANTS)}")
    t0 = time.time()
    call = load_call(Path(a.calls) / a.recording_id)
    s3 = Path(a.s3) / a.recording_id
    s4 = Path(a.s4) / a.recording_id / "run2"
    out = Path(a.out) / a.recording_id
    out.mkdir(parents=True, exist_ok=True)
    for d in (out.parent, out):
        d.chmod(0o700)
    card = cards(a.cards)[OWN]
    path = out / "results.json"
    summary = json.loads(path.read_text()) if path.exists() else {}
    summary["config"] = {v: variant_config(v) for v in VARIANTS}
    if a.step == "precheck":
        summary["precheck"] = precheck(a.model_dir, call, s3, s4 / OWN / "best", variant_config("B"), card)
        summary["precheck"]["minutes"] = round((time.time() - t0) / 60, 1)
        _write(path, json.dumps(summary, indent=1).encode())
        _say({"done": "precheck", "minutes": summary["precheck"]["minutes"]})
        return
    s4_step0 = json.loads((s4 / "results.json").read_text())["directions"][OWN]["before"]
    summary.setdefault("variants", {})
    for name in a.variants:
        cfg = variant_config(name)
        torch.manual_seed(cfg["seed"])  # as S4: the LoRA init draws from this stream after the load
        model = load_model(a.model_dir)
        lat = latent_stage(call, s3, haru_encoder(model))
        n = min(len(lat[s]) for s in SPEAKERS)
        stretches = stretches_for(call, n, cfg)
        summary["stretches_s"] = {k: [round(f * FRAME_S, 1) for f in s] for k, s in zip(("train", "held"), stretches)}
        tv = time.time()
        res = train_variant(model, call, s3, lat, OWN, card, stretches, cfg, out, name, s4_step0)
        res["minutes"] = round((time.time() - tv) / 60, 1)
        res["total_params"] = int(sum(p.numel() for p in model.parameters()))
        summary["variants"][name] = res
        _write(path, json.dumps(summary, indent=1).encode())
        del model
        gc.collect()
        torch.cuda.empty_cache()
    _say({"done": "train", "variants": a.variants, "minutes": round((time.time() - t0) / 60, 1)})


if __name__ == "__main__":
    main()
