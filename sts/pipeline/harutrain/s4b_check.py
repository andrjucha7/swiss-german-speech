"""S4b check, no training (founder 2026-12-05, option b): does a variant's one-step
live output shrink toward the mean latent across noise seeds?

B and C were silent in the free-running test although their held-out live-setting
error was the lowest. Hypothesis: the squared error between one sampled latent
and the target teaches the one-step head to ignore its noise and output the
average latent of the context, which decodes as silence. This check scores the
kept checkpoints and the untrained model on the held-out stretch with
teacher-forced hidden states: the live sampler (``t = 0``, ``h = 1``, guidance
1.5) with 8 noise seeds per frame, the spread across seeds, the spread around
the stretch's mean latent against the target's, and the decoded level. Numbers
only; nothing is written but ``check.json`` on the volume.

    python -m harutrain.s4b_check <recording_id>
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .loss import LIVE_GUIDANCE, live_sample

SEEDS = tuple(range(8))
SILENCE_DB = -40.0
FRAME_SAMPLES = 3200
MODELS = ("untrained", "s4_run2_best", "A", "B", "C")


def layout_of(model_name: str) -> str:
    from .s4b import VARIANTS

    return VARIANTS[model_name]["layout"] if model_name in VARIANTS else "d9"


def spread(outs, x1) -> dict:
    """``outs [K, F, D]`` one-step outputs for K noise seeds, ``x1 [F, D]`` targets
    (scaled). ``shrink`` = output spread around the stretch's mean latent / the
    target's spread around it (1: like the target, 0: always the mean latent);
    ``seed_share`` = the part of the output spread that comes from the noise."""
    outs, x1 = outs.float(), x1.float()
    mu = x1.mean(0)
    seed_var = float(outs.var(0, unbiased=False).mean())
    out_var = float(((outs - mu) ** 2).mean())
    target_var = float(((x1 - mu) ** 2).mean())
    return {"seed_var": seed_var, "out_var_about_mu": out_var, "target_var_about_mu": target_var,
            "shrink": out_var / target_var, "seed_share": seed_var / out_var if out_var else 0.0,
            "live_error": float(((outs - x1) ** 2).mean()),
            "seed_mean_error": float(((outs.mean(0) - x1) ** 2).mean()),
            "out_rms": float(outs.pow(2).mean().sqrt()), "target_rms": float(x1.pow(2).mean().sqrt()),
            "mu_rms": float(mu.pow(2).mean().sqrt()), "out_dist_to_mu": float((outs - mu).pow(2).mean().sqrt())}


def levels(audio: np.ndarray) -> dict:
    a = np.asarray(audio, np.float64)
    fr = a[: len(a) // FRAME_SAMPLES * FRAME_SAMPLES].reshape(-1, FRAME_SAMPLES)
    db = 10 * np.log10((fr ** 2).mean(1) + 1e-12)
    return {"rms_db": float(10 * np.log10((a ** 2).mean() + 1e-12)), "frame_db_p50": float(np.percentile(db, 50)),
            "frame_db_p95": float(np.percentile(db, 95)), "frame_db_max": float(db.max()),
            "speech_share": float((db > SILENCE_DB).mean())}


def live_outputs(model, hidden, seeds, latent_dim: int):
    """The live sampler's latent for every frame of ``hidden [F, H]``, one noise draw per seed."""
    import torch

    outs = []
    for s in seeds:
        g = torch.Generator(device=hidden.device).manual_seed(int(s))
        noise = torch.randn((hidden.shape[0], latent_dim), device=hidden.device, generator=g).to(model.dtype)
        outs.append(live_sample(model.head, hidden, noise, LIVE_GUIDANCE).float())
    return torch.stack(outs)


def decode_levels(model, scaled, chunk: int = 450) -> dict:
    """Decode scaled latents ``[F, D]`` as the server does (unscale, codec), in chunks."""
    raw = model.unscale_latents(scaled)
    audio = [model.codec.decode(raw[a:a + chunk][None])[0].float().clamp(-1.0, 1.0).cpu().numpy()
             for a in range(0, raw.shape[0], chunk)]
    return levels(np.concatenate(audio))


def hidden_and_target(model, seq, target_mean):
    """The predictor hidden states and the scaled targets, as ``stage_a_loss`` takes them."""
    import torch

    from .batch import loss_targets

    pred, _ = loss_targets(seq)
    dev = model.device

    def t(x, dt=None):
        return torch.as_tensor(np.asarray(x), device=dev, dtype=dt)[None]

    emb = model.embed(t(seq.tokens, torch.long), t(seq.model_latents, torch.float32),
                      t(seq.user_latents, torch.float32), t(seq.model_mask), t(seq.user_mask))
    hidden = model.lm(inputs_embeds=emb, use_cache=False).last_hidden_state[0]
    h = hidden[int(pred[0]):int(pred[-1]) + 1]
    x1 = model.scale_latents(torch.as_tensor(np.asarray(target_mean), device=dev)).float()
    return h, x1


def check_model(model, held, std: float, seeds=SEEDS) -> tuple[dict, object]:
    import torch

    hs, xs = [], []
    with torch.no_grad():
        for ex in held:
            h, x1 = hidden_and_target(model, ex.sequence(std, 0), ex.model_mean)
            hs.append(h)
            xs.append(x1)
        h, x1 = torch.cat(hs), torch.cat(xs)
        outs = live_outputs(model, h, seeds, x1.shape[-1])
        res = spread(outs, x1)
        res["frames"] = int(x1.shape[0])
        res["level_out_seed0"] = decode_levels(model, outs[0])
        res["level_seed_mean"] = decode_levels(model, outs.mean(0))
    return res, x1


def _say(obj) -> None:
    def r(v):
        return round(v, 5) if isinstance(v, float) else ({k: r(x) for k, x in v.items()} if isinstance(v, dict) else v)

    print(json.dumps(r(obj)), flush=True)


def main(argv=None) -> None:
    import torch
    from haru import load_model

    from haruseq.cache import _write
    from haruseq.grid import FRAME_S
    from haruseq.run import cards, haru_encoder, latent_stage, load_call

    from .diag import _states, zero_state
    from .freerun import model_dirs
    from .lora import load_adapter, set_lora_state
    from .prompt import prompt_sha
    from .run import SPEAKERS, stretches_for, training_prefix
    from .s4b import OWN, layout_examples, variant_config

    p = argparse.ArgumentParser()
    p.add_argument("recording_id")
    p.add_argument("--calls", default="/workspace/calls")
    p.add_argument("--s3", default="/workspace/s3")
    p.add_argument("--s4", default="/workspace/s4")
    p.add_argument("--out", default="/workspace/s4b")
    p.add_argument("--model-dir", default="/workspace/models/Haru-4B")
    p.add_argument("--cards", default="/workspace/s1/card_de.json")
    a = p.parse_args(argv)
    if not (a.recording_id.isascii() and a.recording_id.isdigit()):
        p.error("recording_id must be digits only")
    t0 = time.time()
    base = Path(a.out) / a.recording_id
    dirs = model_dirs(Path(a.s4) / a.recording_id, base)
    cfg = variant_config("B")
    torch.manual_seed(cfg["seed"])
    model = load_model(a.model_dir)
    call = load_call(Path(a.calls) / a.recording_id)
    s3 = Path(a.s3) / a.recording_id
    lat = latent_stage(call, s3, haru_encoder(model))
    n = min(len(lat[s]) for s in SPEAKERS)
    stretches = stretches_for(call, n, cfg)
    prefix = training_prefix(model, call, lat, OWN, cards(a.cards)[OWN])
    load_adapter(model, dirs["A"], merge=False)
    model.requires_grad_(False)
    model.lm.eval()
    states = _states(model, dirs)
    if set(states) != set(dirs):
        raise SystemExit(f"adapters not loaded: {sorted(set(dirs) - set(states))}")
    states["untrained"] = zero_state(states["A"])
    std = model.codec.config.latent_std
    out = {"seeds": list(SEEDS), "guidance": LIVE_GUIDANCE, "prompt_sha": prompt_sha(prefix),
           "held_s": [round(f * FRAME_S, 1) for f in stretches[1]], "models": {}}
    held_by_layout = {lay: layout_examples(model, call, s3, lat, OWN, prefix, stretches,
                                           {**cfg, "layout": lay})[1] for lay in ("d9", "ontime")}
    for name in MODELS:
        set_lora_state(model, states[name])
        res, x1 = check_model(model, held_by_layout[layout_of(name)], std)
        out["models"][name] = res
        _say({"model": name, **res})
    with torch.no_grad():
        mu = x1.mean(0)
        out["target_level"] = decode_levels(model, x1)
        out["mean_latent_level"] = decode_levels(model, mu.expand_as(x1).contiguous())
    out["minutes"] = round((time.time() - t0) / 60, 1)
    _say({"target_level": out["target_level"], "mean_latent_level": out["mean_latent_level"],
          "minutes": out["minutes"]})
    _write(base / "check.json", json.dumps(out, indent=1).encode())


if __name__ == "__main__":
    main()
