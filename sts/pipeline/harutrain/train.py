"""S4 Stage A training loop and evaluation (numbers only).

``train`` runs AdamW over the LoRA parameters, one window per step, with fresh
input noise and fresh flow-matching noise each step, until the loss flattens
(mean of the last ``window`` steps less than ``rel`` below the window before)
or ``max_steps``. With ``select`` (S4 run 2) it stops on an evaluation instead:
``EarlyStop`` keeps the evaluation with the lowest value and training ends after
``patience`` evaluations in a row without a new best, or at ``max_steps``.
``evaluate`` scores windows with fixed seeds through the same loss as training:
text CE over all frames and over word frames, and the audio loss on the scale
of S3. S4b: ``evaluate(live=True)`` adds ``live_error``, the live sampler's
one-step error (``loss.live_error``), without changing the other numbers;
``train(loss_kw=...)`` passes loss options (``live_weight``) to every step.
S4d: ``evaluate(imf=True)`` adds ``imf_loss``, the iMF boundary-v term (raw MSE),
also without changing the other numbers; with ``loss_kw={"audio_loss": "imf"}`` a
training row's ``audio`` is the iMF term and ``fm`` the ``h=0`` loss.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np

from haruseq.grid import WORD_KIND

from .loss import stage_a_loss


def flattened(losses, window: int = 50, rel: float = 0.02) -> bool:
    if len(losses) < 2 * window:
        return False
    prev, last = float(np.mean(losses[-2 * window:-window])), float(np.mean(losses[-window:]))
    return prev - last < rel * abs(prev)


@dataclass
class EarlyStop:
    """Lowest value wins (a tie keeps the earlier step); ``stop`` after ``patience``
    updates in a row without a new best."""
    patience: int = 3
    best: float = math.inf
    best_step: int | None = None
    since: int = 0

    def update(self, step: int, value: float) -> bool:
        if value < self.best:
            self.best, self.best_step, self.since = value, step, 0
            return True
        self.since += 1
        return False

    @property
    def stop(self) -> bool:
        return self.since >= self.patience


def evaluate(model, examples, kind, latent_std: float, seeds=(0, 1, 2), live: bool = False,
             imf: bool = False) -> dict:
    """Frame-weighted means over the windows of ``examples`` and the seeds."""
    import torch

    ce, mse, word, one, mf = [], [], [], [], []
    was = model.lm.training
    model.lm.eval()
    with torch.no_grad():
        for s in seeds:
            for i, ex in enumerate(examples):
                seed = 1000 * s + i
                g = torch.Generator(device=model.device).manual_seed(seed)
                out = stage_a_loss(model, ex.sequence(latent_std, seed), ex.model_mean, g, checkpoint=False,
                                   live=live, **({"imf": True} if imf else {}))
                ce.append(out["text_frames"].float().cpu().numpy())
                if live:
                    one.append(out["live_frames"].float().cpu().numpy())
                if imf:
                    mf.append(out["imf_frames"].float().cpu().numpy())
                mse.append(out["audio_frames"].float().cpu().numpy())
                word.append(np.asarray(kind)[ex.frames[0]:ex.frames[1]] == WORD_KIND)
    model.lm.train(was)
    ce, mse, word = np.concatenate(ce), np.concatenate(mse), np.concatenate(word)
    k = len(seeds)
    res = {"text_ce_all": float(ce.mean()), "text_ce_word": float(ce[word].mean()),
           "audio_loss": float(mse.mean()), "frames": len(ce) // k, "word_frames": int(word.sum()) // k}
    if live:
        res["live_error"] = float(np.concatenate(one).mean())
    if imf:
        res["imf_loss"] = float(np.concatenate(mf).mean())
    return res


def _ckpt(lm, on: bool) -> None:
    """Non-reentrant checkpointing (the frozen embeddings carry no grad); transformers
    >= 5 renamed gradient_checkpointing_* to activation_checkpointing_*."""
    new = hasattr(lm, "activation_checkpointing_enable")
    if not on:
        (lm.activation_checkpointing_disable if new else lm.gradient_checkpointing_disable)()
    elif new:
        lm.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
    else:
        lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})


def train(model, examples, latent_std: float, *, lr: float = 1e-4, max_steps: int = 1000,
          min_steps: int = 100, window: int = 50, rel: float = 0.02, seed: int = 0,
          grad_clip: float = 1.0, grad_ckpt: bool = True, eval_every: int = 0, eval_fn=None,
          select=None, patience: int = 3, on_best=None, log=None, loss_kw: dict | None = None) -> dict:
    """With ``select`` (row -> value, lower is better) every ``eval_fn`` row feeds an
    ``EarlyStop``; ``on_best(step)`` runs on each new best (save the checkpoint
    there), and the flat-loss rule is off."""
    import torch

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    if grad_ckpt:
        _ckpt(model.lm, True)
    model.lm.train()
    curve, evals, losses = [], [], []
    early = EarlyStop(patience) if select else None
    stopped, t0 = "max_steps", time.time()
    try:
        for step in range(max_steps):
            ex = examples[step % len(examples)]
            s = 100_000 * seed + step
            g = torch.Generator(device=model.device).manual_seed(s)
            ts = time.time()
            out = stage_a_loss(model, ex.sequence(latent_std, s), ex.model_mean, g, checkpoint=grad_ckpt,
                               **(loss_kw or {}))
            out["loss"].backward()
            gn = torch.nn.utils.clip_grad_norm_(params, grad_clip)
            opt.step()
            opt.zero_grad(set_to_none=True)
            row = {"step": step + 1, **{k: float(out[k].detach()) for k in ("loss", "text", "audio", "live", "fm", "imf_adaptive")
                                   if k in out},
                   "grad_norm": float(gn), "seconds": round(time.time() - ts, 3)}
            curve.append(row)
            losses.append(row["loss"])
            if log:
                log(row)
            if eval_fn and eval_every and (step + 1) % eval_every == 0:
                evals.append({"step": step + 1, **eval_fn()})
                if log:
                    log(evals[-1])
                if early and early.update(step + 1, select(evals[-1])) and on_best:
                    on_best(step + 1)
                if early and early.stop:
                    stopped = "patience"
                    break
            if not early and step + 1 >= min_steps and flattened(losses, window, rel):
                stopped = "flat"
                break
    finally:
        if grad_ckpt:
            _ckpt(model.lm, False)
        model.lm.eval()
    out = {"curve": curve, "evals": evals, "steps": len(curve), "stopped": stopped,
           "seconds": round(time.time() - t0, 1)}
    if early:
        out.update(best_step=early.best_step, best=early.best)
    return out
