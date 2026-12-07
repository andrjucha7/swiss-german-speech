"""Stage A loss: text CE + flow matching at h=0 through the frozen head.

Both terms are plain means over the conversation frames and weighted 1; PAD
frames are not down-weighted. The audio term mirrors ``haruseq.teacher``
(``z = (1 - t) x0 + t x1``, target ``x1 - x0``, guidance 1, the ``T_GRID``
times) with fresh noise from ``generator``, so its value is on the same scale
as the S3 audio loss. With ``checkpoint`` the vocabulary logits and the head
passes are recomputed in the backward pass instead of stored.

S4b variant B adds the live sampler's one-step error (``live``): the head's
``sample`` as ``haru.session.DuplexSession`` calls it (``t = 0``, ``h = 1``,
guidance 1.5, the head's interval embed) on the same predictor hidden states,
against the scaled latent mean of the frame. Its noise is drawn after the h=0
noises, so the h=0 term stays S4's. ``live_weight`` 0 (S4) leaves the loss as it
was; ``live`` also computes the term for evaluation without adding it.

S4d (``imf.py``): ``audio_loss="imf"`` trains the iMF boundary-v loss instead of the
``h=0`` term (text and audio still 1:1). The ``h=0`` term is then computed without
gradient and kept as ``fm``. ``imf=True`` computes the iMF term for evaluation
only. The iMF noise and times are drawn after the ``h=0`` and live draws, so those
two terms keep their S4 / S4b values.
"""
from __future__ import annotations

import numpy as np

from haruseq.teacher import T_GRID

from .batch import loss_targets

LIVE_GUIDANCE = 1.5  # haru.session.DuplexConfig().guidance_scale at commit 7fe6b76


def live_sample(head, hidden, noise, guidance=LIVE_GUIDANCE, steps: int | None = None):
    """``MeanFlowHead.sample`` (haru 7fe6b76) without ``no_grad``: the live sampler's
    output for ``hidden [B, H]`` and ``noise [B, D]``, differentiable in ``hidden``."""
    import torch

    steps = steps or head.config.num_steps
    if not torch.is_tensor(guidance):
        guidance = torch.full((noise.shape[0],), float(guidance), device=noise.device)
    cond = head.cond_proj(hidden.to(noise.dtype))
    z, h = noise, 1.0 / steps
    for i in range(steps):
        z = z + h * head.velocity(z, cond, i * h, h, guidance)
    return z


def live_error(model, hidden, x1, noise, guidance=LIVE_GUIDANCE):
    """Per frame: mean squared error of the live sampler's latent against ``x1`` (scaled)."""
    return ((live_sample(model.head, hidden, noise, guidance).float() - x1) ** 2).mean(-1)


def stage_a_loss(model, seq, target_mean, generator, t_grid=T_GRID, chunk: int = 256,
                 checkpoint: bool = True, live: bool = False, live_weight: float = 0.0,
                 live_guidance: float = LIVE_GUIDANCE, audio_loss: str = "fm", imf: bool = False,
                 imf_opts: dict | None = None) -> dict:
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint as ckpt

    dev, dtype = model.device, model.dtype
    pred, text = loss_targets(seq)

    def t(x, dt=None):
        return torch.as_tensor(np.asarray(x), device=dev, dtype=dt)[None]

    emb = model.embed(t(seq.tokens, torch.long), t(seq.model_latents, torch.float32),
                      t(seq.user_latents, torch.float32), t(seq.model_mask), t(seq.user_mask))
    hidden = model.lm(inputs_embeds=emb, use_cache=False).last_hidden_state[0]
    h = hidden[int(pred[0]):int(pred[-1]) + 1]
    target = torch.as_tensor(text, device=dev, dtype=torch.long)

    def run(fn, *args):
        return ckpt(fn, *args, use_reentrant=False) if checkpoint else fn(*args)

    def ce(hc, tc):
        return F.cross_entropy(model.logits(hc), tc, reduction="none")

    text_frames = torch.cat([run(ce, h[a:a + chunk], target[a:a + chunk]) for a in range(0, len(h), chunk)])

    head = model.head
    x1 = model.scale_latents(torch.as_tensor(np.asarray(target_mean), device=dev)).float()
    guidance = torch.ones(len(h), device=dev)

    def fm(hh, x0, tt):
        cond = head.cond_proj(hh.to(dtype))
        z = (1 - tt) * x0 + tt * x1
        v = head.velocity(z.to(dtype), cond, tt, 0.0, guidance).float()
        return ((v - (x1 - x0)) ** 2).mean(-1)

    if audio_loss not in ("fm", "imf"):
        raise ValueError(f"audio_loss must be fm or imf, not {audio_loss!r}")
    audio_frames = 0
    with torch.no_grad() if audio_loss == "imf" else _nullcontext():
        for tt in t_grid:
            x0 = torch.randn(x1.shape, device=dev, generator=generator)
            audio_frames = audio_frames + run(fm, h, x0, tt)
    audio_frames = audio_frames / len(t_grid)
    text_loss, fm_loss = text_frames.mean(), audio_frames.mean()
    out = {"loss": text_loss + fm_loss, "text": text_loss, "audio": fm_loss,
           "text_frames": text_frames, "audio_frames": audio_frames}
    if live or live_weight:
        noise = torch.randn(x1.shape, device=dev, generator=generator).to(dtype)

        def one_step(hh, nn):
            return live_error(model, hh, x1, nn, live_guidance)

        out["live_frames"] = run(one_step, h, noise)
        out["live"] = out["live_frames"].mean()
        if live_weight:
            out["loss"] = out["loss"] + live_weight * out["live"]
    if imf or audio_loss == "imf":
        from .imf import IMF, imf_frames, sample_times

        o = {**IMF, **(imf_opts or {})}
        n = x1.shape[0]
        e = torch.randn(x1.shape, device=dev, generator=generator)
        t, r = sample_times(n, generator, dev, o["p_mean"], o["p_std"], o["fm_proportion"])
        g = torch.full((n,), float(o["guidance"]), device=dev)
        f = imf_frames(head, head.cond_proj(h.to(dtype)), x1, e, t, r, g, o["norm_eps"], o["norm_power"])
        out["imf_frames"], out["imf"], out["imf_adaptive"] = f["raw"], f["raw"].mean(), f["adaptive"].mean()
        if audio_loss == "imf":
            # haru_self: report the raw MSE, take the gradient of the adaptive term
            audio = out["imf_adaptive"] + (out["imf"] - out["imf_adaptive"]).detach()
            out.update(fm=fm_loss, fm_frames=audio_frames, audio=audio, audio_frames=f["raw"],
                       loss=out["loss"] - fm_loss + audio)
    return out


class _nullcontext:
    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False
