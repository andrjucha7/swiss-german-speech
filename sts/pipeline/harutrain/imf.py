"""S4d: the Improved MeanFlow (iMF) boundary-v audio loss through the frozen head.

Haru's head is Flow Matching distilled into MeanFlow (``docs/research/
haru-finetune-recipes.md`` Q2). The community recipe haru_self
(``haru/training/objective.py``) trains with iMF Algorithm 1, boundary-v variant;
this module follows it line by line:

- **Paper time** (iMF, MeanFlow): data at ``t = 0``, noise at ``t = 1``;
  ``z = (1 - t) x + t e``; target ``e - x``; ``u(z, t, r)`` the mean velocity from
  ``t`` down to ``r <= t``.
- **Haru's clock** (``MeanFlowHead``, commit 7fe6b76): noise at 0, data at 1,
  ``velocity(z, cond, t, h, w)`` is the mean velocity over ``[t, t + h]``,
  ``sample`` takes ``z += h * velocity`` from ``t = 0``. So the paper's ``(t, r)``
  is Haru's start ``1 - t`` with interval ``h = t - r``, and
  ``u_paper = -velocity``. One jump from paper ``t = 1`` to ``r = 0`` is the live
  sampler's ``noise + velocity(noise, 0, 1)``.
- **Compound prediction:** ``V = u(z, t, r) + (t - r) sg(du/dt)``, the JVP taken
  with tangent ``(v, 1, 0)``, ``v = u(z, t, t)`` (the head's own instantaneous
  velocity, not the data target). With ``r = t``, ``V = u(z, t, t)``: plain flow
  matching at ``h = 0``, i.e. the S4 audio loss.
- **Times:** two logit-normal(-0.4, 1) draws, ``t`` the larger, ``r`` the smaller;
  half the samples get ``r = t`` (FM anchors).
- **Adaptive weight:** per sample ``||V - (e - x)||^2 / sg(||.||^2 + 0.01)^1``.
  The reported value is the raw MSE (mean over latent dims, the S4 scale); the
  gradient is the adaptive one.
- **Guidance 1** in training (founder 2026-12-05; Haru's unconditional input is
  unknown). The head itself stays frozen; gradients reach only the LoRA through
  the hidden states.

``head_velocity`` is ``MeanFlowHead.velocity`` with one ``t`` and ``h`` per row
(the head takes Python floats only); it calls the head's own submodules.
"""
from __future__ import annotations

IMF = {"p_mean": -0.4, "p_std": 1.0, "fm_proportion": 0.5, "norm_power": 1.0, "norm_eps": 0.01,
       "guidance": 1.0}


def head_velocity(head, z, cond, t, h, guidance):
    """``MeanFlowHead.velocity`` (haru 7fe6b76) with ``t``, ``h`` as tensors ``[B]`` (or floats)."""
    import torch
    import torch.nn.functional as F

    batch, dtype = z.shape[0], z.dtype

    def scalar(value):
        if torch.is_tensor(value):
            value = value.to(device=z.device, dtype=dtype)
            return value.expand(batch) if value.ndim == 0 else value.reshape(batch)
        return torch.full((batch,), value, device=z.device, dtype=dtype)

    c = cond + head.t_embed(scalar(t))
    c = c + head.dt_embed(scalar(head.config.interval_embed))
    c = c + head.h_embed(scalar(h))
    c = c + head.omega_embed((1.0 - 1.0 / guidance.float()).to(dtype))
    c = F.silu(c)
    x = head.latent_proj(z)
    for layer in head.layers:
        x = layer(x, c)
    return head.final(x, c)


def paper_u(head, cond, guidance):
    """``u_paper(z, t, r)`` in paper time from Haru's head."""
    def fn(value, end, start):
        return -head_velocity(head, value, cond, 1 - end, end - start, guidance)
    return fn


def compound_v(head, cond, z, t, r, guidance):
    """(``V = u(z, t, r) + (t - r) sg(du/dt)``, ``du/dt``), iMF Algorithm 1 boundary-v."""
    import torch

    fn = paper_u(head, cond, guidance)
    with torch.no_grad():
        v = fn(z, t, t)
    u, du_dt = torch.func.jvp(fn, (z, t, r), (v, torch.ones_like(t), torch.zeros_like(r)))
    return u + (t - r)[:, None].to(u.dtype) * du_dt.detach(), du_dt


def one_jump(head, cond, noise, guidance):
    """The loss path from paper ``t = 1`` to ``r = 0``: ``z_0 = z_1 - 1 * u(z_1, 1, 0)``."""
    import torch

    one = torch.ones(noise.shape[0], device=noise.device)
    u = paper_u(head, cond, guidance)(noise, one, torch.zeros_like(one))
    return noise - u


def sample_times(n: int, generator, device=None, p_mean=IMF["p_mean"], p_std=IMF["p_std"],
                 fm_proportion=IMF["fm_proportion"]):
    """(t, r) in paper time, ``t >= r``; a share ``fm_proportion`` has ``r = t``."""
    import torch

    def ln():
        return torch.sigmoid(torch.randn(n, device=device, generator=generator) * p_std + p_mean)

    first, second = ln(), ln()
    t, r = torch.maximum(first, second), torch.minimum(first, second)
    anchor = torch.rand(n, device=device, generator=generator) < fm_proportion
    return t, torch.where(anchor, t, r)


def imf_frames(head, cond, x1, noise, t, r, guidance, eps=IMF["norm_eps"], power=IMF["norm_power"]) -> dict:
    """Per frame: ``raw`` (MSE over latent dims), ``sq_sum`` and ``adaptive`` (the
    weighted term the gradient comes from). ``x1`` the scaled target, ``noise`` the
    paper's ``e``; ``t``, ``r`` in paper time."""
    z = ((1 - t)[:, None] * x1.float() + t[:, None] * noise.float()).to(cond.dtype)
    V, du_dt = compound_v(head, cond, z, t, r, guidance)
    sq = (V.float() - (noise.float() - x1.float())) ** 2
    sq_sum = sq.sum(-1)
    adaptive = sq_sum / (sq_sum.detach() + eps).pow(power)
    return {"raw": sq.mean(-1), "sq_sum": sq_sum, "adaptive": adaptive,
            "du_dt_norm": du_dt.detach().float().norm(dim=-1)}
