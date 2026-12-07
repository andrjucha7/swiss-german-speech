"""Teacher-forced scoring of the frozen Haru-4B over one conversation window.

Position ``start - 1 + t`` (the hidden state after the prefix and frames
``< t``) predicts conversation frame ``t``: its text token through the tied
embedding and its model latent through the MeanFlow head. This mirrors
``haru.session`` (``start`` emits frame 0 from the last prompt position).

The audio loss is plain flow matching at ``h = 0`` and guidance 1, the
consistent special case of the head's mean-velocity definition
(``haru-training-scope.md`` §3): ``z = (1 - t) x0 + t x1``, target ``x1 - x0``,
``x1`` the scaled codec mean of the next frame, on a fixed t grid with seeded
noise. Only numbers leave this module.
"""
from __future__ import annotations

import numpy as np

PREFILL_CHUNK = 512
LOGIT_CHUNK = 256
T_GRID = (0.1, 0.3, 0.5, 0.7, 0.9)


def windows(n_frames: int, size: int = 2250) -> list[tuple[int, int]]:
    return [(a, min(a + size, n_frames)) for a in range(0, n_frames, size)]


def scored(n_frames: int, exclude: tuple[int, int]) -> np.ndarray:
    m = np.ones(n_frames, bool)
    m[exclude[0]:exclude[1]] = False
    return m


def noisy(mean: np.ndarray, latent_std: float, seed: int) -> np.ndarray:
    """Haru's ``codec.sample`` applied frame by frame (one noise scale per frame)."""
    rng = np.random.default_rng(seed)
    mean = np.asarray(mean, np.float32)
    scale = rng.standard_normal((mean.shape[0], 1)).astype(np.float32)
    noise = rng.standard_normal(mean.shape).astype(np.float32)
    return mean + scale * (latent_std / 0.8) * noise


def score_window(model, seq, target_mean: np.ndarray, stream_ids, seed: int = 0) -> dict:
    """Per-frame arrays for the conversation frames of ``seq`` (a ``Streams``).

    Returns logp_target, pad_logit, eop_logit, argmax_ok, audio_mse (numpy).
    ``stream_ids`` = (pad_id, eop_id), recomputed in fp32 as the session does.
    """
    import torch

    dev = model.device
    S, n = seq.start, len(seq)
    W = n - S

    def t(x, dtype=None):
        return torch.as_tensor(x, device=dev, dtype=dtype)[None]

    tokens = t(seq.tokens, torch.long)
    ml, ul = t(seq.model_latents, torch.float32), t(seq.user_latents, torch.float32)
    mm, um = t(seq.model_mask), t(seq.user_mask)
    out = {k: [] for k in ("logp_target", "pad_logit", "eop_logit", "argmax_ok", "audio_mse")}
    with torch.no_grad():
        cache = model.new_cache()
        hs = []
        for a in range(0, n, PREFILL_CHUNK):
            b = min(n, a + PREFILL_CHUNK)
            emb = model.embed(tokens[:, a:b], ml[:, a:b], ul[:, a:b], mm[:, a:b], um[:, a:b])
            hs.append(model(emb, cache)[0])
        hidden = torch.cat(hs)[S - 1:S - 1 + W]  # [W, H]
        del hs, cache
        target = tokens[0, S:]
        ids = torch.as_tensor(list(stream_ids), device=dev, dtype=torch.long)
        for a in range(0, W, LOGIT_CHUNK):
            h = hidden[a:a + LOGIT_CHUNK]
            logits = model.logits(h)
            fp = model.logits_fp32(h, ids)
            logits[:, ids] = fp
            logp = torch.log_softmax(logits, dim=-1)
            tg = target[a:a + LOGIT_CHUNK]
            out["logp_target"].append(logp.gather(1, tg[:, None])[:, 0].cpu().numpy())
            out["argmax_ok"].append((logits.argmax(-1) == tg).cpu().numpy())
            out["pad_logit"].append(fp[:, 0].cpu().numpy())
            out["eop_logit"].append(fp[:, 1].cpu().numpy())
            del logits, logp

        head = model.head
        dtype = model.dtype
        x1 = model.scale_latents(torch.as_tensor(target_mean, device=dev)).float()
        cond = head.cond_proj(hidden.to(dtype))
        g = torch.Generator(device=dev).manual_seed(seed)
        guidance = torch.ones(W, device=dev)
        mse = torch.zeros(W, device=dev)
        for tt in T_GRID:
            x0 = torch.randn(x1.shape, device=dev, generator=g)
            z = (1 - tt) * x0 + tt * x1
            v = head.velocity(z.to(dtype), cond, tt, 0.0, guidance).float()
            mse += ((v - (x1 - x0)) ** 2).mean(-1)
        out["audio_mse"].append((mse / len(T_GRID)).cpu().numpy())
    return {k: np.concatenate(v) for k, v in out.items()}
