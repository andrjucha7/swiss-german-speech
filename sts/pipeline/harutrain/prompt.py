"""The training prompt of an adapter: card + voice reference, saved next to it.

The live server must start every conversation from exactly the prefix the
adapter was trained on (S4 run 2). ``save_prompt`` writes the prefix streams as
``prompt.npz`` (mode 600: the reference latents are call data and stay on the
volume); ``load_prompt`` reads them back bit for bit. ``prompt_sha`` and
``describe`` are numbers only, for logs and reports.
"""
from __future__ import annotations

import hashlib
import io
from pathlib import Path

import numpy as np

from haruseq.cache import _write
from haruseq.sequence import Streams

from .lora import _private_dir

NAME = "prompt.npz"
FIELDS = ("tokens", "model_latents", "user_latents", "model_mask", "user_mask")


def save_prompt(prefix: Streams, directory) -> Path:
    buf = io.BytesIO()
    np.savez(buf, **{f: getattr(prefix, f) for f in FIELDS})
    path = _private_dir(Path(directory)) / NAME
    _write(path, buf.getvalue())
    return path


def load_prompt(directory) -> Streams:
    with np.load(Path(directory) / NAME) as z:
        arrays = {f: z[f] for f in FIELDS}
    return Streams(**arrays, start=len(arrays["tokens"]))


def prompt_sha(prefix: Streams) -> str:
    h = hashlib.sha256()
    for f in FIELDS:
        a = np.ascontiguousarray(getattr(prefix, f))
        h.update(f"{f}:{a.dtype.str}:{a.shape}".encode())
        h.update(a.tobytes())
    return h.hexdigest()[:16]


def describe(prefix: Streams) -> dict:
    """Positions, card tokens (no model audio) and reference frames (model audio)."""
    ref = int(np.asarray(prefix.model_mask).sum())
    return {"positions": len(prefix), "card_tokens": len(prefix) - ref, "ref_frames": ref}
