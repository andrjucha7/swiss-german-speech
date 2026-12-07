"""Card + voice reference prefix and the full training sequence, in numpy.

Mirrors ``haru.prompt.build_prompt(speak_first=False)`` at commit 7fe6b76:

    position:  [0, P)          [P, S)                 [S, ...)
    text:      system card     PAD ... PAD EOP        text grid
    model:     -               reference latents      model audio latents
    user:      -               -                      user audio latents

The reference latents are passed in already sampled (``codec.sample`` of the
encoded clip), so this module needs no torch. test_prefix_haru.py checks it
against Haru's own builder on the pod (C2).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def card_ids(tokenizer, card_text: str) -> list[int]:
    if not card_text:
        return []
    text = f"<|im_start|>system\n{card_text}<|im_end|>\n"
    return list(tokenizer.encode(text, add_special_tokens=False).ids)


@dataclass
class Streams:
    tokens: np.ndarray         # [n] int64
    model_latents: np.ndarray  # [n, D] float32
    user_latents: np.ndarray   # [n, D] float32
    model_mask: np.ndarray     # [n] bool
    user_mask: np.ndarray      # [n] bool
    start: int = 0             # first conversation position

    def __len__(self) -> int:
        return len(self.tokens)


def build_prefix(card: list[int], ref_latents: np.ndarray, pad_id: int, eop_id: int) -> Streams:
    ref_latents = np.asarray(ref_latents, np.float32)
    n_ref, dim = ref_latents.shape
    ref_tok = [pad_id] * (n_ref - 1) + [eop_id] if n_ref else []
    grid = [pad_id] if not card and not n_ref else []
    tokens = np.array(list(card) + ref_tok + grid, np.int64)
    n, n_card, n_grid = len(tokens), len(card), len(grid)
    model = np.zeros((n, dim), np.float32)
    model[n_card:n_card + n_ref] = ref_latents
    pos = np.arange(n)
    return Streams(tokens, model, np.zeros((n, dim), np.float32),
                   pos >= n_card, pos >= n - n_grid, start=n)


def build_sequence(prefix: Streams, text: np.ndarray, model_latents: np.ndarray,
                   user_latents: np.ndarray) -> Streams:
    n = len(text)
    assert len(model_latents) == n and len(user_latents) == n
    on = np.ones(n, bool)
    return Streams(
        np.concatenate([prefix.tokens, np.asarray(text, np.int64)]),
        np.concatenate([prefix.model_latents, np.asarray(model_latents, np.float32)]),
        np.concatenate([prefix.user_latents, np.asarray(user_latents, np.float32)]),
        np.concatenate([prefix.model_mask, on]),
        np.concatenate([prefix.user_mask, on]),
        start=len(prefix),
    )
