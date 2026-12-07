"""Training examples in the D9 layout and their loss targets (numpy only).

An example is one window of the stretch: the card + voice reference prefix,
then the window's text grid (lead 1, EOP before the first token) and both
speakers' latent means. Each step noises the audio inputs again the way
``codec.sample`` does (``haruseq.teacher.noisy``); targets stay the clean means.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from haruseq.sequence import Streams, build_sequence
from haruseq.teacher import noisy, windows


def loss_targets(seq: Streams) -> tuple[np.ndarray, np.ndarray]:
    """(predictor positions, text targets): position ``start - 1 + t`` predicts frame ``t``.

    Only conversation frames are targets, so the card, the voice reference and
    the user channel carry no loss (C3).
    """
    s, n = seq.start, len(seq)
    assert s >= 1, "a conversation needs at least one prefix position to predict from"
    return np.arange(s - 1, n - 1), seq.tokens[s:].copy()


@dataclass
class Example:
    prefix: Streams
    text: np.ndarray        # [W] int64, the D9 text grid
    model_mean: np.ndarray  # [W, D] latent means of the model speaker (the audio target)
    user_mean: np.ndarray   # [W, D] latent means of the user speaker (input only)
    frames: tuple[int, int]

    def sequence(self, latent_std: float, seed: int) -> Streams:
        return build_sequence(self.prefix, self.text, noisy(self.model_mean, latent_std, 2 * seed),
                              noisy(self.user_mean, latent_std, 2 * seed + 1))


def examples(prefix: Streams, ids: np.ndarray, own: np.ndarray, other: np.ndarray,
             stretch: tuple[int, int], window: int) -> list[Example]:
    """The stretch ``(a, b)`` cut into windows of at most ``window`` frames."""
    a, b = stretch
    return [Example(prefix, ids[a + x:a + y], own[a + x:a + y], other[a + x:a + y], (a + x, a + y))
            for x, y in windows(b - a, window)]
