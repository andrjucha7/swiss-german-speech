"""Choose the voice reference: ~10 s of the model speaker, cut from the same call.

The window starts on a frame, holds no speech of the other speaker, and has the
most speech of the model speaker. Its frames are excluded from scoring.
"""
from __future__ import annotations

from audio_common.intervals import intersect, total

from .grid import FRAME_S


def pick_reference(own, other, duration: float, length: float = 10.0) -> tuple[float, float]:
    n = round(length / FRAME_S)
    span = n * FRAME_S
    best, best_speech = None, 0.0
    f = 0
    while (f + n) * FRAME_S <= duration + 1e-9:
        a, b = f * FRAME_S, f * FRAME_S + span
        if total(intersect([(a, b)], other)) == 0.0:
            speech = total(intersect([(a, b)], own))
            if speech > best_speech + 1e-9:
                best, best_speech = (a, b), speech
        f += 1
    if best is None:
        raise ValueError("no reference window without the other speaker")
    return best
