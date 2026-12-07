"""Pick the training stretch (most speaker changes) and a held-out stretch.

Both are frame ranges ``(a, b)`` on Haru's 133 ms grid. They never overlap
each other or any range in ``avoid`` (the S3 voice reference clips).
"""
from __future__ import annotations

import numpy as np

from audio_common.intervals import merge
from haruseq.grid import FRAME_S

JOIN_GAP = 0.4  # pauses shorter than this inside one speaker's speech are not a turn end


def speaker_changes(speech: dict, join_gap: float = JOIN_GAP) -> np.ndarray:
    """Times (s) where a turn starts by a speaker other than the previous turn's."""
    turns = sorted((s, spk) for spk, iv in speech.items() for s, _ in merge(iv, gap=join_gap))
    return np.array([s for (s, spk), (_, prev) in zip(turns[1:], turns[:-1]) if spk != prev], float)


def _free(a: int, b: int, taken) -> bool:
    return all(b <= c or d <= a for c, d in taken)


def _best(changes_f: np.ndarray, n: int, length: int, taken) -> tuple[int, int]:
    best, best_count = None, -1
    for a in range(0, n - length + 1):
        if not _free(a, a + length, taken):
            continue
        count = int(np.searchsorted(changes_f, a + length) - np.searchsorted(changes_f, a))
        if count > best_count:
            best, best_count = (a, a + length), count
    if best is None:
        raise ValueError(f"no free stretch of {length} frames")
    return best


def pick_stretches(speech: dict, n_frames: int, avoid, train_frames: int = 4500,
                   heldout_frames: int = 2250) -> tuple[tuple[int, int], tuple[int, int]]:
    """(train, held_out): each the free window with the most speaker changes."""
    changes_f = np.sort(speaker_changes(speech) / FRAME_S)
    taken = [tuple(x) for x in avoid]
    train = _best(changes_f, n_frames, train_frames, taken)
    held = _best(changes_f, n_frames, heldout_frames, taken + [train])
    return train, held
