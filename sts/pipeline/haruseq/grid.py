"""Text stream on Haru's 133 ms frame grid.

A frame f covers [f * FRAME_S, (f + 1) * FRAME_S) of the audio. The text token
at conversation frame f is the text input of that frame's position.

Layout parameters (the S3 variants):
- ``lead``: a word's first token is due ``lead`` frames before the frame its
  audio starts in (negative = after; -20 and +20 are the late and early controls).
- ``eop``: "before" puts EOP on the frame before a segment's first text token
  (as Haru's speak_first does; all S3 variants use it, founder option A); "on"
  puts EOP on the frame the text is due and pushes the text one frame later.

Inside a fast segment the one-token-per-frame rule pushes later tokens back,
so the real lead there can be smaller than ``lead``.

At most one token per frame: a token whose frame is taken moves to the next
free frame. A segment is a run of words with gaps shorter than ``pause_min``.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

FRAME_SAMPLES = 3200
SAMPLE_RATE = 24000
FRAME_S = FRAME_SAMPLES / SAMPLE_RATE
PAD_KIND, EOP_KIND, WORD_KIND = 0, 1, 2

# The S3 variants (founder 2026-11-30, option A): EOP always on the frame before
# a segment's first text token; only the text lead varies. Option D adds two
# controls (text 20 frames late and 20 early); FALLBACK is Haru's convention
# when the audio loss cannot separate the real variants.
CONTROLS = ("late20", "early20")
FALLBACK = "lead1"
VARIANTS = {
    "lead-1": {"lead": -1, "eop": "before"},
    "lead0": {"lead": 0, "eop": "before"},
    "lead1": {"lead": 1, "eop": "before"},
    "lead2": {"lead": 2, "eop": "before"},
    "late20": {"lead": -20, "eop": "before"},
    "early20": {"lead": 20, "eop": "before"},
}


@dataclass
class Word:
    start: float
    end: float
    ids: list[int] = field(default_factory=list)


def frame_of(t: float) -> int:
    return int(np.floor(t / FRAME_S + 1e-9))


def segments(words, pause_min: float = 0.4) -> list[list[Word]]:
    out: list[list[Word]] = []
    for w in sorted(words, key=lambda w: w.start):
        if out and w.start - out[-1][-1].end < pause_min:
            out[-1].append(w)
        else:
            out.append([w])
    return out


def text_grid(words, n_frames: int, lead: int, eop: str, pad_id: int, eop_id: int,
              pause_min: float = 0.4):
    """Token id and kind (PAD/EOP/WORD) per frame, both int arrays of n_frames."""
    if eop not in ("before", "on"):
        raise ValueError(eop)
    tok = np.full(n_frames, pad_id, np.int64)
    kind = np.full(n_frames, PAD_KIND, np.int8)
    cursor = 0  # first free frame

    def put(frame, token, k):
        if frame < n_frames:
            tok[frame], kind[frame] = token, k

    for seg in segments(words, pause_min):
        due = frame_of(seg[0].start) - lead
        e = max(due - 1 if eop == "before" else due, cursor)
        put(e, eop_id, EOP_KIND)
        cursor = e + 1
        for w in seg:
            cursor = max(cursor, frame_of(w.start) - lead)
            for t in w.ids:
                put(cursor, t, WORD_KIND)
                cursor += 1
    return tok, kind
