"""S4c chunk layout: one text chunk per speech segment, written ahead of the audio.

Haru writes its text "in chunks", not word by word (Haru README and blog; see
``docs/research/haru-finetune-recipes.md`` Q1). Per speech segment (words with
gaps shorter than ``pause_min``, as ``haruseq.grid.segments``):

1. All the segment's text tokens go back to back, one per frame, in order,
   starting ``lead`` frames before the frame of the segment's audio onset.
2. If a token would then come after its word's audio end, the whole chunk
   starts earlier (so no token is after its word's end).
3. EOP sits on the frame directly before the chunk's first token; PAD fills
   the rest.
4. A backward pass over the call keeps chunks apart: a chunk ends before the
   next chunk's EOP, so an earlier chunk moves earlier, never later.
5. A forward pass repairs the only case the backward pass cannot place: a
   chunk that would need frames before frame 0 starts at frame 0 instead
   (its tokens come out late; that share is reported, not hidden).

Words whose audio starts at or after ``n_frames`` are dropped, and tokens that
land at or after ``n_frames`` too, as in D9. The same S3 word timestamps and
tokens go in; audio and latents do not change.
"""
from __future__ import annotations

import numpy as np

from haruseq.grid import EOP_KIND, PAD_KIND, WORD_KIND, frame_of, segments

LEADS = (1, 2)


def chunk_frames(words, n_frames: int, lead: int = 1, pause_min: float = 0.4):
    """(token frames, word index per token, EOP frame per segment), int64 arrays.

    The word index refers to ``words`` as given (like ``diag_tests.token_frames``)."""
    index = {id(w): i for i, w in enumerate(words)}
    segs = []  # per segment: (word index per token, latest start frame of the chunk)
    for seg in segments(words, pause_min):
        seg = [w for w in seg if frame_of(w.start) < n_frames]
        wi = [index[id(w)] for w in seg for _ in w.ids]
        if not wi:
            continue
        ends = [frame_of(w.end) for w in seg for _ in w.ids]
        start = min(frame_of(seg[0].start) - lead, *(e - j for j, e in enumerate(ends)))
        segs.append((wi, start))

    starts = [s for _, s in segs]
    bound = None  # the next chunk's EOP frame
    for k in range(len(segs) - 1, -1, -1):
        if bound is not None:
            starts[k] = min(starts[k], bound - len(segs[k][0]))
        bound = starts[k] - 1
    cursor = 0
    for k in range(len(segs)):
        starts[k] = max(starts[k], cursor + 1)  # EOP at start - 1 >= cursor
        cursor = starts[k] + len(segs[k][0])

    frames, word_idx = [], []
    for (wi, _), s in zip(segs, starts):
        for j, w in enumerate(wi):
            if s + j < n_frames:
                frames.append(s + j)
                word_idx.append(w)
    eops = [s - 1 for s in starts if s - 1 < n_frames]
    return np.array(frames, np.int64), np.array(word_idx, np.int64), np.array(eops, np.int64)


def chunk_grid(words, n_frames: int, lead: int, pad_id: int, eop_id: int, pause_min: float = 0.4):
    """Token id and kind (PAD/EOP/WORD) per frame, like ``haruseq.grid.text_grid``."""
    tok = np.full(n_frames, pad_id, np.int64)
    kind = np.full(n_frames, PAD_KIND, np.int8)
    frames, word_idx, eops = chunk_frames(words, n_frames, lead, pause_min)
    tok[eops], kind[eops] = eop_id, EOP_KIND
    nth = {}
    for f, wi in zip(frames.tolist(), word_idx.tolist()):
        j = nth.get(wi, 0)
        nth[wi] = j + 1
        tok[f], kind[f] = words[wi].ids[j], WORD_KIND
    return tok, kind


def late_stats(words, n_frames: int, stretch, pause_min: float = 0.4) -> dict:
    """C1 numbers: tokens after their word's onset / end on ``stretch``, D9 (lead 1)
    and the chunk layout at leads 1 and 2."""
    from .diag_tests import lateness, token_frames

    out = {"d9": lateness(words, *token_frames(words, n_frames, 1, "before", pause_min), stretch)}
    for lead in LEADS:
        fr, wi, _ = chunk_frames(words, n_frames, lead, pause_min)
        out[f"chunk{lead}"] = lateness(words, fr, wi, stretch)
    return out


def cut_words(words, held) -> list:
    """S4d C2: ``words`` without every word whose audio touches the held-out frames
    ``held = (a, b)`` (frame of its start before ``b`` and frame of its end at or after
    ``a``). A chunk layout built from the rest has no held-out word's token anywhere."""
    a, b = held
    return [w for w in words if not (frame_of(w.start) < b and frame_of(w.end) >= a)]


def leaked_tokens(words, layout_words, n_frames: int, lead: int, held, windows, pause_min: float = 0.4) -> int:
    """Tokens of the chunk layout built from ``layout_words`` that sit in ``windows``
    (training frame ranges) and belong to a word touching ``held``."""
    a, b = held
    frames, word_idx, _ = chunk_frames(layout_words, n_frames, lead, pause_min)
    held_ids = {id(w) for w in words if frame_of(w.start) < b and frame_of(w.end) >= a}
    in_win = np.zeros(n_frames, bool)
    for x, y in windows:
        in_win[x:y] = True
    return int(sum(1 for f, wi in zip(frames.tolist(), word_idx.tolist())
                   if in_win[f] and id(layout_words[wi]) in held_ids))
