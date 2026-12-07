"""S4b variant A, "words on time": the D9 text grid with late tokens moved earlier.

D9 (lead 1, EOP directly before a segment's first token) places one token per
frame from a word's due frame on, so in fast speech the tokens of a word pile
up behind its audio (S4 diagnosis: about 29 % after the word's onset, 18 %
after its end). Variant A keeps every D9 token that is on time and moves the
others earlier, never later:

1. Each token's latest frame is ``min(its D9 frame, the frame of its word's
   audio onset)``.
2. A backward pass over the whole call keeps one token per frame and the token
   order: a token goes to its latest frame or, if that is taken, to the frame
   before the next token. A segment's EOP goes on the frame directly before its
   first token, and the previous segment must end before that EOP.
3. A forward pass repairs the only case the backward pass cannot place: a burst
   at the start of the call that would need frames before frame 0. There the
   tokens stay in order from frame 0 on (they come out late; C1 allows 5 %).

The same S3 word timestamps and tokens go in; audio and latents do not change.
Tokens whose word starts at or after ``n_frames`` are dropped, as in D9.
"""
from __future__ import annotations

import numpy as np

from haruseq.grid import EOP_KIND, PAD_KIND, WORD_KIND, frame_of, segments

from .diag_tests import token_frames


def ontime_frames(words, n_frames: int, lead: int = 1, pause_min: float = 0.4):
    """(token frames, word index per token, EOP frame per segment), all int64 arrays.

    The word index refers to ``words`` as given (like ``diag_tests.token_frames``)."""
    index = {id(w): i for i, w in enumerate(words)}
    d9, d9_word = token_frames(words, n_frames, lead, "before", pause_min)
    d9_of = {}
    for f, wi in zip(d9.tolist(), d9_word.tolist()):
        d9_of.setdefault(wi, []).append(f)

    segs = []  # per segment: list of (word index, latest frame) per token
    for seg in segments(words, pause_min):
        toks = []
        for w in seg:
            wi = index[id(w)]
            onset = frame_of(w.start)
            if onset >= n_frames:
                continue
            placed = d9_of.get(wi, [])
            for j in range(len(w.ids)):
                d9f = placed[j] if j < len(placed) else n_frames  # D9 dropped it past the end
                toks.append((wi, min(d9f, onset)))
        if toks:
            segs.append(toks)

    # backward: latest possible frame, one per frame, order kept
    frames = [[0] * len(t) for t in segs]
    eops = [0] * len(segs)
    bound = n_frames
    for k in range(len(segs) - 1, -1, -1):
        for j in range(len(segs[k]) - 1, -1, -1):
            bound = min(segs[k][j][1], bound - 1)
            frames[k][j] = bound
        bound -= 1
        eops[k] = bound

    # forward repair: nothing before frame 0
    cursor = 0
    for k in range(len(segs)):
        eops[k] = max(eops[k], cursor)
        cursor = eops[k] + 1
        for j in range(len(segs[k])):
            frames[k][j] = max(frames[k][j], cursor)
            cursor = frames[k][j] + 1

    flat = [(f, wi) for k in range(len(segs)) for f, (wi, _) in zip(frames[k], segs[k]) if f < n_frames]
    f = np.array([x for x, _ in flat], np.int64)
    wi = np.array([x for _, x in flat], np.int64)
    return f, wi, np.array([e for e in eops if e < n_frames], np.int64)


def ontime_grid(words, n_frames: int, lead: int, pad_id: int, eop_id: int, pause_min: float = 0.4):
    """Token id and kind (PAD/EOP/WORD) per frame, like ``haruseq.grid.text_grid``."""
    tok = np.full(n_frames, pad_id, np.int64)
    kind = np.full(n_frames, PAD_KIND, np.int8)
    frames, word_idx, eops = ontime_frames(words, n_frames, lead, pause_min)
    tok[eops], kind[eops] = eop_id, EOP_KIND
    nth = {}
    for f, wi in zip(frames.tolist(), word_idx.tolist()):
        j = nth.get(wi, 0)
        nth[wi] = j + 1
        tok[f], kind[f] = words[wi].ids[j], WORD_KIND
    return tok, kind


def _keyed(frames, word_idx) -> dict:
    out, nth = {}, {}
    for f, wi in zip(np.asarray(frames).tolist(), np.asarray(word_idx).tolist()):
        j = nth.get(wi, 0)
        nth[wi] = j + 1
        out[(wi, j)] = f
    return out


def shift_stats(words, n_frames: int, lead: int, stretch, pause_min: float = 0.4) -> dict:
    """How many frames variant A moved each token earlier than D9, for the tokens
    placed inside ``stretch`` in both layouts (numbers only)."""
    a, b = stretch
    d9 = _keyed(*token_frames(words, n_frames, lead, "before", pause_min))
    af, awi, _ = ontime_frames(words, n_frames, lead, pause_min)
    va = _keyed(af, awi)
    d = np.array([d9[k] - f for k, f in va.items() if k in d9 and a <= f < b and a <= d9[k] < b], np.int64)
    n = len(d)
    return {"tokens": n, "moved": int((d > 0).sum()), "moved_share": float((d > 0).mean()) if n else None,
            "later": int((d < 0).sum()), "mean_shift": float(d.mean()) if n else None,
            "max_shift": int(d.max()) if n else None,
            "hist": {"0": int((d == 0).sum()), "1": int((d == 1).sum()), "2": int((d == 2).sum()),
                     "3-5": int(((d >= 3) & (d <= 5)).sum()), "6+": int((d >= 6).sum())}}
