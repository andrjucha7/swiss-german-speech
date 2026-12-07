"""Word timing by CTC forced alignment (the WhisperX idea, in numpy).

Whisper gives the words; a German wav2vec2 CTC model gives per-frame
log-probabilities over characters. ``ctc_align`` finds the best monotonic path
(Viterbi) through the known character sequence, so each word gets the frames its
characters occupy. Words with no alignable characters (digits, symbols) get
``None`` and keep the ASR's own times.
"""
from __future__ import annotations

import numpy as np


def normalize_word(word: str, vocab: dict[str, int]) -> str:
    """Lowercase and keep only characters the CTC vocabulary has."""
    return "".join(c for c in word.lower() if c in vocab and len(c) == 1 and c != "|")


def ctc_align(logprobs: np.ndarray, targets: list[int], blank: int):
    """Viterbi CTC alignment. Returns one (start, end) frame span per target, or None."""
    T, n = logprobs.shape[0], len(targets)
    if n == 0:
        return []
    repeats = sum(targets[i] == targets[i - 1] for i in range(1, n))
    if T < n + repeats:
        return None
    ext = np.full(2 * n + 1, blank, np.int64)
    ext[1::2] = targets
    L = len(ext)
    can_skip = np.zeros(L, bool)
    can_skip[2:] = (ext[2:] != blank) & (ext[2:] != ext[:-2])

    neg = -np.inf
    score = np.full(L, neg)
    score[0] = logprobs[0, ext[0]]
    score[1] = logprobs[0, ext[1]]
    back = np.zeros((T, L), np.int8)
    for t in range(1, T):
        stay = score
        step = np.concatenate(([neg], score[:-1]))
        skip = np.where(can_skip, np.concatenate(([neg, neg], score[:-2])), neg)
        cand = np.stack([stay, step, skip])
        best = np.argmax(cand, axis=0)
        back[t] = best
        score = cand[best, np.arange(L)] + logprobs[t, ext]

    s = L - 1 if score[L - 1] >= score[L - 2] else L - 2
    if not np.isfinite(score[s]):
        return None
    states = np.empty(T, np.int64)
    for t in range(T - 1, -1, -1):
        states[t] = s
        s -= back[t, s]
    spans = []
    for k in range(n):
        frames = np.flatnonzero(states == 2 * k + 1)
        spans.append((int(frames[0]), int(frames[-1]) + 1))
    return spans


def word_spans(words: list[str], logprobs: np.ndarray, vocab: dict[str, int], blank: int,
               frame_s: float, offset: float = 0.0):
    """(start_s, end_s) per word from one CTC alignment of all its characters, or None."""
    norm = [normalize_word(w, vocab) for w in words]
    targets, owner = [], []
    for i, w in enumerate(norm):
        for c in w:
            targets.append(vocab[c])
            owner.append(i)
    spans = ctc_align(logprobs, targets, blank)
    out: list = [None] * len(words)
    if spans is None:
        return out
    for (a, b), i in zip(spans, owner):
        cur = out[i]
        out[i] = (a, b) if cur is None else (cur[0], b)
    return [None if s is None else (offset + s[0] * frame_s, offset + s[1] * frame_s) for s in out]
