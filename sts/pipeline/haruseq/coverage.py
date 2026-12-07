"""C4: how much of a speaker's speech time the ASR words cover."""
from __future__ import annotations

from audio_common.intervals import intersect, merge, total


def coverage(word_spans, speech, join_gap: float = 0.0) -> float:
    """Share of ``speech`` time inside word spans (gaps < join_gap are joined)."""
    sp = total(speech)
    if sp <= 0:
        return float("nan")
    return total(intersect(merge(word_spans, gap=join_gap), merge(speech))) / sp
