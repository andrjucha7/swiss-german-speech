"""CTC forced alignment and word normalization (synthetic log-probs, no model)."""
import numpy as np
import pytest

from haruseq.align import ctc_align, normalize_word, word_spans

VOCAB = {"<pad>": 0, "|": 1, "a": 2, "b": 3, "c": 4, "ä": 5, "ß": 6, "'": 7}
BLANK = 0


def logprobs_for(path, n_vocab=len(VOCAB), hi=0.0, lo=-8.0):
    """Log-probs where frame t strongly prefers path[t]."""
    lp = np.full((len(path), n_vocab), lo, np.float32)
    lp[np.arange(len(path)), path] = hi
    return lp


def test_normalize_keeps_vocab_letters_lowercased():
    assert normalize_word("Äbc,", VOCAB) == "äbc"
    assert normalize_word("„Ab“!", VOCAB) == "ab"
    assert normalize_word("2026", VOCAB) == ""


def test_ctc_align_finds_each_label_span():
    # frames: blank a a blank b blank blank c c c
    path = [0, 2, 2, 0, 3, 0, 0, 4, 4, 4]
    spans = ctc_align(logprobs_for(path), [2, 3, 4], BLANK)
    assert spans == [(1, 3), (4, 5), (7, 10)]


def test_ctc_align_repeated_label_needs_a_blank_between():
    path = [2, 2, 0, 2, 3]
    spans = ctc_align(logprobs_for(path), [2, 2, 3], BLANK)
    assert spans == [(0, 2), (3, 4), (4, 5)]


def test_ctc_align_returns_none_when_too_short():
    assert ctc_align(logprobs_for([2, 2]), [2, 2, 3], BLANK) is None


def test_word_spans_maps_frames_to_seconds_and_skips_unalignable_words():
    # words: "ab", "2026" (no letters), "c"; 20 ms frames from offset 1.0 s
    path = [0, 2, 3, 0, 0, 4, 4, 0]
    spans = word_spans(["ab", "2026", "c"], logprobs_for(path), VOCAB, BLANK,
                       frame_s=0.02, offset=1.0)
    assert spans[0] == pytest.approx((1.02, 1.06))
    assert spans[1] is None
    assert spans[2] == pytest.approx((1.10, 1.14))
