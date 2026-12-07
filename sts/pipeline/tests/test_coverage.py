"""C4: share of a speaker's speech time covered by timestamped words."""
import pytest

from haruseq.coverage import coverage


def test_full_coverage():
    assert coverage([(0.0, 1.0), (1.0, 2.0)], [(0.0, 2.0)]) == pytest.approx(1.0)


def test_partial_coverage_ignores_words_outside_speech():
    words = [(0.0, 0.5), (5.0, 6.0)]
    assert coverage(words, [(0.0, 1.0), (2.0, 3.0)]) == pytest.approx(0.25)


def test_short_gaps_between_words_count_as_covered():
    words = [(0.0, 0.9), (1.0, 2.0)]
    assert coverage(words, [(0.0, 2.0)], join_gap=0.2) == pytest.approx(1.0)
    assert coverage(words, [(0.0, 2.0)], join_gap=0.0) == pytest.approx(0.95)


def test_no_speech_is_nan():
    assert coverage([(0, 1)], []) != coverage([(0, 1)], [])  # nan
