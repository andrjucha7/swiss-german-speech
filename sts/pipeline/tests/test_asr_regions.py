"""ASR runs only on a speaker's speech regions (no Whisper on silence)."""
import pytest

from haruseq.asr import regions


def test_close_turns_join_and_far_turns_split():
    r = regions([(1.0, 3.0), (3.5, 5.0), (10.0, 12.0)], duration=20.0, gap=1.0, pad=0.2)
    assert len(r) == 2
    assert [x for ab in r for x in ab] == pytest.approx([0.8, 5.2, 9.8, 12.2])


def test_regions_stay_short_and_inside_the_call():
    r = regions([(0.1, 70.0)], duration=70.0, gap=1.0, pad=0.2, max_len=30.0)
    assert r[0][0] == 0.0 and r[-1][1] == 70.0
    assert all(b - a <= 30.0 + 0.4 + 1e-9 for a, b in r)
    assert all(r[i][1] <= r[i + 1][0] for i in range(len(r) - 1))


def test_pad_never_overlaps_the_next_region():
    r = regions([(1.0, 2.0), (2.1 + 1.0, 4.0)], duration=10.0, gap=1.0, pad=0.8)
    assert r[0][1] <= r[1][0]
