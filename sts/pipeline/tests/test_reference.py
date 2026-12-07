"""pick_reference: ~10 s of the model speaker with no speech of the other speaker."""
import pytest

from haruseq.grid import FRAME_S
from haruseq.reference import pick_reference


def test_picks_the_window_with_most_own_speech_and_no_other_speech():
    own = [(0.0, 4.0), (20.0, 29.0), (40.0, 52.0)]
    other = [(4.5, 19.0), (45.0, 46.0)]
    a, b = pick_reference(own, other, duration=60.0, length=10.0)
    assert b - a == pytest.approx(round(10.0 / FRAME_S) * FRAME_S)
    assert a == pytest.approx(round(a / FRAME_S) * FRAME_S)  # starts on a frame
    assert a >= 19.0 and b <= 40.0 + 1e-9  # 20-29 s stretch; 40-52 is broken by other speech


def test_no_window_raises():
    with pytest.raises(ValueError):
        pick_reference([(0.0, 5.0)], [(5.0, 10.0)], duration=10.0, length=10.0)
