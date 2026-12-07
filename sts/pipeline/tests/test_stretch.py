"""S4 stretch picker: ~10 min with the most speaker changes, away from the
voice reference clips, plus a disjoint ~5 min held-out stretch. Synthetic turns."""
import pytest

from haruseq.grid import FRAME_S
from harutrain.stretch import pick_stretches, speaker_changes


def turns(pattern, length=1.0):
    """'aablab' -> alternating 1 s turns; letters a/l are speakers, b is a gap."""
    out = {"speaker_a": [], "speaker_b": []}
    for i, c in enumerate(pattern):
        if c in "al":
            out["speaker_a" if c == "a" else "speaker_b"].append((i * length, (i + 1) * length))
    return out


def test_speaker_changes_counts_switches_not_turns():
    sp = turns("aabla" + "l")  # a a [gap] l a l -> changes at 3, 4, 5
    assert speaker_changes(sp).tolist() == [3.0, 4.0, 5.0]


def test_short_gaps_inside_one_speaker_are_not_changes():
    sp = {"speaker_a": [(0, 1), (1.2, 2)], "speaker_b": [(3, 4)]}
    assert speaker_changes(sp).tolist() == [3.0]


def test_train_stretch_has_most_changes():
    # 0-100 s: one long speaker_a turn; 100-200 s: 1 s alternation
    sp = {"speaker_a": [(0, 100)], "speaker_b": []}
    for i in range(100, 200):
        sp["speaker_a" if i % 2 else "speaker_b"].append((float(i), i + 1.0))
    n = round(300 / FRAME_S)
    train, held = pick_stretches(sp, n, avoid=[], train_frames=round(60 / FRAME_S),
                                 heldout_frames=round(30 / FRAME_S))
    a, b = train
    assert a * FRAME_S > 99 and b * FRAME_S < 201  # inside the alternation (ties take the first)
    assert b - a == round(60 / FRAME_S)


def test_stretches_avoid_references_and_each_other():
    sp = {"speaker_a": [], "speaker_b": []}
    for i in range(0, 300):
        sp["speaker_a" if i % 2 else "speaker_b"].append((float(i), i + 1.0))
    n = round(300 / FRAME_S)
    refs = [(round(10 / FRAME_S), round(20 / FRAME_S)), (round(150 / FRAME_S), round(160 / FRAME_S))]
    train, held = pick_stretches(sp, n, avoid=refs, train_frames=600, heldout_frames=300)
    spans = [train, held] + refs
    for i, (a, b) in enumerate(spans):
        assert 0 <= a < b <= n
        for c, d in spans[i + 1:]:
            assert b <= c or d <= a, (spans[i], (c, d))
    assert train[1] - train[0] == 600 and held[1] - held[0] == 300


def test_no_room_raises():
    sp = {"speaker_a": [(0, 10)], "speaker_b": [(10, 20)]}
    with pytest.raises(ValueError):
        pick_stretches(sp, 100, avoid=[(0, 100)], train_frames=50, heldout_frames=20)
