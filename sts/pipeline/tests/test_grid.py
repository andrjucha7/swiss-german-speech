"""C3: words, PAD and EOP land on the expected frames for each layout variant.

Synthetic dialogue with known word times; token ids are made up (no tokenizer).
"""
import numpy as np
import pytest

from haruseq.grid import CONTROLS, FALLBACK, VARIANTS, EOP_KIND, FRAME_S, PAD_KIND, WORD_KIND, Word, segments, text_grid

PAD, EOP = 248076, 248071


def f(frame, offset=0.02):
    """A time inside the given frame."""
    return frame * FRAME_S + offset


# Two segments: "a b" from frame 10, then a 2 s pause, then "c" from frame 30.
WORDS = [
    Word(f(10), f(12), [1, 2]),   # two tokens
    Word(f(12), f(13), [3]),
    Word(f(30), f(31), [4]),
]


def test_frame_is_3200_samples_at_24k():
    assert FRAME_S == pytest.approx(3200 / 24000)


def test_segments_split_on_pauses():
    assert [len(s) for s in segments(WORDS, pause_min=0.4)] == [2, 1]
    assert [len(s) for s in segments(WORDS, pause_min=5.0)] == [3]


@pytest.mark.parametrize("lead", [-1, 0, 1, 2])
def test_eop_before_text(lead):
    tok, kind = text_grid(WORDS, 40, lead=lead, eop="before", pad_id=PAD, eop_id=EOP)
    a = 10 - lead
    assert tok[a - 1] == EOP and tok[a:a + 3].tolist() == [1, 2, 3]
    b = 30 - lead
    assert tok[b - 1] == EOP and tok[b] == 4
    assert set(np.flatnonzero(kind == EOP_KIND)) == {a - 1, b - 1}
    assert set(np.flatnonzero(kind == WORD_KIND)) == {a, a + 1, a + 2, b}
    assert (tok[kind == PAD_KIND] == PAD).all() and (kind == PAD_KIND).sum() == 40 - 6


@pytest.mark.parametrize("lead", [0, 1, 2])
def test_eop_on_first_text_frame_pushes_text(lead):
    tok, kind = text_grid(WORDS, 40, lead=lead, eop="on", pad_id=PAD, eop_id=EOP)
    a = 10 - lead
    assert tok[a] == EOP and tok[a + 1:a + 4].tolist() == [1, 2, 3]
    assert tok[30 - lead] == EOP and tok[31 - lead] == 4


def test_late_control_is_20_frames_late():
    tok, _ = text_grid(WORDS, 60, lead=-20, eop="before", pad_id=PAD, eop_id=EOP)
    assert tok[29] == EOP and tok[30:33].tolist() == [1, 2, 3]
    assert tok[49] == EOP and tok[50] == 4


def test_early_control_is_20_frames_early():
    tok, _ = text_grid(WORDS, 60, lead=20, eop="before", pad_id=PAD, eop_id=EOP)
    assert tok[0] == EOP and tok[1:4].tolist() == [1, 2, 3]  # 10 - 20 clamps to the start
    assert tok[9] == EOP and tok[10] == 4


def test_word_waits_for_its_onset_when_frames_are_free():
    words = [Word(f(5), f(6), [1]), Word(f(8), f(9), [2])]  # 0.27 s gap: same segment
    tok, kind = text_grid(words, 12, lead=0, eop="before", pad_id=PAD, eop_id=EOP, pause_min=0.4)
    assert tok[4] == EOP and tok[5] == 1 and tok[8] == 2
    assert tok[6] == PAD and tok[7] == PAD and kind[7] == PAD_KIND


def test_tokens_that_collide_are_pushed_later_one_per_frame():
    words = [Word(f(5), f(6), [1, 2, 3]), Word(f(6), f(7), [4])]
    tok, _ = text_grid(words, 12, lead=0, eop="before", pad_id=PAD, eop_id=EOP)
    assert tok[4:9].tolist() == [EOP, 1, 2, 3, 4]


def test_onset_at_call_start_clamps_eop_to_frame_0():
    tok, _ = text_grid([Word(f(0), f(1), [7])], 4, lead=1, eop="before", pad_id=PAD, eop_id=EOP)
    assert tok[:3].tolist() == [EOP, 7, PAD]


def test_tokens_past_the_end_are_dropped():
    tok, kind = text_grid([Word(f(9), f(10), [1, 2, 3])], 11, lead=0, eop="before", pad_id=PAD, eop_id=EOP)
    assert tok[8:].tolist() == [EOP, 1, 2] and len(tok) == 11


def test_variants_are_four_leads_plus_late_and_early_controls():
    """Founder 2026-11-30: option A leads -1..2; option D adds the 20-early control."""
    assert {name: v["lead"] for name, v in VARIANTS.items()} == {
        "lead-1": -1, "lead0": 0, "lead1": 1, "lead2": 2, "late20": -20, "early20": 20}
    assert all(v["eop"] == "before" for v in VARIANTS.values())
    assert CONTROLS == ("late20", "early20")
    assert FALLBACK == "lead1"  # Haru convention when the audio loss cannot tell
