"""S4c C1, the chunk layout, on synthetic dialogues (no call data).

Per speech segment: EOP on the frame before the first text token, then all the
segment's tokens back to back, one per frame, starting ``lead`` frames before
the segment's audio onset, then PAD. No token comes after its word's audio end:
where a segment's tokens would, the whole chunk starts earlier. Chunks never
overlap: an earlier chunk moves earlier to make room (never later), and nothing
goes before frame 0.
"""
import numpy as np
import pytest

from harutrain.chunk import chunk_frames, chunk_grid, late_stats
from harutrain.diag_tests import lateness
from haruseq.grid import EOP_KIND, FRAME_S, PAD_KIND, WORD_KIND, Word, segments

from test_s4b_layout import fast_speaker

PAD, EOP = 0, 1
f = FRAME_S


@pytest.mark.parametrize("lead", [1, 2])
def test_a_segment_is_one_chunk_starting_lead_frames_before_its_onset(lead):
    # one segment: word 0 at frame 10 (1 token), word 1 at frame 13 (2 tokens), gap < 0.4 s
    words = [Word(10 * f, 12 * f, [10]), Word(13 * f, 16 * f, [11, 12])]
    tok, kind = chunk_grid(words, 30, lead, PAD, EOP)
    s = 10 - lead
    assert kind[s - 1] == EOP_KIND and tok[s - 1] == EOP
    assert tok[s:s + 3].tolist() == [10, 11, 12] and (kind[s:s + 3] == WORD_KIND).all()
    assert (kind[:s - 1] == PAD_KIND).all() and (kind[s + 3:] == PAD_KIND).all()
    assert (tok[kind == PAD_KIND] == PAD).all()


def test_two_segments_two_chunks():
    words = [Word(10 * f, 11 * f, [10, 11]), Word(30 * f, 31 * f, [12])]  # 19 frames apart: two segments
    fr, wi, eops = chunk_frames(words, 40, lead=1)
    assert fr.tolist() == [9, 10, 29] and wi.tolist() == [0, 0, 1] and eops.tolist() == [8, 28]


def test_a_chunk_starts_earlier_when_a_token_would_come_after_its_words_end():
    # 5 tokens for a word of one frame of audio (onset frame 10, end frame 11)
    words = [Word(10 * f, 11 * f, [10, 11, 12, 13, 14])]
    fr, _, eops = chunk_frames(words, 30, lead=1)
    assert fr.tolist() == [7, 8, 9, 10, 11] and eops.tolist() == [6]
    s = lateness(words, fr, np.zeros(5, np.int64), (0, 30))
    assert s["after_end"] == 0


def test_a_chunk_never_runs_past_its_last_words_end():
    # the word end bound holds for every word of the segment, not only the first
    words = [Word(10 * f, 11 * f + 0.1, [10]), Word(11 * f + 0.2, 12 * f, [11, 12, 13, 14])]  # one segment
    fr, _, eops = chunk_frames(words, 30, lead=1)
    assert fr.tolist() == [8, 9, 10, 11, 12] and eops.tolist() == [7]  # last token on frame 12 = end of word 1


def test_backward_pass_moves_the_previous_chunk_earlier_when_chunks_would_collide():
    # segment 0: 5 tokens, onset 10, end 13 -> alone 9..13
    # segment 1 (gap >= 0.4 s): 5 tokens, onset 16, end 17 -> 13..17, EOP 12
    # so segment 0 must end by 11 -> 7..11, EOP 6
    w0 = Word(10 * f, 13 * f, [10, 11, 12, 13, 14])
    w1 = Word(13 * f + 0.45, 14 * f + 0.45, [20, 21, 22, 23, 24])
    assert len(segments([w0, w1])) == 2
    alone, _, _ = chunk_frames([w0], 30, lead=1)
    assert alone.tolist() == [9, 10, 11, 12, 13]
    fr, _, eops = chunk_frames([w0, w1], 30, lead=1)
    assert fr.tolist() == [7, 8, 9, 10, 11, 13, 14, 15, 16, 17] and eops.tolist() == [6, 12]


def test_nothing_before_frame_0():
    words = [Word(0.0, 1 * f, [10, 11, 12, 13, 14])]
    fr, _, eops = chunk_frames(words, 20, lead=1)
    assert eops.tolist() == [0] and fr.tolist() == [1, 2, 3, 4, 5]  # late here; reported, not hidden


def test_tokens_and_words_past_the_end_are_dropped():
    words = [Word(5 * f, 6 * f, [10]), Word(50 * f, 51 * f, [11])]
    tok, kind = chunk_grid(words, 20, 1, PAD, EOP)
    assert (kind == WORD_KIND).sum() == 1 and (kind == EOP_KIND).sum() == 1
    words = [Word(17 * f, 25 * f, [10, 11, 12, 13, 14])]  # starts at 16, runs past frame 20
    fr, _, _ = chunk_frames(words, 20, lead=1)
    assert fr.tolist() == [16, 17, 18, 19]


@pytest.mark.parametrize("lead", [1, 2])
@pytest.mark.parametrize("seed", range(5))
def test_fast_speaker_order_one_per_frame_eop_rule_none_after_end(lead, seed):
    words, n = fast_speaker(seed)
    tok, kind = chunk_grid(words, n, lead, PAD, EOP)
    order = [t for w in sorted(words, key=lambda w: w.start) for t in w.ids]
    assert tok[kind == WORD_KIND].tolist() == order
    fr, wi, eops = chunk_frames(words, n, lead)
    assert len(fr) == len(order) and np.all(np.diff(fr) > 0)
    segs = segments(words)
    assert len(eops) == len(segs)
    # per segment: EOP directly before its first token, its tokens back to back
    k = 0
    for seg, e in zip(segs, eops):
        m = sum(len(w.ids) for w in seg)
        assert fr[k] == e + 1
        assert fr[k:k + m].tolist() == list(range(e + 1, e + 1 + m))
        k += m
    s = lateness(words, fr, wi, (0, n))
    assert s["after_end"] == 0
    assert set(np.unique(kind)) <= {PAD_KIND, EOP_KIND, WORD_KIND}


def test_late_stats_reports_d9_and_chunk_shares():
    words, n = fast_speaker(0)
    s = late_stats(words, n, (0, n))
    assert set(s) == {"d9", "chunk1", "chunk2"}
    assert s["chunk1"]["after_end"] == 0 and s["chunk2"]["after_end"] == 0
    assert s["d9"]["after_end"] > 0
    assert 0.0 <= s["chunk1"]["after_onset_share"] <= 1.0
