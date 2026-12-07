"""S4b C1, variant A "words on time", on a synthetic fast speaker (no call data).

The variant-A grid moves word tokens earlier where speech is too fast for one
token per frame: no token after its word's audio end, at most 5 % after its
onset, token order and one token per frame kept, EOP on the frame directly
before each segment's first token. Where the D9 grid is already on time it
stays as it is.
"""
import numpy as np

from harutrain.diag_tests import lateness, token_frames
from harutrain.layout import ontime_frames, ontime_grid, shift_stats
from haruseq.grid import EOP_KIND, FRAME_S, PAD_KIND, WORD_KIND, Word, frame_of, segments, text_grid

PAD, EOP = 0, 1


def fast_speaker(seed=0, n_segments=12):
    """Bursts of short words (1-3 tokens, 1-2 frames of audio each) between pauses,
    starting at 5 s: too fast for D9, but with enough frames in the pauses."""
    rng = np.random.default_rng(seed)
    words, t, tok = [], 5.0, 10
    for _ in range(n_segments):
        for _ in range(int(rng.integers(4, 12))):
            d = float(rng.uniform(0.12, 0.25))
            k = int(rng.integers(1, 4))
            words.append(Word(t, t + d, list(range(tok, tok + k))))
            tok += k
            t += d + float(rng.uniform(0.0, 0.05))
        t += float(rng.uniform(0.6, 2.0))
    return words, frame_of(t) + 5


def test_fast_speaker_is_late_in_d9():
    words, n = fast_speaker()
    f, wi = token_frames(words, n, 1, "before")
    s = lateness(words, f, wi, (0, n))
    assert s["after_end_share"] > 0.2 and s["after_onset_share"] > 0.3  # the S4 problem, made worse


def test_no_token_after_its_word_end_and_at_most_5_percent_after_onset():
    for seed in range(5):
        words, n = fast_speaker(seed)
        f, wi, _ = ontime_frames(words, n, lead=1)
        s = lateness(words, f, wi, (0, n))
        assert s["tokens"] == sum(len(w.ids) for w in words)
        assert s["after_end"] == 0
        assert s["after_onset_share"] <= 0.05


def test_order_one_token_per_frame_and_eop_directly_before_each_segment():
    words, n = fast_speaker(1)
    tok, kind = ontime_grid(words, n, 1, PAD, EOP)
    assert tok[kind == WORD_KIND].tolist() == [t for w in sorted(words, key=lambda w: w.start) for t in w.ids]
    assert set(np.unique(kind)) <= {PAD_KIND, EOP_KIND, WORD_KIND}
    assert (tok[kind == PAD_KIND] == PAD).all() and (tok[kind == EOP_KIND] == EOP).all()
    eops = np.flatnonzero(kind == EOP_KIND)
    segs = segments(words)
    assert len(eops) == len(segs)
    for e in eops:
        assert kind[e + 1] == WORD_KIND
    # every segment's first token sits right after an EOP
    f, wi, eop_frames = ontime_frames(words, n, lead=1)
    firsts = [int(f[np.flatnonzero(wi == words.index(seg[0]))[0]]) for seg in segs]
    assert eop_frames.tolist() == [x - 1 for x in firsts]


def test_on_time_speech_keeps_the_d9_grid():
    f = FRAME_S
    words = [Word(5 * f, 7 * f, [10]), Word(8 * f, 10 * f, [11, 12]), Word(30 * f, 33 * f, [13])]
    d9, d9_kind = text_grid(words, 40, 1, "before", PAD, EOP)
    a, a_kind = ontime_grid(words, 40, 1, PAD, EOP)
    assert (a == d9).all() and (a_kind == d9_kind).all()


def test_only_late_tokens_and_the_ones_before_them_move_earlier():
    f = FRAME_S
    # word 0 has 4 tokens but 1 frame of audio: D9 puts tokens 2 and 3 after the onset
    words = [Word(10 * f, 11 * f, [10, 11, 12, 13]), Word(11.2 * f, 12 * f, [14])]
    d9f, _ = token_frames(words, 30, 1, "before")
    af, wi, eop = ontime_frames(words, 30, lead=1)
    assert d9f.tolist() == [9, 10, 11, 12, 13]
    assert af.tolist() == [7, 8, 9, 10, 11]       # last token on the onset of its word, the rest packed before
    assert eop.tolist() == [6]
    assert (af <= d9f).all()                      # never later than D9


def test_tokens_past_the_end_are_dropped_like_d9():
    f = FRAME_S
    words = [Word(5 * f, 6 * f, [10]), Word(50 * f, 51 * f, [11])]
    a, kind = ontime_grid(words, 20, 1, PAD, EOP)
    d9, _ = text_grid(words, 20, 1, "before", PAD, EOP)
    assert (a == d9).all() and (kind == WORD_KIND).sum() == 1


def test_a_burst_at_the_call_start_cannot_go_before_frame_0():
    f = FRAME_S
    words = [Word(0.0, 1 * f, [10, 11, 12, 13, 14])]
    af, _, eop = ontime_frames(words, 20, lead=1)
    assert eop.tolist() == [0] and af.tolist() == [1, 2, 3, 4, 5]  # late here; counted in the 5 %


def test_shift_stats_count_frames_moved_earlier_never_later():
    f = FRAME_S
    words = [Word(10 * f, 11 * f, [10, 11, 12, 13]), Word(11.2 * f, 12 * f, [14])]
    s = shift_stats(words, 30, 1, (0, 30))
    # D9 [9..13] -> A [7..11]: every token 2 frames earlier
    assert s["tokens"] == 5 and s["moved"] == 5 and s["later"] == 0
    assert s["max_shift"] == 2 and s["hist"]["2"] == 5
    words, n = fast_speaker(2)
    s = shift_stats(words, n, 1, (0, n))
    assert s["later"] == 0 and s["moved"] > 0
