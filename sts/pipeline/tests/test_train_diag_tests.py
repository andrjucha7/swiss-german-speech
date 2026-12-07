"""S4 run-2 diagnosis, founder tests (a)-(c): the pure parts, on synthetic words."""
import numpy as np
import pytest

from harutrain import diag_tests as dt
from haruseq.grid import FRAME_S, Word, text_grid

PAD, EOP = 0, 1


def _words():
    f = FRAME_S
    return [Word(2 * f, 3 * f, [10, 11, 12]),       # 3 tokens, 1 frame of audio
            Word(3.2 * f, 4 * f, [13]),             # pushed late by the word before
            Word(20 * f, 22 * f, [14, 15])]         # after a pause: own segment


def test_token_frames_reproduce_text_grid():
    for lead in (0, 1, 2):
        tok, _ = text_grid(_words(), 30, lead, "before", PAD, EOP)
        frames, word_idx = dt.token_frames(_words(), 30, lead, "before")
        rebuilt = np.full(30, PAD)
        for (fr, wi), t in zip(zip(frames, word_idx), [t for w in _words() for t in w.ids]):
            rebuilt[fr] = t
        assert (rebuilt[tok != EOP] == tok[tok != EOP]).all()
        assert len(frames) == 6


def test_lateness_counts_tokens_after_onset_and_after_end():
    frames, word_idx = dt.token_frames(_words(), 30, 1, "before")
    # word 0: onset 2, end 3, tokens at 1, 2, 3 -> lateness -1, 0, 1; after end: none
    # word 1: onset 3, end 4, token at 4 -> lateness 1; after end: no (end frame 4)
    # word 2: onset 20, end 22, tokens at 19, 20 -> lateness -1, 0
    s = dt.lateness(_words(), frames, word_idx, (0, 30))
    assert s["tokens"] == 6
    assert s["after_onset"] == 2 and s["after_onset_share"] == pytest.approx(2 / 6)
    assert s["after_end"] == 0
    assert s["hist"] == {"<=0": 4, "1": 2, "2": 0, "3-5": 0, "6+": 0}


def test_lateness_only_counts_tokens_inside_the_stretch():
    frames, word_idx = dt.token_frames(_words(), 30, 1, "before")
    assert dt.lateness(_words(), frames, word_idx, (10, 30))["tokens"] == 2


def test_divergence_reports_the_first_frame_beyond_the_threshold():
    rel = np.array([0.001, 0.002, 0.2, 0.001])
    assert dt.first_beyond(rel, 0.05) == 2
    assert dt.first_beyond(rel[:2], 0.05) is None
