"""S4 run-2 diagnosis: turn-taking and bleed metrics on synthetic frames (founder 2026-12-02)."""
import numpy as np
import pytest

from harutrain import diag
from haruseq.grid import FRAME_S, FRAME_SAMPLES


def test_frame_db_measures_rms_per_frame_and_has_a_floor():
    x = np.concatenate([np.full(FRAME_SAMPLES, 0.1, np.float32), np.zeros(FRAME_SAMPLES, np.float32)])
    db = diag.frame_db(x)
    assert db.shape == (2,)
    assert db[0] == pytest.approx(-20.0, abs=1e-3)
    assert db[1] == diag.DB_FLOOR


def test_active_frames_uses_the_frame_centre():
    on = diag.active_frames([(1.0 * FRAME_S, 2.6 * FRAME_S)], start_s=0.0, n=4)
    assert on.tolist() == [False, True, True, False]
    shifted = diag.active_frames([(10.0, 10.0 + FRAME_S)], start_s=10.0, n=2)
    assert shifted.tolist() == [True, False]


def test_overlap_share_is_model_speech_during_user_speech():
    user = np.array([1, 1, 1, 1, 0, 0], bool)
    model = np.array([1, 0, 0, 1, 1, 1], bool)
    assert diag.overlap_share(model, user) == pytest.approx(0.5)
    assert diag.overlap_share(model, np.zeros(6, bool)) is None


def test_stop_times_count_from_user_onset_to_two_quiet_model_frames():
    #            0  1  2  3  4  5  6  7  8  9
    user = np.array([0, 0, 1, 1, 1, 1, 0, 0, 1, 1], bool)
    model = np.array([1, 1, 1, 1, 0, 0, 1, 1, 0, 1], bool)
    # onset at 2: model speaks, quiet from 4 for 2 frames -> 2 frames
    # onset at 8: model quiet at the onset -> not an interruption
    t = diag.stop_times(model, user)
    assert t == [pytest.approx(2 * FRAME_S)]


def test_stop_times_never_stopping_is_none():
    user = np.array([0, 1, 1, 1], bool)
    model = np.array([1, 1, 1, 0], bool)
    assert diag.stop_times(model, user) == [None]


def test_summarize_stops():
    s = diag.summarize_stops([0.5, 2.0, None])
    assert s == {"interruptions": 3, "stopped": 2, "stopped_within_1s": 1, "median_stop_s": 1.25}
    assert diag.summarize_stops([])["median_stop_s"] is None


def test_bleed_reports_own_track_energy_while_only_the_other_speaks():
    loud, quiet = np.full(FRAME_SAMPLES, 0.1, np.float32), np.full(FRAME_SAMPLES, 0.001, np.float32)
    own = np.concatenate([loud, quiet, quiet, loud])
    own_on = np.array([1, 0, 0, 0], bool)
    other_on = np.array([0, 1, 1, 1], bool)
    b = diag.bleed(own, own_on, other_on)
    assert b["other_only_frames"] == 3
    assert b["own_db_other_only"] == pytest.approx(np.mean([-60.0, -60.0, -20.0]), abs=1e-3)
    assert b["share_active_other_only"] == pytest.approx(1 / 3)
    assert b["own_db_own_speech"] == pytest.approx(-20.0, abs=1e-3)


def test_turn_metrics_combine_energy_and_text_channels():
    loud, silent = np.full(FRAME_SAMPLES, 0.1, np.float32), np.zeros(FRAME_SAMPLES, np.float32)
    audio = np.concatenate([loud, loud, silent, silent])
    user_on = np.array([0, 1, 1, 0], bool)
    tokens = [5, 0, 0, 0]
    m = diag.turn_metrics(audio, tokens, user_on, silent_ids={0})
    assert m["model_active_share"] == pytest.approx(0.5)
    assert m["text_active_share"] == pytest.approx(0.25)
    assert m["overlap_share"] == pytest.approx(0.5)
    assert m["interruptions"] == 1 and m["stopped_within_1s"] == 1


def test_asr_text_numbers_without_keeping_text():
    from harutrain import diag_asr

    assert diag_asr.compression_ratio("") is None
    rep = diag_asr.compression_ratio("ja " * 200)
    assert rep > 10  # repetitive text compresses well, as in Whisper's own check
    assert diag_asr.compression_ratio("Das ist ein ganz normaler Satz.") < 2.0
    assert diag_asr.words_per_minute("eins zwei drei", 30.0) == pytest.approx(6.0)


def test_asr_aggregate_weights_logprob_by_tokens():
    from harutrain import diag_asr

    w = [{"p_de": 0.9, "no_speech": 0.1, "logprob_sum": -10.0, "tokens": 10, "text": "a b"},
         {"p_de": 0.5, "no_speech": 0.3, "logprob_sum": -2.0, "tokens": 2, "text": "c"}]
    a = diag_asr.aggregate(w, seconds=60.0)
    assert a["p_de"] == pytest.approx(0.7)
    assert a["no_speech"] == pytest.approx(0.2)
    assert a["avg_logprob"] == pytest.approx(-1.0)
    assert a["words_per_min"] == pytest.approx(3.0)
    assert "text" not in a
