"""S4d pure parts: the held-out boundary cut (C2), the evaluation with the iMF term
(C3), the M1/M2 configs, saves, the screen pick and the pass bar."""
import numpy as np
import pytest

from haruseq.grid import FRAME_S, Word
from harutrain import s4d
from harutrain.chunk import chunk_frames, chunk_grid

PAD, EOP = 60, 61


def _w(start, end, n_tok=2, base=0):
    return Word(start, end, list(range(base, base + n_tok)))


def _words():
    """Fast speech right at the held-out start (frame 40): the chunk of the segment that
    begins there starts frames earlier, inside the training range before it."""
    ws, t = [], 2.0
    for i in range(6):  # a segment of training words, ends well before the held-out start
        ws.append(_w(t, t + 0.25, 2, 10 + i))
        t += 0.3
    t = 40 * FRAME_S + 0.01
    for i in range(5):  # one segment that starts in the held-out stretch, 3 tokens per word, fast
        ws.append(_w(t, t + 0.12, 3, 20 + i))
        t += 0.13
    return ws


HELD = (40, 52)
N = 80


def test_cut_words_drops_every_word_touching_the_held_out_stretch():
    ws = _words()
    cut = s4d.cut_words(ws, HELD)
    assert len(cut) == 6 and all(w in ws[:6] for w in cut)
    edge = Word(39 * FRAME_S, 40 * FRAME_S + 0.05, [1])  # starts before, ends inside
    assert s4d.cut_words([edge], HELD) == []
    after = Word(52 * FRAME_S + 0.01, 53 * FRAME_S, [1])
    assert s4d.cut_words([after], HELD) == [after]


def test_uncut_chunks_leak_held_out_tokens_into_training_frames():
    """The S4c V3 case the review found: red without the cut."""
    ws = _words()
    train_wins = [(0, 40), (52, 80)]
    assert s4d.leaked_tokens(ws, ws, N, 1, HELD, train_wins) > 0
    assert s4d.leaked_tokens(ws, s4d.cut_words(ws, HELD), N, 1, HELD, train_wins) == 0


def test_cut_grid_keeps_training_chunks_and_drops_held_out_ones():
    ws = _words()
    full, kind = chunk_grid(ws, N, 1, PAD, EOP)
    cut, cut_kind = s4d.train_grid("chunk1", ws, N, PAD, EOP, HELD)
    # held-out words' tokens (ids 20..24) appear nowhere in the training grid
    assert not np.isin(cut, np.arange(20, 25)).any()
    assert np.isin(full[:40], np.arange(20, 25)).any()
    # the training segment's chunk is the same as without the cut
    f_full, _, _ = chunk_frames(ws, N, 1)
    first = f_full[:12]
    assert (cut[first] == full[first]).all()


def test_m_configs_are_v2_v3_plus_imf():
    m1, m2 = s4d.variant_config("M1"), s4d.variant_config("M2")
    assert (m1["lr"], m1["data"], m2["lr"], m2["data"]) == (1e-5, "stretch", 5e-5, "call")
    for c in (m1, m2):
        assert c["layout"] == "chunk1" and c["cut_held"] and c["loss_kw"] == {"audio_loss": "imf"}
        assert c["max_steps"] == 300 and c["saves"] == [100, 200, 300] and c["eval_every"] == 50
        assert c["eval_imf"] and (c["r"], c["alpha"], c["dropout"], c["seed"]) == (16, 32, 0.0, 0)
        assert c["window"] == 2250 and c["min_call_window"] == 75
    assert s4d.S4C_DIRS == {"V2": ("V2", 600), "V3": ("V3", 300)}


def test_pick_and_bar():
    table = {"M1@100": {"p_de": 0.5}, "M1@200": {"p_de": 0.6}, "M1@300": {"p_de": 0.6},
             "M2@100": {"p_de": 0.2}, "M2@200": {"p_de": 0.1}, "M2@300": {"p_de": 0.1}}
    assert s4d.pick_saves(table) == {"M1": 200, "M2": 100}
    full = {"untrained": {"p_de": 0.8, "text_active_share": 0.24},
            "s4_run2_best": {"p_de": 0.35, "text_active_share": 0.09},
            "M1": {"p_de": 0.75, "text_active_share": 0.25}, "M2": {"p_de": 0.73, "text_active_share": 0.3}}
    bar = s4d.full_bar(full)
    assert bar["passes"] == {"s4_run2_best": False, "M1": True, "M2": True} and bar["winner"] == "M1"
    full["s4_run2_best"]["p_de"] = 0.8
    full["s4_run2_best"]["text_active_share"] = 0.3
    assert s4d.full_bar(full)["ask_founder"] == "s4 adapter passes"


def test_speech_windows_bridge_short_gaps_drop_short_runs_split_long_ones():
    db = np.full(100, -90.0)
    db[5:9] = -20          # 4 frames: too short
    db[20:30] = -20        # 10 frames with a 2-frame gap inside -> one run
    db[24:26] = -60
    db[40:90] = -20        # 50 frames -> split into pieces of at most 22
    wins = s4d.speech_windows(db)
    assert wins[0] == (20, 30)
    rest = wins[1:]
    assert rest[0][0] == 40 and rest[-1][1] == 90 and all(b - a <= 22 for a, b in rest) and len(rest) == 3
    db[60:63] = -60        # a 3-frame gap splits the long run
    assert (40, 60) in s4d.speech_windows(db)


def test_voice_share_is_duration_weighted():
    rows = [{"seconds": 3.0, "cos_speaker_a": 0.6, "cos_speaker_b": 0.2},
            {"seconds": 1.0, "cos_speaker_a": 0.1, "cos_speaker_b": 0.5}]
    out = s4d.voice_share(rows)
    assert out["speaker_b_share"] == pytest.approx(0.25) and out["windows"] == 2 and out["seconds"] == 4.0
    assert s4d.voice_share([])["speaker_b_share"] is None


def test_cosine():
    assert s4d.cosine([1, 0], [1, 0]) == pytest.approx(1.0)
    assert s4d.cosine([1, 0], [0, 2]) == pytest.approx(0.0)


def test_merge_reused_keeps_own_rows_and_s4c_labels():
    own = {"M1": {"p_de": 0.6}, "M2": {"p_de": 0.5}}
    old = {"untrained": {"p_de": 0.8}, "s4_run2_best": {}, "V1": {}, "V2": {}, "V3": {}, "call_speaker_a": {}}
    t = s4d.merge_reused(own, old)
    assert set(t) == {"untrained", "s4_run2_best", "V2", "V3", "call_speaker_a", "M1", "M2"}


def test_pod_estimate():
    e = s4d.pod_estimate(6.0)
    assert e["train_min"] == pytest.approx(2 * (300 * 6 + 6 * 60) / 60)
    assert e["cost"] == pytest.approx(round(e["total_h"] * 0.57, 2), abs=0.01)
