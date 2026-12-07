"""S4c, the pure parts (no model, no call data): layouts, variant configs, the
whole-call training windows for V3, the P2 winner rule, the save screen and the
pass bars."""
import numpy as np
import pytest

from harutrain import s4c
from harutrain import run
from haruseq.grid import FRAME_S, WORD_KIND, Word, text_grid

f = FRAME_S


def test_layouts_and_grids():
    assert s4c.LAYOUTS == ("d9", "ontime", "chunk1", "chunk2")
    words = [Word(10 * f, 13 * f, [3]), Word(13 * f + 0.1, 16 * f, [4, 5])]
    d9, _ = s4c.grid_for("d9", words, 30, 0, 1)
    assert (d9 == text_grid(words, 30, 1, "before", 0, 1)[0]).all()
    for lead in (1, 2):
        tok, kind = s4c.grid_for(f"chunk{lead}", words, 30, 0, 1)
        assert np.flatnonzero(kind == WORD_KIND).tolist() == [10 - lead, 11 - lead, 12 - lead]
    _, kind = s4c.grid_for("ontime", words, 30, 0, 1)
    assert (kind == WORD_KIND).sum() == 3
    with pytest.raises(ValueError):
        s4c.grid_for("chunk3", words, 30, 0, 1)


def test_variants_change_only_lr_and_data():
    v1, v2, v3 = (s4c.variant_config(v, "chunk1") for v in ("V1", "V2", "V3"))
    assert (v1["lr"], v1["data"]) == (5e-5, "stretch")
    assert (v2["lr"], v2["data"]) == (1e-5, "stretch")
    assert (v3["lr"], v3["data"]) == (5e-5, "call")
    for cfg in (v1, v2, v3):
        assert cfg["layout"] == "chunk1" and cfg["max_steps"] == 600 and cfg["saves"] == [150, 300, 600]
        assert cfg["eval_every"] == 50 and cfg["eval_seeds"] == [0, 1, 2] and cfg["live_weight"] == 0.0
        # as S4: LoRA, seed, window, stretches, loss weights
        for k in ("r", "alpha", "dropout", "seed", "window", "train_frames", "heldout_frames", "grad_clip"):
            assert cfg[k] == run.CONFIG[k]
    assert run.CONFIG["lr"] == 2e-4 and run.CONFIG["max_steps"] == 500  # S4 untouched


def test_free_ranges_leave_out_the_excluded_frames():
    assert s4c.free_ranges(100, [(10, 20), (50, 60)]) == [(0, 10), (20, 50), (60, 100)]
    assert s4c.free_ranges(100, [(0, 5), (90, 120), (40, 45), (42, 50)]) == [(5, 40), (50, 90)]


def test_even_windows_split_a_range_into_near_equal_parts():
    assert s4c.even_windows(0, 4500, 2250) == [(0, 2250), (2250, 4500)]
    w = s4c.even_windows(84, 9024, 2250)  # 8940 frames -> 4 windows of 2235
    assert len(w) == 4 and w[0][0] == 84 and w[-1][1] == 9024
    assert {b - a for a, b in w} == {2235}
    assert all(b == c for (_, b), (c, _) in zip(w, w[1:]))
    w = s4c.even_windows(0, 7764, 2250)
    assert len(w) == 4 and max(b - a for a, b in w) - min(b - a for a, b in w) <= 1
    assert s4c.even_windows(0, 180, 2250) == [(0, 180)]


def test_call_windows_skip_tiny_ranges_and_report_them():
    # the shape of call 100000001: speaker_b's reference clip at the start, speaker_a's in the middle,
    # the held-out stretch near the end
    n = 19293
    exclude = [(9, 84), (9024, 9099), (16863, 19113)]
    wins, info = s4c.call_windows(n, exclude, 2250)
    assert info["dropped_frames"] == 9 and info["ranges"] == 3
    assert sum(b - a for a, b in wins) == n - 9 - 75 - 75 - 2250
    assert max(b - a for a, b in wins) <= 2250
    for a, b in wins:
        assert all(b <= x or y <= a for x, y in exclude)


def _metrics(seeds):
    return {"audio_loss": float(np.mean(seeds)), "audio_loss_seeds": list(seeds), "text_ce_all": 1.0}


def test_p2_winner_lowest_audio_loss_in_every_seed():
    res = {"d9": _metrics([0.42, 0.41, 0.43]), "ontime": _metrics([0.41, 0.40, 0.42]),
           "chunk1": _metrics([0.39, 0.38, 0.40]), "chunk2": _metrics([0.395, 0.385, 0.405])}
    out = s4c.pick_layout(res)
    assert out["winner"] == "chunk1" and out["rule"] == "audio loss" and out["ranked"][0] == "chunk1"


def test_p2_tie_between_chunks_goes_to_chunk_lead_1():
    # founder 2026-12-05: among chunk layouts a tie goes to chunk lead 1
    res = {"d9": _metrics([0.42, 0.41, 0.43]), "ontime": _metrics([0.41, 0.40, 0.42]),
           "chunk1": _metrics([0.391, 0.379, 0.401]), "chunk2": _metrics([0.39, 0.38, 0.40])}
    out = s4c.pick_layout(res)
    assert out["best"] == "chunk2" and out["runner_up"] == "chunk1"
    assert out["winner"] == "chunk1" and out["rule"].startswith("tie")


def test_p2_chunk_tied_with_d9_or_layout_a_wins():
    res = {"d9": _metrics([0.391, 0.379, 0.401]), "ontime": _metrics([0.41, 0.40, 0.42]),
           "chunk1": _metrics([0.42, 0.41, 0.43]), "chunk2": _metrics([0.39, 0.38, 0.402])}
    out = s4c.pick_layout(res)
    assert {out["best"], out["runner_up"]} == {"d9", "chunk2"} and out["winner"] == "chunk2"


def test_p2_d9_tied_with_layout_a_is_left_to_the_founder():
    res = {"d9": _metrics([0.39, 0.38, 0.40]), "ontime": _metrics([0.391, 0.379, 0.401]),
           "chunk1": _metrics([0.42, 0.41, 0.43]), "chunk2": _metrics([0.43, 0.42, 0.44])}
    out = s4c.pick_layout(res)
    assert out["winner"] is None and "founder" in out["rule"]


def test_better_p1_setting_by_the_ratio_rule():
    # founder 2026-12-05: adapter / untrained German probability above 0.294 / 0.818
    t = {"untrained@g10": _row(0.8, 0.2), "s4b_A@g10": _row(0.4, 0.2),
         "untrained@s4": _row(0.8, 0.2), "s4b_A@s4": _row(0.2, 0.2)}
    out = s4c.better_setting(t)
    assert out["live_ratio"] == pytest.approx(0.294 / 0.818) and out["setting"] == "g10"
    t["s4b_A@s4"] = _row(0.5, 0.2)
    assert s4c.better_setting(t)["setting"] == "s4"
    t["s4b_A@s4"] = t["s4b_A@g10"] = _row(0.25, 0.2)
    assert s4c.better_setting(t)["setting"] is None


def test_screen_picks_the_save_with_the_highest_german_probability():
    table = {"V1@150": {"p_de": 0.5}, "V1@300": {"p_de": 0.7}, "V1@600": {"p_de": 0.6},
             "V2@150": {"p_de": 0.4}, "V2@300": {"p_de": 0.4}, "V2@600": {"p_de": 0.3}}
    assert s4c.pick_saves(table) == {"V1": 300, "V2": 150}  # tie -> the earlier save


def _row(p, t):
    return {"p_de": p, "text_active_share": t}


def test_full_pass_bar_s4_control_and_three_variants():
    table = {"untrained": _row(0.8, 0.24), "s4_run2_best": _row(0.35, 0.09),
             "V1": _row(0.75, 0.25), "V2": _row(0.70, 0.30), "V3": _row(0.78, 0.20)}
    bar = s4c.full_bar(table)
    assert bar["passes"] == {"s4_run2_best": False, "V1": True, "V2": False, "V3": False}
    assert bar["winner"] == "V1" and bar["trusted"]


def test_p1_bar_checks_the_s4b_adapter_against_the_untrained_model_at_each_setting():
    table = {"untrained@g10": _row(0.8, 0.2), "s4b_A@g10": _row(0.75, 0.2),
             "untrained@s4": _row(0.8, 0.2), "s4b_A@s4": _row(0.3, 0.2)}
    out = s4c.p1_bar(table)
    assert out["g10"]["passes"] == {"s4b_A": True} and out["s4"]["passes"] == {"s4b_A": False}
    assert out["stop"] is True  # the S4b-A adapter passes at a P1 setting: ask the founder
    table["s4b_A@g10"] = _row(0.5, 0.2)
    assert s4c.p1_bar(table)["stop"] is False


def test_job_labels():
    assert s4c.label("V1", 150) == "V1@150" and s4c.label("untrained", sampler="g10") == "untrained@g10"
    assert s4c.label("V2") == "V2"


def test_c1_checks_only_the_training_data():
    ok = {"after_end": 0}
    late = {"train": {"chunk1": ok, "chunk2": ok}, "v3_data": {"chunk1": ok, "chunk2": ok},
            "call": {"chunk1": {"after_end": 8}, "chunk2": {"after_end": 8}}}
    assert s4c.c1_ok(late)  # the whole call holds the held-out stretch and references: not trained on
    late["v3_data"]["chunk2"] = {"after_end": 1}
    assert not s4c.c1_ok(late)
