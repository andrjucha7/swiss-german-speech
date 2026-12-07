"""C1 and C4 decision rules of the S4 pod run (numbers only)."""
from harutrain.run import c1_check, c4_check


def test_c1_matches_within_tolerance():
    s3 = {"text_ce_all": 2.380, "text_ce_word": 14.591, "audio_loss": 0.4112}
    assert c1_check(s3, dict(s3))["ok"]
    near = {"text_ce_all": 2.3801, "text_ce_word": 14.592, "audio_loss": 0.41121}
    assert c1_check(s3, near)["ok"]
    off = {"text_ce_all": 2.5, "text_ce_word": 14.591, "audio_loss": 0.4112}
    res = c1_check(s3, off)
    assert not res["ok"] and abs(res["rel_diff"]["text_ce_all"] - 0.12 / 2.38) < 1e-9


def test_c4_needs_half_word_ce_and_ten_percent_less_audio():
    before = {"text_ce_word": 14.0, "audio_loss": 0.40}
    assert c4_check(before, {"text_ce_word": 7.0, "audio_loss": 0.36})["ok"]
    assert not c4_check(before, {"text_ce_word": 7.1, "audio_loss": 0.30})["ok"]
    assert not c4_check(before, {"text_ce_word": 3.0, "audio_loss": 0.37})["ok"]


def test_run2_config_follows_the_founder_decision():
    from harutrain.run import CONFIG

    assert CONFIG["max_steps"] == 500 and CONFIG["eval_every"] == 50 and CONFIG["patience"] == 3
    assert CONFIG["eval_seeds"] == [0, 1, 2] and CONFIG["select"] == "held audio_loss"
    assert CONFIG["seed"] == 0 and CONFIG["variant"] == "lead1" and CONFIG["merge_tol"] == 0.01
    assert (CONFIG["train_frames"], CONFIG["heldout_frames"], CONFIG["window"]) == (4500, 2250, 2250)


def test_merged_adapter_must_match_within_one_percent():
    from harutrain.run import merge_check

    unmerged = {"text_ce_all": 2.0, "text_ce_word": 10.0, "audio_loss": 0.40}
    assert merge_check(unmerged, {"text_ce_all": 2.019, "text_ce_word": 9.91, "audio_loss": 0.4039})["ok"]
    res = merge_check(unmerged, {"text_ce_all": 2.0, "text_ce_word": 10.0, "audio_loss": 0.405})
    assert not res["ok"] and abs(res["rel_diff"]["audio_loss"] - 0.0125) < 1e-9
    assert not merge_check(unmerged, {"text_ce_all": 2.03, "text_ce_word": 10.0, "audio_loss": 0.40})["ok"]


def test_best_must_beat_the_base_model_on_held_out_audio():
    from harutrain.run import beats_base

    assert beats_base({"audio_loss": 0.43}, {"audio_loss": 0.42})
    assert not beats_base({"audio_loss": 0.43}, {"audio_loss": 0.43})
    assert not beats_base({"audio_loss": 0.43}, {"audio_loss": 0.44})
