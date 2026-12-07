"""C5 metrics from per-frame values, and the C6/C7 winner rule."""
import numpy as np
import pytest

from haruseq.grid import EOP_KIND, PAD_KIND, WORD_KIND
from haruseq.metrics import aggregate_seeds, eop_within, frame_metrics, pick_winner

K = np.array([PAD_KIND, PAD_KIND, EOP_KIND, WORD_KIND, WORD_KIND])


def test_frame_metrics():
    lp = np.log(np.array([0.5, 0.5, 0.25, 0.1, 0.1]))
    pad = np.array([2.0, 0.0, 0.0, 0.0, 0.0])
    eop = np.array([1.0, 1.0, 3.0, 0.0, 0.0])
    argmax_ok = np.array([True, False, True, False, True])
    mse = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    m = frame_metrics(lp, K, pad, eop, argmax_ok, mse)
    assert m["text_ce_all"] == pytest.approx(-lp.mean())
    assert m["text_ce_word"] == pytest.approx(-np.log(0.1))
    assert m["pad_acc"] == pytest.approx(0.5)    # PAD > EOP on frame 0 only
    assert m["eop_acc"] == pytest.approx(1.0)
    assert m["word_top1"] == pytest.approx(0.5)
    assert m["audio_loss"] == pytest.approx(3.0)
    assert m["frames"] == 5 and m["word_frames"] == 2 and m["eop_frames"] == 1


def test_eop_within_counts_a_predicted_eop_near_the_target():
    kind = np.array([PAD_KIND] * 10)
    kind[[2, 7]] = EOP_KIND
    pred = np.zeros(10, bool)
    pred[4] = True                       # 2 frames after the first EOP target
    assert eop_within(kind, pred, 0) == 0.0
    assert eop_within(kind, pred, 1) == 0.0
    assert eop_within(kind, pred, 2) == 0.5
    assert eop_within(kind, pred, 3) == 1.0  # 4 is 3 frames before 7


def test_eop_within_ignores_eop_over_pad_on_word_frames():
    # PAD PAD EOP WORD WORD PAD: the model has eop > pad on the word frames only
    # (it wants to speak there); that is not an EOP prediction.
    kind = np.array([PAD_KIND, PAD_KIND, EOP_KIND, WORD_KIND, WORD_KIND, PAD_KIND])
    pad = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 1.0])
    eop = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 0.0])
    m = frame_metrics(np.zeros(6), kind, pad, eop, np.ones(6, bool), np.zeros(6))
    assert m["eop_acc_pm1"] == 0.0 and m["eop_acc_pm2"] == 0.0
    pad[1], eop[1] = 0.0, 1.0            # EOP predicted one frame early
    m = frame_metrics(np.zeros(6), kind, pad, eop, np.ones(6, bool), np.zeros(6))
    assert m["eop_acc_pm1"] == 1.0


def test_frame_metrics_reports_eop_within_1_and_2():
    # PAD PAD PAD EOP WORD: EOP predicted 2 frames early counts for +-2, not +-1.
    kind = np.array([PAD_KIND, PAD_KIND, PAD_KIND, EOP_KIND, WORD_KIND])
    eop = np.array([0.0, 1.0, 0.0, 0.0, 0.0])
    m = frame_metrics(np.zeros(5), kind, np.zeros(5) + 0.5, eop, np.ones(5, bool), np.zeros(5))
    assert m["eop_acc_pm1"] == 0.0 and m["eop_acc_pm2"] == 1.0


def test_aggregate_seeds_means_metrics_and_keeps_audio_loss_per_seed():
    per_seed = [{"audio_loss": x, "text_ce_word": 2.0, "frames": 5} for x in (1.0, 2.0, 3.0)]
    a = aggregate_seeds(per_seed)
    assert a["audio_loss"] == pytest.approx(2.0)
    assert a["audio_loss_seeds"] == [1.0, 2.0, 3.0]
    assert a["audio_loss_std"] == pytest.approx(np.std([1.0, 2.0, 3.0], ddof=1))
    assert a["text_ce_word"] == 2.0 and a["frames"] == 5


CONTROLS = ("late20", "early20")


def seeds(base, step=(0.0, 0.01, -0.01, 0.02, -0.02)):
    return {"audio_loss_seeds": [base + s for s in step], "text_ce_word": 1.0, "eop_acc": 0.0}


def table(**v):
    return {name: {"speaker_a": seeds(x), "speaker_b": seeds(x + 0.3)} for name, x in v.items()}


def test_clear_lowest_audio_loss_wins():
    r = table(a=0.50, b=0.40, c=0.45, late20=0.60, early20=0.62)
    w = pick_winner(r, CONTROLS, fallback="c")
    assert w["controls_ok"] and w["winner"] == "b" and w["rule"] == "audio loss"
    assert w["paired"]["a"]["speaker_a"] == pytest.approx([0.10] * 5)  # same seeds, paired
    assert w["runner_up"] == "c"


def test_lead_inside_the_seed_noise_falls_back_to_haru_convention():
    r = table(a=0.50, b=0.40, late20=0.60, early20=0.62)
    r["a"]["speaker_b"]["audio_loss_seeds"][2] = 0.69  # one seed where b is not ahead of a
    r["b"]["speaker_b"]["audio_loss_seeds"][2] = 0.70
    w = pick_winner(r, CONTROLS, fallback="a")
    assert w["controls_ok"] and w["winner"] == "a" and w["rule"] == "tie, Haru convention"


def test_a_control_not_worse_in_one_direction_gives_no_winner():
    r = table(a=0.50, late20=0.60, early20=0.62)
    r["early20"]["speaker_b"] = seeds(0.70)  # below a's 0.80 in speaker_b
    w = pick_winner(r, CONTROLS, fallback="a")
    assert w["winner"] is None and not w["controls_ok"]
