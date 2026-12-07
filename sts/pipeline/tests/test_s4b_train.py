"""S4b C3/C4 loop mechanics on the tiny model: the evaluation adds the live-setting
audio error without moving S4's numbers, the loop passes the loss options, and
with the live term off the loop is S4's, step for step."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")

from harutrain.lora import attach, checksums  # noqa: E402
from harutrain.train import evaluate, train  # noqa: E402
from test_train_loop import _data  # noqa: E402
from tiny_haru import TinyHaru  # noqa: E402


def test_evaluate_with_live_adds_live_error_and_keeps_the_s4_numbers():
    exs, kind = _data()
    model = TinyHaru()
    s4 = evaluate(model, exs, kind, 0.1, seeds=(0, 1))
    both = evaluate(model, exs, kind, 0.1, seeds=(0, 1), live=True)
    assert {k: both[k] for k in s4} == s4
    assert "live_error" not in s4 and both["live_error"] > 0


def _run(loss_kw, steps=6):
    torch.manual_seed(0)
    model = TinyHaru()
    attach(model, r=4, alpha=8)
    exs, _ = _data()
    out = train(model, exs, 0.1, lr=1e-2, max_steps=steps, min_steps=100, grad_ckpt=False, **loss_kw)
    return model, out


def test_live_term_off_is_the_s4_loop_step_for_step():
    _, s4 = _run({})
    _, off = _run({"loss_kw": {"live_weight": 0.0}})
    strip = [{k: v for k, v in r.items() if k != "seconds"} for r in s4["curve"]]
    assert strip == [{k: v for k, v in r.items() if k != "seconds"} for r in off["curve"]]


def test_live_term_on_trains_through_the_frozen_head_only():
    torch.manual_seed(0)
    model = TinyHaru()
    before = checksums(model)
    attach(model, r=4, alpha=8)
    exs, kind = _data()
    first = evaluate(model, exs, kind, 0.1, seeds=(0,), live=True)["live_error"]
    out = train(model, exs, 0.1, lr=1e-2, max_steps=20, min_steps=100, grad_ckpt=False,
                loss_kw={"live_weight": 1.0})
    assert all("live" in r for r in out["curve"])
    assert evaluate(model, exs, kind, 0.1, seeds=(0,), live=True)["live_error"] < first
    assert checksums(model) == before


def test_early_stop_can_select_on_the_live_error():
    torch.manual_seed(0)
    model = TinyHaru()
    attach(model, r=4, alpha=8)
    exs, kind = _data()
    seen = []
    out = train(model, exs, 0.1, lr=1e-2, max_steps=8, eval_every=2, grad_ckpt=False,
                eval_fn=lambda: {"held": evaluate(model, exs, kind, 0.1, seeds=(0,), live=True)},
                select=lambda row: row["held"]["live_error"], patience=3, on_best=seen.append,
                loss_kw={"live_weight": 1.0})
    best = min(out["evals"], key=lambda e: (e["held"]["live_error"], e["step"]))
    assert out["best_step"] == best["step"] and seen[-1] == best["step"]
    assert np.isfinite(out["best"])
