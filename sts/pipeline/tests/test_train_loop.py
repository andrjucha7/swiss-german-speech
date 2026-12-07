"""C2 + C4 mechanics on the tiny model: the loop lowers the loss, stops when the
loss flattens, leaves every frozen weight bit-identical, and the evaluation
splits text CE into all frames and word frames."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")

from haruseq.grid import EOP_KIND, PAD_KIND, WORD_KIND  # noqa: E402
from haruseq.sequence import build_prefix  # noqa: E402
from harutrain.batch import Example  # noqa: E402
from harutrain.lora import attach, checksums  # noqa: E402
from harutrain.train import evaluate, flattened, train  # noqa: E402
from tiny_haru import EOP, LATENT, PAD, TinyHaru  # noqa: E402


def _data(n=24, n_ex=2, seed=0):
    rng = np.random.default_rng(seed)
    prefix = build_prefix(list(rng.integers(0, 50, 5)), rng.standard_normal((4, LATENT)), PAD, EOP)
    kind = rng.choice([PAD_KIND, PAD_KIND, EOP_KIND, WORD_KIND], n * n_ex)
    ids = np.where(kind == WORD_KIND, rng.integers(0, 50, len(kind)),
                   np.where(kind == EOP_KIND, EOP, PAD)).astype(np.int64)
    own = rng.standard_normal((len(kind), LATENT)).astype(np.float32)
    other = rng.standard_normal((len(kind), LATENT)).astype(np.float32)
    exs = [Example(prefix, ids[a:a + n], own[a:a + n], other[a:a + n], (a, a + n)) for a in range(0, n * n_ex, n)]
    return exs, kind


def test_flattened():
    assert flattened([1.0] * 10, window=5) is True
    assert flattened(list(np.linspace(2, 1, 10)), window=5) is False
    assert flattened([1.0] * 9, window=5) is False  # needs two full windows


def test_train_lowers_loss_and_keeps_frozen_parts_bit_identical():
    model = TinyHaru()
    before = checksums(model)
    attach(model, r=4, alpha=8)
    exs, kind = _data()
    out = train(model, exs, latent_std=0.1, lr=1e-2, max_steps=60, min_steps=10, window=10, rel=0.0, seed=3)
    curve = [c["loss"] for c in out["curve"]]
    assert np.mean(curve[-10:]) < np.mean(curve[:10])
    assert all(isinstance(v, (int, float)) for c in out["curve"] for v in c.values())
    assert checksums(model) == before
    assert not model.lm.training


def test_train_stops_when_flat_and_at_max_steps():
    model = TinyHaru()
    attach(model, r=4, alpha=8)
    exs, _ = _data()
    flat = train(model, exs, latent_std=0.1, lr=0.0, max_steps=200, min_steps=10, window=5, rel=0.5, seed=0)
    assert flat["steps"] == 10 and flat["stopped"] == "flat"
    capped = train(model, exs, latent_std=0.1, lr=0.0, max_steps=7, min_steps=10, window=5, rel=0.5, seed=0)
    assert capped["steps"] == 7 and capped["stopped"] == "max_steps"


def test_evaluate_is_seeded_and_splits_word_frames():
    model = TinyHaru()
    exs, kind = _data()
    a = evaluate(model, exs, kind, latent_std=0.1, seeds=(0, 1))
    b = evaluate(model, exs, kind, latent_std=0.1, seeds=(0, 1))
    assert a == b
    assert a["frames"] == len(kind) and a["word_frames"] == int((kind == WORD_KIND).sum())
    assert a["text_ce_word"] != a["text_ce_all"] and a["audio_loss"] > 0


# ---- run 2: early stopping on the held-out evaluation ---------------------------

def test_early_stop_keeps_the_earliest_lowest_and_stops_after_patience():
    from harutrain.train import EarlyStop

    es = EarlyStop(patience=3)
    assert [es.update(s, v) for s, v in ((50, 0.5), (100, 0.4), (150, 0.4), (200, 0.45))] == [True, True, False, False]
    assert (es.best_step, es.best, es.stop) == (100, 0.4, False)
    assert es.update(250, 0.41) is False and es.stop  # 3 evaluations in a row without a new best
    es2 = EarlyStop(patience=3)
    es2.update(50, 0.5), es2.update(100, 0.6), es2.update(150, 0.49)
    assert es2.best_step == 150 and not es2.stop  # a new best resets the count


def _scripted(values):
    it = iter(values)
    return lambda: {"held": {"audio_loss": next(it)}}


def test_train_stops_on_held_out_patience_not_on_flat_loss():
    model = TinyHaru()
    attach(model, r=4, alpha=8)
    exs, _ = _data()
    saved = []
    out = train(model, exs, latent_std=0.1, lr=0.0, max_steps=40, min_steps=1, window=2, rel=0.5, seed=0,
                eval_every=2, eval_fn=_scripted([0.5, 0.4, 0.4, 0.45, 0.41, 0.39]),
                select=lambda r: r["held"]["audio_loss"], patience=3, on_best=saved.append)
    # the flat rule (window 2, rel 0.5, lr 0) would stop at step 4; the held-out rule stops at step 10
    assert out["stopped"] == "patience" and out["steps"] == 10
    assert out["best_step"] == 4 and out["best"] == 0.4 and saved == [2, 4]
    assert [e["step"] for e in out["evals"]] == [2, 4, 6, 8, 10]


def test_train_with_early_stop_ends_at_max_steps():
    model = TinyHaru()
    attach(model, r=4, alpha=8)
    exs, _ = _data()
    saved = []
    out = train(model, exs, latent_std=0.1, lr=0.0, max_steps=6, min_steps=1, seed=0, eval_every=2,
                eval_fn=_scripted([0.5, 0.4, 0.3]), select=lambda r: r["held"]["audio_loss"], patience=3,
                on_best=saved.append)
    assert out["stopped"] == "max_steps" and out["steps"] == 6
    assert out["best_step"] == 6 and saved == [2, 4, 6]
