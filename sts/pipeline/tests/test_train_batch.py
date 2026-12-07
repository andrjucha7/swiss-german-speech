"""S4 training examples: windows of the stretch, fresh input noise, clean targets."""
import numpy as np

from harutrain.batch import examples
from haruseq.sequence import build_prefix


def _parts(n=100, d=4):
    rng = np.random.default_rng(0)
    prefix = build_prefix([1, 2, 3], rng.standard_normal((5, d)), 60, 61)
    return prefix, np.arange(n) % 50, rng.standard_normal((n, d)), rng.standard_normal((n, d))


def test_windows_cover_the_stretch_exactly():
    prefix, ids, own, other = _parts()
    ex = examples(prefix, ids, own, other, (10, 75), window=30)
    assert [e.frames for e in ex] == [(10, 40), (40, 70), (70, 75)]
    assert np.array_equal(ex[1].text, ids[40:70])
    assert np.array_equal(ex[1].model_mean, own[40:70]) and np.array_equal(ex[1].user_mean, other[40:70])


def test_each_seed_noises_the_inputs_again():
    prefix, ids, own, other = _parts()
    e = examples(prefix, ids, own, other, (0, 20), window=20)[0]
    s1, s1b, s2 = e.sequence(0.5, 1), e.sequence(0.5, 1), e.sequence(0.5, 2)
    S = s1.start
    assert S == len(prefix)
    assert np.array_equal(s1.model_latents, s1b.model_latents)
    assert not np.allclose(s1.model_latents[S:], s2.model_latents[S:])
    assert not np.allclose(s1.model_latents[S:], s1.user_latents[S:])
    assert np.array_equal(s1.model_latents[:S], prefix.model_latents)  # reference untouched
    assert np.array_equal(s1.tokens[S:], ids[:20])
