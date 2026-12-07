"""Pure parts of the teacher-forced run: windows, scored frames, input noise."""
import numpy as np

from haruseq.teacher import noisy, scored, windows


def test_windows_cover_all_frames_without_overlap():
    w = windows(5000, size=2250)
    assert w == [(0, 2250), (2250, 4500), (4500, 5000)]


def test_scored_excludes_the_reference_span():
    m = scored(10, exclude=(3, 6))
    assert m.tolist() == [True] * 3 + [False] * 3 + [True] * 4


def test_noisy_is_seeded_and_scales_per_frame():
    mean = np.zeros((400, 4), np.float32)
    a = noisy(mean, latent_std=0.8, seed=5)
    b = noisy(mean, latent_std=0.8, seed=5)
    assert np.array_equal(a, b) and a.dtype == np.float32
    assert not np.array_equal(a, noisy(mean, latent_std=0.8, seed=6))
    # one noise scale per frame (as Haru samples each streamed frame): frame spreads differ
    spread = np.abs(a).mean(axis=1)
    assert spread.std() > 0.1 * spread.mean()
