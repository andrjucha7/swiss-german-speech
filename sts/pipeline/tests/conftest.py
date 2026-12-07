"""Synthetic audio for the S2 pipeline tests. No real call audio is ever used."""
import numpy as np
import pytest

SR = 24000


def voice(duration, f0, sr=SR, seed=0, level=0.3):
    """A speech-like signal: a few harmonics of f0 with a 4 Hz syllable envelope."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(round(duration * sr))) / sr
    sig = sum(np.sin(2 * np.pi * f0 * k * t + rng.uniform(0, 2 * np.pi)) / k for k in range(1, 6))
    env = 0.55 + 0.45 * np.sin(2 * np.pi * 4.0 * t + rng.uniform(0, 2 * np.pi))
    sig = sig * env
    return (level * sig / np.max(np.abs(sig))).astype(np.float32)


def place(total, sr, parts):
    """Mix (start_s, signal) parts into one buffer of `total` seconds."""
    out = np.zeros(int(round(total * sr)), dtype=np.float32)
    for start, sig in parts:
        i = int(round(start * sr))
        out[i:i + len(sig)] += sig[: len(out) - i]
    return out


@pytest.fixture
def sr():
    return SR


@pytest.fixture
def two_voices():
    """A 60 s 'call': speaker_a (120 Hz) and speaker_b (210 Hz) take turns, with one 2 s overlap.

    Returns (mix, turns, overlaps, sources) with times in seconds.
    """
    turns = {
        "speaker_a": [(2.0, 12.0), (20.0, 30.0), (44.0, 52.0)],
        "speaker_b": [(12.5, 20.0), (28.0, 40.0), (52.5, 58.0)],
    }
    a = [(s, voice(e - s, 120, seed=i)) for i, (s, e) in enumerate(turns["speaker_a"])]
    l = [(s, voice(e - s, 210, seed=10 + i)) for i, (s, e) in enumerate(turns["speaker_b"])]
    src_a = place(60, SR, a)
    src_l = place(60, SR, l)
    mix = src_a + src_l
    overlaps = [(28.0, 30.0)]
    return mix, turns, overlaps, {"speaker_a": src_a, "speaker_b": src_l}
