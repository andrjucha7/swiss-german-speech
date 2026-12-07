"""C9: a second run reads the cache and does not transcribe or encode again."""
import stat

import numpy as np

from haruseq.cache import cached_json, cached_npy


def test_json_second_call_does_not_recompute(tmp_path):
    calls = []

    def asr():
        calls.append(1)
        return {"words": [[0.0, 0.5, "x"]]}

    p = tmp_path / "speaker_a.words.json"
    a = cached_json(p, "k1", asr)
    b = cached_json(p, "k1", asr)
    assert a == b and len(calls) == 1
    assert stat.S_IMODE(p.stat().st_mode) == 0o600


def test_json_new_key_recomputes(tmp_path):
    calls = []
    p = tmp_path / "w.json"
    cached_json(p, "k1", lambda: calls.append(1) or [1])
    cached_json(p, "k2", lambda: calls.append(2) or [2])
    assert calls == [1, 2]


def test_npy_second_call_does_not_recompute(tmp_path):
    calls = []

    def encode():
        calls.append(1)
        return np.arange(6, dtype=np.float32).reshape(3, 2)

    p = tmp_path / "speaker_a.latents.npy"
    a = cached_npy(p, "k", encode)
    b = cached_npy(p, "k", encode)
    assert np.array_equal(a, b) and len(calls) == 1
    assert stat.S_IMODE(p.stat().st_mode) == 0o600
    assert cached_npy(p, "other", encode).shape == (3, 2) and len(calls) == 2
