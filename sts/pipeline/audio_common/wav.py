"""16-bit PCM WAV read and write."""
from __future__ import annotations

import wave
from pathlib import Path

import numpy as np


def write_wav(path, samples: np.ndarray, sr: int) -> None:
    """Write 16-bit PCM WAV (mono for 1-D input, stereo for (n, 2))."""
    x = np.asarray(samples, dtype=np.float64)
    ch = 1 if x.ndim == 1 else x.shape[1]
    pcm = np.clip(np.round(x * 32767), -32768, 32767).astype("<i2")
    with wave.open(str(Path(path)), "wb") as w:
        w.setnchannels(ch)
        w.setsampwidth(2)
        w.setframerate(int(sr))
        w.writeframes(pcm.tobytes())


def read_wav(path):
    with wave.open(str(Path(path))) as w:
        sr, ch, n = w.getframerate(), w.getnchannels(), w.getnframes()
        assert w.getsampwidth() == 2, "16-bit PCM only"
        x = np.frombuffer(w.readframes(n), dtype="<i2").astype(np.float32) / 32767
    return (x if ch == 1 else x.reshape(-1, ch)), sr
