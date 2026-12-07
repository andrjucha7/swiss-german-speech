"""Speaker embeddings with pyannote (GPU libraries are imported only when used).

Needs a Hugging Face token in the environment variable HF_TOKEN with access to the model below.
"""
from __future__ import annotations

import functools
import os

import numpy as np

MODEL_SR = 16000
EMBEDDING = "pyannote/wespeaker-voxceleb-resnet34-LM"


def _torch():
    import torch
    return torch


def _device():
    t = _torch()
    return t.device("cuda" if t.cuda.is_available() else "cpu")


def resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return np.asarray(x, np.float32)
    import torchaudio.functional as F
    t = _torch().from_numpy(np.ascontiguousarray(x, dtype=np.float32))
    return F.resample(t, sr_in, sr_out).numpy()


def _hf():
    value = os.environ.get("HF_TOKEN")
    if not value:
        raise RuntimeError("HF_TOKEN is not set")
    return value


@functools.lru_cache(None)
def _embedding():
    from pyannote.audio import Inference, Model
    model = Model.from_pretrained(EMBEDDING, use_auth_token=_hf())
    return Inference(model, window="whole").to(_device())


def embed(samples: np.ndarray, sr: int) -> np.ndarray:
    x16 = resample(samples, sr, MODEL_SR)
    wave = {"waveform": _torch().from_numpy(x16)[None, :], "sample_rate": MODEL_SR}
    return np.asarray(_embedding()(wave)).reshape(-1)
