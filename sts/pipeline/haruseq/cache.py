"""Keyed file caches for call-derived data (ASR words, codec latents).

A file is reused when its stored key matches; otherwise ``fn`` runs and the
result replaces it. Files are written atomically with mode 600: they hold
call data and stay on the pod volume.
"""
from __future__ import annotations

import io
import json
import os
from pathlib import Path

import numpy as np


def _write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as fh:
        fh.write(data)
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)


def cached_json(path, key: str, fn):
    path = Path(path)
    if path.exists():
        saved = json.loads(path.read_text())
        if saved.get("key") == key:
            return saved["result"]
    result = fn()
    _write(path, json.dumps({"key": key, "result": result}).encode())
    return result


def cached_npy(path, key: str, fn) -> np.ndarray:
    path = Path(path)
    if path.exists():
        with np.load(path, allow_pickle=False) as z:
            if str(z["key"]) == key:
                return z["value"]
    value = np.asarray(fn())
    buf = io.BytesIO()
    np.savez(buf, key=np.array(key), value=value)
    _write(path, buf.getvalue())
    return value
