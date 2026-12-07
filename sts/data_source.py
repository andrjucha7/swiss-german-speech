"""The data interface for the speech-to-speech pipeline.

The original training data were private conversational recordings between two consenting
speakers. They are not published, and neither is the stage that prepared them (download,
speaker attribution, overlap handling, backup). To run `haruseq` and `harutrain` on your
own data, prepare each two-speaker recording as one folder in this layout:

    <recording>/
        speaker_a.wav          16-bit PCM mono, 24 kHz, the kept timeline of speaker A only
        speaker_b.wav          same length as speaker_a.wav, speaker B only
        state/clip.json        {"key": "<any string>", "result": {"kept": [[start_s, end_s], ...]}}
        state/diarize.json     {"key": "<any string>", "result": {"turns": {"speaker_a": [[s, e], ...],
                                                                         "speaker_b": [[s, e], ...]}}}

Times in `clip.json` and `diarize.json` are seconds on the original recording; `kept` lists
the stretches that remain in the two WAV files, joined end to end (see
`pipeline/audio_common/timemap.py`). The `key` values only feed the cache hash.

Use recordings you are allowed to train on: your own, ones with written consent from every
speaker, or a public dataset whose licence allows it (see `data/README.md`).
`check_recording()` tells you whether a folder meets the layout before a GPU run.
"""
from __future__ import annotations

import json
import wave
from pathlib import Path
from typing import Protocol

SPEAKERS = ("speaker_a", "speaker_b")
SAMPLE_RATE = 24_000


class Recording(Protocol):
    """What `haruseq.run.load_call` returns for one prepared folder."""

    duration: float
    speech: dict  # speaker -> [(start_s, end_s)] on the kept timeline

    def track(self, spk: str): ...


def check_recording(folder) -> list[str]:
    """Return a list of problems with a prepared recording folder (empty when it is usable)."""
    d = Path(folder)
    problems = []
    frames = []
    for spk in SPEAKERS:
        p = d / f"{spk}.wav"
        if not p.exists():
            problems.append(f"missing {p.name}")
            continue
        with wave.open(str(p)) as w:
            if (w.getnchannels(), w.getsampwidth(), w.getframerate()) != (1, 2, SAMPLE_RATE):
                problems.append(f"{p.name}: need mono 16-bit {SAMPLE_RATE} Hz")
            frames.append(w.getnframes())
    if len(frames) == 2 and frames[0] != frames[1]:
        problems.append("the two tracks differ in length")
    for name, path in (("clip", ("result", "kept")), ("diarize", ("result", "turns"))):
        f = d / "state" / f"{name}.json"
        if not f.exists():
            problems.append(f"missing state/{name}.json")
            continue
        data = json.loads(f.read_text())
        node = data
        for k in path:
            node = node.get(k, {}) if isinstance(node, dict) else {}
        if not node or "key" not in data:
            problems.append(f"state/{name}.json lacks 'key' or '{'.'.join(path)}'")
        if name == "diarize" and isinstance(node, dict) and set(node) != set(SPEAKERS):
            problems.append("state/diarize.json turns must have exactly speaker_a and speaker_b")
    return problems
