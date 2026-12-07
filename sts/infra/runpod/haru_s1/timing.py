"""Per-frame generation time statistics for the S1 spike (criterion C1).

Haru-4B generates one 133 ms frame (3200 samples at 24 kHz) per step. Real
time holds only if both the mean and the p95 compute time per frame stay
under that budget. This module is pure Python so it can be tested on the Mac
without torch or haru installed.
"""

from __future__ import annotations

import math

SAMPLE_RATE = 24_000
FRAME_SAMPLES = 3_200
FRAME_BUDGET_MS = FRAME_SAMPLES / SAMPLE_RATE * 1000.0


class FrameStats:
    """Collects per-frame compute times (in seconds) for one conversation."""

    def __init__(self) -> None:
        self._ms: list[float] = []

    def add(self, seconds: float) -> None:
        self._ms.append(seconds * 1000.0)

    @property
    def count(self) -> int:
        return len(self._ms)

    @property
    def mean_ms(self) -> float | None:
        if not self._ms:
            return None
        return sum(self._ms) / len(self._ms)

    @property
    def p95_ms(self) -> float | None:
        if not self._ms:
            return None
        ordered = sorted(self._ms)
        rank = math.ceil(0.95 * len(ordered))  # nearest-rank method
        return ordered[rank - 1]

    @property
    def max_ms(self) -> float | None:
        return max(self._ms) if self._ms else None

    @property
    def real_time(self) -> bool | None:
        if not self._ms:
            return None
        return self.mean_ms < FRAME_BUDGET_MS and self.p95_ms < FRAME_BUDGET_MS

    def line(self, label: str, final: bool = False) -> str:
        kind = "final" if final else "running"
        audio_s = round(self.count * FRAME_SAMPLES / SAMPLE_RATE)
        head = f"frame timing ({kind}): {label} frames={self.count} ({audio_s} s)"
        if not self._ms:
            return f"{head} no frames"
        verdict = "REAL TIME OK" if self.real_time else "TOO SLOW"
        return (
            f"{head} mean={self.mean_ms:.1f} ms p95={self.p95_ms:.1f} ms "
            f"max={self.max_ms:.1f} ms budget={FRAME_BUDGET_MS:.1f} ms -> {verdict}"
        )
