"""Maps times on an original recording onto a timeline where only kept stretches remain."""
from __future__ import annotations

from .intervals import Interval, merge


class TimeMap:
    """Maps original times to the kept timeline (kept stretches joined end to end)."""

    def __init__(self, kept):
        self.kept = merge(kept)
        self.offsets = []
        acc = 0.0
        for s, e in self.kept:
            self.offsets.append(acc)
            acc += e - s
        self.kept_duration = acc

    def to_kept(self, t: float):
        for (s, e), off in zip(self.kept, self.offsets):
            if s <= t <= e:
                return off + (t - s)
        return None

    def map_intervals(self, intervals) -> list[Interval]:
        out = []
        for s, e in merge(intervals):
            for (ks, ke), off in zip(self.kept, self.offsets):
                a, b = max(s, ks), min(e, ke)
                if b > a:
                    out.append((off + a - ks, off + b - ks))
        return merge(out, gap=1e-9)
