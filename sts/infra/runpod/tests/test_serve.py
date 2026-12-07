import asyncio
import logging
from dataclasses import dataclass

from haru_s1.serve import instrument


@dataclass
class FakeFrame:
    seconds: float


class FakeConversation:
    """Stands in for haru.backends.LocalConversation (async start/step/close)."""

    def __init__(self, seconds):
        self._seconds = list(seconds)
        self.closed = False

    async def start(self):
        return FakeFrame(2.0)  # prompt prefill: not a live frame

    async def step(self, user_audio):
        return FakeFrame(self._seconds.pop(0))

    async def close(self):
        self.closed = True


def run(conv, steps):
    async def go():
        await conv.start()
        for _ in range(steps):
            await conv.step(None)
        await conv.close()

    asyncio.run(go())


def test_final_line_on_close_counts_only_step_frames(caplog):
    cls = instrument(type("C", (FakeConversation,), {}), every=1000)
    caplog.set_level(logging.INFO, logger="haru_s1")
    conv = cls([0.040, 0.060])
    run(conv, 2)
    assert conv.closed
    finals = [r.getMessage() for r in caplog.records if "(final)" in r.getMessage()]
    assert len(finals) == 1
    assert "conversation 1 frames=2" in finals[0]
    assert "mean=50.0 ms" in finals[0]


def test_running_line_every_n_frames(caplog):
    cls = instrument(type("C", (FakeConversation,), {}), every=3)
    caplog.set_level(logging.INFO, logger="haru_s1")
    run(cls([0.040] * 7), 7)
    running = [r.getMessage() for r in caplog.records if "(running)" in r.getMessage()]
    assert [("frames=3" in m, "frames=6" in m) for m in running] == [(True, False), (False, True)]


def test_each_conversation_gets_its_own_stats_and_number(caplog):
    cls = instrument(type("C", (FakeConversation,), {}), every=1000)
    caplog.set_level(logging.INFO, logger="haru_s1")
    run(cls([0.010]), 1)
    run(cls([0.100, 0.100]), 2)
    finals = [r.getMessage() for r in caplog.records if "(final)" in r.getMessage()]
    assert "conversation 1 frames=1" in finals[0] and "mean=10.0 ms" in finals[0]
    assert "conversation 2 frames=2" in finals[1] and "mean=100.0 ms" in finals[1]


def test_close_twice_logs_once(caplog):
    cls = instrument(type("C", (FakeConversation,), {}), every=1000)
    caplog.set_level(logging.INFO, logger="haru_s1")
    conv = cls([0.010])
    run(conv, 1)
    asyncio.run(conv.close())
    assert sum("(final)" in r.getMessage() for r in caplog.records) == 1
