import pytest

from haru_s1.timing import FRAME_BUDGET_MS, FrameStats


def test_budget_is_one_frame_of_audio():
    # 3200 samples at 24 kHz
    assert FRAME_BUDGET_MS == pytest.approx(133.333, abs=0.001)


def test_empty_stats_report_nothing():
    stats = FrameStats()
    assert stats.count == 0
    assert stats.mean_ms is None
    assert stats.p95_ms is None
    assert stats.real_time is None


def test_mean_and_p95_in_milliseconds():
    stats = FrameStats()
    for ms in range(1, 101):  # 1..100 ms
        stats.add(ms / 1000)
    assert stats.count == 100
    assert stats.mean_ms == pytest.approx(50.5)
    # nearest rank: the 95th of 100 sorted values
    assert stats.p95_ms == pytest.approx(95.0)
    assert stats.max_ms == pytest.approx(100.0)


def test_p95_nearest_rank_on_small_sample():
    stats = FrameStats()
    for s in (0.010, 0.020, 0.200):
        stats.add(s)
    # ceil(0.95 * 3) = 3rd value
    assert stats.p95_ms == pytest.approx(200.0)


def test_real_time_needs_mean_and_p95_under_budget():
    fast = FrameStats()
    for _ in range(100):
        fast.add(0.050)
    assert fast.real_time is True

    slow_tail = FrameStats()
    for i in range(100):
        slow_tail.add(0.200 if i < 10 else 0.050)  # mean 65 ms, p95 200 ms
    assert slow_tail.mean_ms < FRAME_BUDGET_MS
    assert slow_tail.real_time is False


def test_log_line_carries_the_numbers_for_c1():
    stats = FrameStats()
    for _ in range(4500):
        stats.add(0.040)
    line = stats.line("conversation 1", final=True)
    assert line == (
        "frame timing (final): conversation 1 frames=4500 (600 s) "
        "mean=40.0 ms p95=40.0 ms max=40.0 ms budget=133.3 ms -> REAL TIME OK"
    )


def test_log_line_flags_too_slow():
    stats = FrameStats()
    stats.add(0.150)
    assert stats.line("conversation 2").endswith("-> TOO SLOW")
    assert stats.line("conversation 2").startswith("frame timing (running): ")


def test_log_line_without_frames():
    assert FrameStats().line("conversation 3", final=True) == (
        "frame timing (final): conversation 3 frames=0 (0 s) no frames"
    )
