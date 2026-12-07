import wave

import pytest

from haru_s1.refs import MAX_SECONDS, MIN_SECONDS, PAGE, ref_path, save_reference

RATE = 24_000


def test_only_the_two_speaker_labels_are_allowed(tmp_path):
    assert ref_path(tmp_path, "speaker_a") == tmp_path / "speaker_a.wav"
    assert ref_path(tmp_path, "speaker_b") == tmp_path / "speaker_b.wav"
    for bad in ("", "speaker_a", "../x", "speaker_a.wav", "other"):
        with pytest.raises(ValueError):
            ref_path(tmp_path, bad)


def test_saves_24k_mono_16bit_wav(tmp_path):
    samples = [0.0, 0.5, -0.5, 1.5, -1.5] * (RATE * 2)  # 10 s
    seconds = save_reference(tmp_path, "speaker_b", samples)
    assert seconds == pytest.approx(10.0)
    with wave.open(str(tmp_path / "speaker_b.wav")) as w:
        assert (w.getnchannels(), w.getframerate(), w.getsampwidth()) == (1, RATE, 2)
        assert w.getnframes() == len(samples)
        first = w.readframes(5)
    values = [int.from_bytes(first[i : i + 2], "little", signed=True) for i in range(0, 10, 2)]
    assert values == [0, 16383, -16383, 32767, -32767]  # clipped to [-1, 1]


def test_rejects_too_short_and_too_long(tmp_path):
    with pytest.raises(ValueError, match="short"):
        save_reference(tmp_path, "speaker_a", [0.0] * int(RATE * (MIN_SECONDS - 0.1)))
    with pytest.raises(ValueError, match="long"):
        save_reference(tmp_path, "speaker_a", [0.0] * int(RATE * (MAX_SECONDS + 0.1)))
    assert not (tmp_path / "speaker_a.wav").exists()


def test_overwrite_replaces_the_clip(tmp_path):
    save_reference(tmp_path, "speaker_a", [0.1] * RATE * 8)
    save_reference(tmp_path, "speaker_a", [0.1] * RATE * 12)
    with wave.open(str(tmp_path / "speaker_a.wav")) as w:
        assert w.getnframes() == RATE * 12


def test_page_records_and_selects_both_voices():
    for text in ('["speaker_a", "speaker_b"]', "/s1/refs/", "/s1/voice/", "/s1/status", "MediaRecorder"):
        assert text in PAGE


def test_status_lists_saved_clips_and_no_active_voice(tmp_path):
    from haru_s1.refs import status

    save_reference(tmp_path, "speaker_b", [0.0] * RATE * 10)
    assert status(tmp_path) == {"clips": {"speaker_a": None, "speaker_b": 10.0}, "active": None}


def test_select_remembers_the_voice_across_restarts(tmp_path):
    from haru_s1.refs import active, select

    save_reference(tmp_path, "speaker_a", [0.0] * RATE * 10)
    assert select(tmp_path, "speaker_a") == tmp_path / "speaker_a.wav"
    assert active(tmp_path) == "speaker_a"
    assert (tmp_path / "active").read_text().strip() == "speaker_a"


def test_select_needs_a_saved_clip(tmp_path):
    from haru_s1.refs import active, select

    with pytest.raises(ValueError, match="record"):
        select(tmp_path, "speaker_b")
    assert active(tmp_path) is None
