"""C9: a second S3 run reuses the cached words and latents (no new ASR, no new
encode). C8: the stats it writes hold numbers only. Synthetic call, no models."""
import json

import numpy as np

from audio_common.wav import write_wav
from haruseq import run

SR = 24000


def make_call(root):
    d = root / "calls" / "1"
    (d / "state").mkdir(parents=True)
    dur = 12.0
    (d / "state" / "diarize.json").write_text(json.dumps(
        {"key": "k1", "result": {"turns": {"speaker_a": [[0.5, 4.0]], "speaker_b": [[5.0, 9.0]]}}}))
    (d / "state" / "clip.json").write_text(json.dumps(
        {"key": "k2", "result": {"kept": [[0.0, dur]]}}))
    rng = np.random.default_rng(0)
    for spk in ("speaker_a", "speaker_b"):
        write_wav(d / f"{spk}.wav", (0.01 * rng.standard_normal(int(dur * SR))).astype(np.float32), SR)
    return d


class FakeASR:
    calls = 0

    def words(self, audio, speech, duration):
        FakeASR.calls += 1
        return [{"start": s, "end": e, "word": "x", "aligned": True, "whisper_start": s}
                for s, e in speech]


def fake_encode(audio):
    fake_encode.calls += 1
    return np.zeros((len(audio) // 3200, 4), np.float32)


fake_encode.calls = 0


def test_second_run_reuses_words_and_latents(tmp_path):
    d = make_call(tmp_path)
    out = tmp_path / "s3"
    call = run.load_call(d)
    assert set(call.speech) == {"speaker_a", "speaker_b"}

    stats = run.asr_stage(call, out, FakeASR)
    lat = run.latent_stage(call, out, fake_encode)
    assert FakeASR.calls == 2 and fake_encode.calls == 2
    assert lat["speaker_a"].shape == (90, 4)  # 12 s = 90 frames

    stats2 = run.asr_stage(run.load_call(d), out, FakeASR)
    run.latent_stage(run.load_call(d), out, fake_encode)
    assert FakeASR.calls == 2 and fake_encode.calls == 2
    assert stats2 == stats


def test_asr_stats_are_numbers_only(tmp_path):
    d = make_call(tmp_path)
    stats = run.asr_stage(run.load_call(d), tmp_path / "s3", FakeASR)
    for spk, s in stats.items():
        assert spk in ("speaker_a", "speaker_b")
        assert all(isinstance(v, (int, float)) for v in s.values())
        assert s["coverage"] >= 0.99


def test_a_recording_id_that_is_not_a_number_is_refused(tmp_path):
    import pytest

    for bad in ("../../tmp/x", "1/../2", "", "abc"):
        with pytest.raises(SystemExit):
            run.main(["asr", bad, "--calls", str(tmp_path / "calls"), "--out", str(tmp_path / "s3")])
    assert not (tmp_path / "s3").exists()


def test_score_refuses_words_cached_for_another_s2_state(tmp_path):
    import pytest

    d = make_call(tmp_path)
    out = tmp_path / "s3"
    run.asr_stage(run.load_call(d), out, FakeASR)
    assert run.words_for(run.load_call(d), out, "speaker_a")
    diar = json.loads((d / "state" / "diarize.json").read_text())
    diar["key"] = "k1-new"  # S2 ran again: the words no longer fit the tracks
    (d / "state" / "diarize.json").write_text(json.dumps(diar))
    with pytest.raises(ValueError):
        run.words_for(run.load_call(d), out, "speaker_a")
