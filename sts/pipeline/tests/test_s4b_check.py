"""S4b check (founder 2026-12-05, option b): does a variant's one-step live output
shrink toward the mean latent across noise seeds? No training; numbers only."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from harutrain import s4b_check as chk  # noqa: E402


def _x1(f=200, d=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(f, d, generator=g) * 2.0 + 0.5


def test_outputs_that_ignore_the_noise_have_no_seed_spread():
    x1 = _x1()
    outs = torch.stack([x1 * 0.5] * 4)
    s = chk.spread(outs, x1)
    assert s["seed_var"] == pytest.approx(0.0, abs=1e-12) and s["seed_share"] == pytest.approx(0.0, abs=1e-12)
    assert s["live_error"] == pytest.approx(s["seed_mean_error"])


def test_outputs_at_the_mean_latent_shrink_to_zero():
    x1 = _x1()
    mu = x1.mean(0)
    s = chk.spread(torch.stack([mu.expand_as(x1)] * 3), x1)
    assert s["shrink"] == pytest.approx(0.0, abs=1e-9) and s["mu_rms"] == pytest.approx(float(mu.pow(2).mean().sqrt()))


def test_samples_like_the_target_keep_its_spread():
    x1 = _x1()
    g = torch.Generator().manual_seed(1)
    outs = torch.stack([x1 + 0.3 * torch.randn(x1.shape, generator=g) for _ in range(8)])
    s = chk.spread(outs, x1)
    assert 0.95 < s["shrink"] < 1.1
    assert s["seed_var"] == pytest.approx(0.09 * 7 / 8, rel=0.15)
    assert s["seed_mean_error"] < s["live_error"]
    assert s["target_var_about_mu"] == pytest.approx(float(((x1 - x1.mean(0)) ** 2).mean()))


def test_levels_count_frames_above_minus_40_db():
    loud = np.full(3200, 0.1, np.float32)
    quiet = np.zeros(3200, np.float32)
    lv = chk.levels(np.concatenate([loud, quiet, quiet, quiet]))
    assert lv["speech_share"] == pytest.approx(0.25)
    assert lv["frame_db_p50"] < -100 and lv["frame_db_max"] == pytest.approx(-20.0, abs=0.01)


def test_live_outputs_are_the_sampler_with_one_noise_per_seed():
    from tiny_haru import HIDDEN, LATENT, TinyHaru

    from harutrain.loss import live_sample

    model = TinyHaru(seed=0)
    h = torch.randn(30, HIDDEN)
    outs = chk.live_outputs(model, h, (0, 3), LATENT)
    assert outs.shape == (2, 30, LATENT)
    noise = torch.randn((30, LATENT), generator=torch.Generator().manual_seed(3)).to(model.dtype)
    assert torch.equal(outs[1], live_sample(model.head, h, noise).float())
    assert not torch.equal(outs[0], outs[1])


def test_decode_levels_unscale_and_decode_in_chunks():
    class Codec:
        def __init__(self):
            self.calls = []

        def decode(self, x):
            self.calls.append(x.shape[1])
            return x.mean(-1).repeat_interleave(3200, dim=1)

    class M:
        codec = Codec()

        @staticmethod
        def unscale_latents(z):
            return z * 0.0 + (z[:, :1] > 0).float() * 0.1

    z = torch.ones(10, 4)
    z[5:] = -1
    lv = chk.decode_levels(M, z, chunk=4)
    assert M.codec.calls == [4, 4, 2]
    assert lv["speech_share"] == pytest.approx(0.5)


def test_model_layouts_follow_the_variants():
    assert chk.layout_of("A") == "ontime" and chk.layout_of("C") == "ontime"
    assert chk.layout_of("B") == "d9" and chk.layout_of("untrained") == "d9" and chk.layout_of("s4_run2_best") == "d9"
    assert chk.SEEDS == tuple(range(8))


def test_main_scores_every_model_on_the_tiny_model_and_prints_numbers_only(tmp_path, monkeypatch, capsys):
    import json
    import sys
    import types

    pytest.importorskip("peft")
    import harutrain.s4b as s4b
    from harutrain import freerun as fr
    from harutrain.lora import attach, save_adapter
    from harutrain.prompt import save_prompt
    from test_s4b_run import _call
    from test_train_run_flow import PodLike, _Codec
    from tiny_haru import LATENT

    monkeypatch.setattr(PodLike, "unscale_latents", lambda self, z: z.float() / 1.5 - 0.1, raising=False)
    monkeypatch.setattr(_Codec, "decode", lambda self, x: x.mean(-1).repeat_interleave(3200, dim=1), raising=False)
    monkeypatch.setitem(sys.modules, "haru", types.SimpleNamespace(load_model=lambda d: PodLike()))
    rng = np.random.default_rng(0)
    lat = {s: rng.standard_normal((80, LATENT)).astype(np.float32) for s in ("speaker_a", "speaker_b")}
    monkeypatch.setattr("haruseq.run.load_call", lambda d: _call())
    monkeypatch.setattr("haruseq.run.latent_stage", lambda c, s3, enc: lat)
    monkeypatch.setattr("haruseq.run.haru_encoder", lambda m: None)
    monkeypatch.setattr("haruseq.run.cards", lambda f: {"speaker_a": "Karte", "speaker_b": "Karte"})
    monkeypatch.setattr("harutrain.run.stretches_for", lambda c, n, cfg: ((0, 24), (24, 36)))
    monkeypatch.setattr("harutrain.run.pick_reference", lambda own, other, dur: (0.0, 0.4))
    monkeypatch.setattr(s4b, "S4B", {**s4b.S4B, "window": 12})
    words = [{"start": 0.2 + 0.6 * i, "end": 0.5 + 0.6 * i, "word": "wort"} for i in range(8)]
    monkeypatch.setattr(s4b, "words_for", lambda c, s3, spk: words)
    from harutrain.run import training_prefix
    prefix = training_prefix(PodLike(), _call(), lat, "speaker_a", "Karte")
    for d in fr.model_dirs(tmp_path / "s4" / "1", tmp_path / "s4b" / "1").values():
        m = PodLike()
        attach(m, r=4, alpha=8)
        save_adapter(m, d)
        save_prompt(prefix, d)
    chk.main(["1", "--calls", str(tmp_path), "--s3", str(tmp_path), "--s4", str(tmp_path / "s4"),
              "--out", str(tmp_path / "s4b"), "--cards", "x"])
    res = json.loads((tmp_path / "s4b" / "1" / "check.json").read_text())
    assert set(res["models"]) == set(chk.MODELS) and res["seeds"] == list(range(8))
    for r in res["models"].values():
        assert r["frames"] == 12 and 0 <= r["seed_share"] <= 1 and "speech_share" in r["level_out_seed0"]
    assert "rms_db" in res["target_level"] and "rms_db" in res["mean_latent_level"]
    for line in capsys.readouterr().out.splitlines():
        json.loads(line)
