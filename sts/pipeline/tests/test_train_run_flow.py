"""S4 run 2, whole flow of one direction on the tiny model (no pod, no call data):
held-out early stopping, best and last checkpoints with the training prompt,
C2/C4 on the best checkpoint, and the merged-adapter check."""
import json
import types

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")

from torch import nn  # noqa: E402

import harutrain.run as run  # noqa: E402
from harutrain.lora import load_adapter  # noqa: E402
from harutrain.prompt import load_prompt, prompt_sha  # noqa: E402
from tiny_haru import LATENT, TinyHaru  # noqa: E402


class _Codec(nn.Linear):
    config = types.SimpleNamespace(latent_std=0.1)

    def __init__(self):
        super().__init__(4, LATENT)

    @property
    def device(self):
        return self.weight.device

    def encode(self, x):
        return torch.zeros(1, max(1, len(x) // 3200), LATENT)

    def sample(self, z, g):
        return z + torch.randn(z.shape, generator=g)


class _Tok:
    def encode(self, text, add_special_tokens=False):
        return types.SimpleNamespace(ids=[ord(c) % 50 for c in text[:6]])


class PodLike(TinyHaru):
    def __init__(self):
        super().__init__(seed=0)
        self.codec = _Codec()
        self.tokenizer = _Tok()


@pytest.fixture
def pod(monkeypatch):
    monkeypatch.setattr(run, "pick_reference", lambda own, other, dur: (0.0, 0.4))
    words = [{"start": 0.2 + 0.6 * i, "end": 0.5 + 0.6 * i, "word": "wort"} for i in range(8)]
    monkeypatch.setattr(run, "words_for", lambda call, s3, spk: words)
    monkeypatch.setattr(run, "score_direction", lambda *a, **k: {"lead1": dict(S3)})
    for name, value in (("reset_peak_memory_stats", lambda: None), ("max_memory_allocated", lambda: 2**30),
                        ("max_memory_reserved", lambda: 2**30)):
        monkeypatch.setattr(torch.cuda, name, value)


S3 = {"text_ce_all": 1.0, "text_ce_word": 1.0, "audio_loss": 1.0}


def test_direction_keeps_best_and_last_with_the_training_prompt(pod, tmp_path):
    rng = np.random.default_rng(0)
    lat = {s: rng.standard_normal((40, LATENT)).astype(np.float32) for s in ("speaker_a", "speaker_b")}
    call = types.SimpleNamespace(speech={"speaker_a": [(0.0, 1.0)], "speaker_b": [(1.0, 2.0)]},
                                 track=lambda spk: np.zeros(24_000 * 6, np.float32))
    cfg = dict(run.CONFIG, window=12, max_steps=8, eval_every=2, lr=1e-2, r=4, alpha=8)
    model = PodLike()
    res, held_eval = run.direction(model, call, tmp_path, lat, "speaker_a", "Karte", ((0, 24), (24, 36)), cfg,
                                   {"lead1": {"speaker_a": S3}}, tmp_path / "run2")
    json.dumps(res)  # numbers only, serialisable
    for d in ("best", "last"):
        folder = tmp_path / "run2" / "speaker_a" / d
        assert {"adapter.safetensors", "adapter_config.json", "prompt.npz"} <= {p.name for p in folder.iterdir()}
        assert prompt_sha(load_prompt(folder)) == res["prompt"]["sha"]
    evals = res["train"]["evals"]
    assert [e["step"] for e in evals][:2] == [2, 4] and all({"train", "held"} <= e.keys() for e in evals)
    best = min(evals, key=lambda e: (e["held"]["audio_loss"], e["step"]))
    assert res["best_step"] == best["step"] and res["train"]["stopped"] in ("patience", "max_steps")
    assert res["after"]["held"]["audio_loss"] == pytest.approx(best["held"]["audio_loss"], rel=1e-6)
    assert res["c2_ok"] and res["c1"]["ok"] and res["c1_fresh_equals_no_lora"]
    assert res["beats_base"] == (best["held"]["audio_loss"] < res["before"]["held"]["audio_loss"])

    merged = run.merged_check(PodLike, tmp_path / "run2" / "speaker_a" / "best", held_eval, res["after"]["held"])
    assert merged["ok"], merged["rel_diff"]
    unmerged = PodLike()
    load_adapter(unmerged, tmp_path / "run2" / "speaker_a" / "best", merge=False)
    assert held_eval(unmerged) == res["after"]["held"]


def test_server_check_scores_the_saved_adapter_like_training(pod, tmp_path):
    rng = np.random.default_rng(0)
    lat = {s: rng.standard_normal((40, LATENT)).astype(np.float32) for s in ("speaker_a", "speaker_b")}
    call = types.SimpleNamespace(speech={"speaker_a": [(0.0, 1.0)], "speaker_b": [(1.0, 2.0)]},
                                 track=lambda spk: np.zeros(24_000 * 6, np.float32))
    cfg = dict(run.CONFIG, window=12, max_steps=6, eval_every=2, lr=1e-2, r=4, alpha=8)
    stretches = ((0, 24), (24, 36))
    res, _ = run.direction(PodLike(), call, tmp_path, lat, "speaker_a", "Karte", stretches, cfg,
                           {"lead1": {"speaker_a": S3}}, tmp_path / "run2")
    check = run.server_check(PodLike, call, tmp_path, lat, "speaker_a", stretches, cfg, tmp_path / "run2", res)
    assert check["prompt_sha_ok"]
    assert check["unmerged"]["ok"] and check["unmerged"]["rel_diff"]["audio_loss"] == pytest.approx(0, abs=1e-6)
    assert set(check["merged"]) >= {"ok", "rel_diff", "merged"}


def test_direction_without_any_held_out_evaluation_fails_clearly(pod, tmp_path):
    # max_steps below eval_every: no checkpoint is ever selected, so there is no best to restore
    rng = np.random.default_rng(0)
    lat = {s: rng.standard_normal((40, LATENT)).astype(np.float32) for s in ("speaker_a", "speaker_b")}
    call = types.SimpleNamespace(speech={"speaker_a": [(0.0, 1.0)], "speaker_b": [(1.0, 2.0)]},
                                 track=lambda spk: np.zeros(24_000 * 6, np.float32))
    cfg = dict(run.CONFIG, window=12, max_steps=1, eval_every=2, lr=1e-2, r=4, alpha=8)
    with pytest.raises(RuntimeError, match="no held-out evaluation"):
        run.direction(PodLike(), call, tmp_path, lat, "speaker_a", "Karte", ((0, 24), (24, 36)), cfg,
                      {"lead1": {"speaker_a": S3}}, tmp_path / "run2")
