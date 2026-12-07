"""S4b run on the tiny model (no pod, no call data): variant configs, C1 numbers,
C3 at step 0, C4 checkpoint choice by the held-out live-setting error, best and
last kept with the training prompt, frozen parts bit-identical."""
import json
import types

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")

import harutrain.run as run  # noqa: E402
import harutrain.s4b as s4b  # noqa: E402
from harutrain.prompt import load_prompt, prompt_sha  # noqa: E402
from haruseq.grid import WORD_KIND  # noqa: E402
from test_train_run_flow import PodLike  # noqa: E402
from tiny_haru import LATENT  # noqa: E402


def test_variants_change_only_their_fix():
    a, b, c = (s4b.variant_config(v) for v in "ABC")
    assert (a["layout"], a["live_weight"]) == ("ontime", 0.0)
    assert (b["layout"], b["live_weight"]) == ("d9", 1.0)
    assert (c["layout"], c["live_weight"]) == ("ontime", 1.0)
    for cfg in (a, b, c):
        assert cfg["max_steps"] == 300 and cfg["select"] == "held live_error" and cfg["patience"] == 3
        assert cfg["eval_every"] == 50 and cfg["eval_seeds"] == [0, 1, 2]
        assert cfg["live_guidance"] == 1.5


def test_variant_b_with_the_term_off_is_s4_run_2():
    b = s4b.variant_config("B", live_weight=0.0)
    same = {k for k in run.CONFIG if k not in ("max_steps", "select", "merge_tol")}
    assert {k: b[k] for k in same} == {k: run.CONFIG[k] for k in same}
    assert b["layout"] == "d9" and run.CONFIG["variant"] == "lead1" and b["live_weight"] == 0.0
    assert run.CONFIG["max_steps"] == 500 and run.CONFIG["select"] == "held audio_loss"  # S4 untouched


def test_grid_for_layouts():
    from haruseq.grid import FRAME_S, Word, text_grid

    f = FRAME_S
    words = [Word(10 * f, 11 * f, [3, 4, 5, 6])]
    d9, _ = s4b.grid_for("d9", words, 20, 0, 1)
    assert (d9 == text_grid(words, 20, 1, "before", 0, 1)[0]).all()
    a, kind = s4b.grid_for("ontime", words, 20, 0, 1)
    assert np.flatnonzero(kind == WORD_KIND).tolist() == [7, 8, 9, 10]
    with pytest.raises(ValueError):
        s4b.grid_for("lead2", words, 20, 0, 1)


def test_late_word_numbers_for_both_layouts():
    from haruseq.grid import FRAME_S, Word

    f = FRAME_S
    words = [Word(10 * f, 11 * f, [3, 4, 5, 6]), Word(30 * f, 31 * f, [7])]
    out = s4b.late_words(words, 40, (0, 40))
    assert out["d9"]["after_onset"] == 2 and out["ontime"]["after_onset"] == 0
    assert out["ontime"]["after_end"] == 0 and out["shift"]["moved"] == 4
    assert out["c1_ok"] is True
    json.dumps(out)


def test_c1_check_thresholds():
    assert s4b.c1_ok({"after_end": 0, "after_onset_share": 0.05})
    assert not s4b.c1_ok({"after_end": 1, "after_onset_share": 0.0})
    assert not s4b.c1_ok({"after_end": 0, "after_onset_share": 0.051})


@pytest.fixture
def pod(monkeypatch):
    monkeypatch.setattr(run, "pick_reference", lambda own, other, dur: (0.0, 0.4))
    words = [{"start": 0.2 + 0.25 * i, "end": 0.4 + 0.25 * i, "word": "wort"} for i in range(16)]
    monkeypatch.setattr(s4b, "words_for", lambda call, s3, spk: words)
    for name, value in (("reset_peak_memory_stats", lambda: None), ("max_memory_allocated", lambda: 2**30),
                        ("max_memory_reserved", lambda: 2**30)):
        monkeypatch.setattr(torch.cuda, name, value)


def _call():
    return types.SimpleNamespace(speech={"speaker_a": [(0.0, 1.0)], "speaker_b": [(1.0, 2.0)]},
                                 track=lambda spk: np.zeros(24_000 * 6, np.float32))


@pytest.mark.parametrize("variant", ["A", "B", "C"])
def test_variant_keeps_best_by_live_error_and_last_with_the_prompt(pod, tmp_path, variant):
    rng = np.random.default_rng(0)
    lat = {s: rng.standard_normal((40, LATENT)).astype(np.float32) for s in ("speaker_a", "speaker_b")}
    cfg = s4b.variant_config(variant, window=12, max_steps=8, eval_every=2, lr=1e-2, r=4, alpha=8)
    s4_step0 = {"train": {"text_ce_all": 1.0, "text_ce_word": 1.0, "audio_loss": 1.0},
                "held": {"text_ce_all": 1.0, "text_ce_word": 1.0, "audio_loss": 1.0}}
    res = s4b.train_variant(PodLike(), _call(), tmp_path, lat, "speaker_a", "Karte", ((0, 24), (24, 36)), cfg,
                            tmp_path / "out", variant, s4_step0)
    json.dumps(res)
    for d in ("best", "last"):
        folder = tmp_path / "out" / variant / d
        assert {"adapter.safetensors", "adapter_config.json", "prompt.npz"} <= {p.name for p in folder.iterdir()}
        assert prompt_sha(load_prompt(folder)) == res["prompt"]["sha"]
    evals = res["train"]["evals"]
    assert all("live_error" in e["held"] and "audio_loss" in e["held"] for e in evals)
    best = min(evals, key=lambda e: (e["held"]["live_error"], e["step"]))
    assert res["best_step"] == best["step"]
    assert res["after"]["held"]["live_error"] == pytest.approx(best["held"]["live_error"], rel=1e-6)
    assert res["c3"]["fresh_equals_no_lora"] and res["c3"]["frozen_ok"] and res["c3"]["only_lora"]
    assert res["c3"]["frozen_changed"] == 0
    if variant == "B":
        assert set(res["c3"]["vs_s4_step0"]["train"]["rel_diff"]) == {"text_ce_all", "text_ce_word", "audio_loss"}
    else:
        assert res["c3"]["vs_s4_step0"] is None
    assert all(("live" in r) == (cfg["live_weight"] > 0) for r in res["train"]["curve"])


def test_variant_b_step0_equals_s4_step0_on_the_d9_layout(pod, tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    lat = {s: rng.standard_normal((40, LATENT)).astype(np.float32) for s in ("speaker_a", "speaker_b")}
    stretches = ((0, 24), (24, 36))
    one = {"text_ce_all": 1.0, "text_ce_word": 1.0, "audio_loss": 1.0}
    # S4's own code path on the same data gives the step-0 numbers
    monkeypatch.setattr(run, "words_for", s4b.words_for)
    monkeypatch.setattr(run, "score_direction", lambda *a, **k: {"lead1": dict(one)})
    s4cfg = dict(run.CONFIG, window=12, max_steps=2, eval_every=2, lr=1e-2, r=4, alpha=8)
    s4res, _ = run.direction(PodLike(), _call(), tmp_path, lat, "speaker_a", "Karte", stretches, s4cfg,
                             {"lead1": {"speaker_a": one}}, tmp_path / "s4")
    cfg = s4b.variant_config("B", window=12, max_steps=2, eval_every=2, lr=1e-2, r=4, alpha=8)
    res = s4b.train_variant(PodLike(), _call(), tmp_path, lat, "speaker_a", "Karte", stretches, cfg,
                            tmp_path / "out", "B", s4res["before"])
    for part in ("train", "held"):
        assert res["c3"]["vs_s4_step0"][part]["ok"]
        assert all(v == 0 for v in res["c3"]["vs_s4_step0"][part]["rel_diff"].values())


def _fake_pod(monkeypatch, tmp_path):
    """A fake ``haru`` module and call for ``s4b.main`` on the tiny model."""
    import sys

    rng = np.random.default_rng(0)
    lat = {s: rng.standard_normal((80, LATENT)).astype(np.float32) for s in ("speaker_a", "speaker_b")}
    monkeypatch.setitem(sys.modules, "haru", types.SimpleNamespace(load_model=lambda d: PodLike()))
    monkeypatch.setattr(s4b, "load_call", lambda d: _call())
    monkeypatch.setattr(s4b, "latent_stage", lambda call, s3, enc: lat)
    monkeypatch.setattr(s4b, "haru_encoder", lambda m: None)
    monkeypatch.setattr(s4b, "stretches_for", lambda call, n, cfg: ((0, 24), (24, 36)))
    monkeypatch.setattr("haruseq.run.cards", lambda f: {"speaker_a": "Karte", "speaker_b": "Karte"})
    monkeypatch.setattr(s4b, "score_layouts", lambda *a, **k: {"d9": {}, "ontime": {}})
    small = dict(window=12, max_steps=4, eval_every=2, lr=1e-2, r=4, alpha=8)
    monkeypatch.setattr(s4b, "S4B", {**s4b.S4B, **small})
    # an S4 run-2 best adapter and results, as on the volume
    s4 = tmp_path / "s4" / "1" / "run2"
    m = PodLike()
    from harutrain.lora import attach, save_adapter
    attach(m, r=4, alpha=8)
    save_adapter(m, s4 / "speaker_a" / "best")
    one = {"text_ce_all": 1.0, "text_ce_word": 1.0, "audio_loss": 1.0}
    prefix = run.training_prefix(PodLike(), _call(), lat, "speaker_a", "Karte")
    (s4 / "results.json").write_text(json.dumps({"directions": {"speaker_a": {
        "before": {"train": one, "held": one}, "prompt": {"sha": prompt_sha(prefix)}}}}))
    return ["1", "--calls", str(tmp_path), "--s3", str(tmp_path), "--s4", str(tmp_path / "s4"),
            "--out", str(tmp_path / "s4b"), "--cards", "x"]


def test_main_precheck_then_train_writes_numbers_only(pod, tmp_path, monkeypatch, capsys):
    args = _fake_pod(monkeypatch, tmp_path)
    s4b.main([args[0], "precheck", *args[1:]])
    s4b.main([args[0], "train", "A", "B", *args[1:]])
    res = json.loads((tmp_path / "s4b" / "1" / "results.json").read_text())
    pre = res["precheck"]
    assert pre["prompt"]["equals_s4_run2"] and pre["live_setting_held"]["zeroed_equals_untrained"]
    assert {"untrained", "s4_run2_best"} <= set(pre["live_setting_held"])
    assert set(pre["late_words"]) == {"train", "held", "call"}
    assert set(res["variants"]) == {"A", "B"}
    b = res["variants"]["B"]["c3"]
    assert b["frozen_ok"] and b["fresh_equals_no_lora"] and set(b["vs_s4_step0"]) == {"train", "held"}
    assert not b["ok"]  # the fake S4 numbers (all 1.0) are not the step-0 numbers
    assert (tmp_path / "s4b" / "1" / "A" / "best" / "adapter.safetensors").exists()
    for line in capsys.readouterr().out.splitlines():
        json.loads(line)  # every stdout line is a JSON line of numbers
