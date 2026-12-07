"""S4b C5/C6, the pure parts of the free-running test: clip layout, the summary over
15 runs per model, and the pass bar with its trust check (numbers only)."""
import pytest

from harutrain import freerun as fr


def test_five_clips_of_60_s_cover_the_held_out_stretch():
    assert fr.CLIP_S == 60.0 and fr.SEEDS == (0, 1, 2)
    assert fr.clip_starts(2248.4) == pytest.approx([2248.4, 2308.4, 2368.4, 2428.4, 2488.4])
    assert fr.MODELS == ("untrained", "s4_run2_best", "A", "B", "C")


def _run(p_de, text, **kw):
    row = {"p_de": p_de, "avg_logprob": -0.5, "no_speech": 0.1, "compression_ratio": 1.1, "words_per_min": 30.0,
           "text_active_share": text, "model_active_share": 0.2, "overlap_share": 0.1,
           "interruptions": 2, "stopped_within_1s": 1, "stop_times": [0.4, 1.6], "frame_s": [0.1, 0.12]}
    row.update(kw)
    return row


def test_summary_means_over_runs_and_pools_events():
    runs = [_run(0.8, 0.10), _run(0.6, 0.20, stop_times=[0.2, None], interruptions=2, stopped_within_1s=1,
                                  overlap_share=None)]
    s = fr.summarize(runs)
    assert s["runs"] == 2
    assert s["p_de"] == pytest.approx(0.7) and s["text_active_share"] == pytest.approx(0.15)
    assert s["overlap_share"] == pytest.approx(0.1)          # runs without user speech are skipped
    assert s["interruptions"] == 4 and s["stopped_within_1s"] == 2 and s["never_stopped"] == 1
    assert s["median_stop_s"] == pytest.approx(0.4)
    assert s["frame_ms_mean"] == pytest.approx(110.0) and s["frame_ms_p95"] == pytest.approx(120.0)
    assert s["p_de_runs"] == [0.8, 0.6]


def _table(**p):
    base = {"untrained": (0.60, 0.13), "s4_run2_best": (0.30, 0.07), "A": (0.58, 0.14), "B": (0.50, 0.15),
            "C": (0.62, 0.12)}
    base.update(p)
    return {m: {"p_de": d, "text_active_share": t} for m, (d, t) in base.items()}


def test_pass_bar_90_percent_german_and_text_share_at_least_untrained():
    bar = fr.pass_bar(_table())
    assert bar["thresholds"] == {"p_de": pytest.approx(0.54), "text_active_share": 0.13}
    assert bar["passes"] == {"s4_run2_best": False, "A": True, "B": False, "C": False}
    assert bar["trusted"] and bar["winner"] == "A"


def test_pass_bar_picks_the_highest_german_probability_among_passing_variants():
    bar = fr.pass_bar(_table(B=(0.59, 0.20)))
    assert bar["passes"]["A"] and bar["passes"]["B"] and bar["winner"] == "B"


def test_pass_bar_is_not_trusted_when_the_s4_adapter_passes():
    bar = fr.pass_bar(_table(s4_run2_best=(0.60, 0.13)))
    assert not bar["trusted"] and bar["winner"] is None and bar["ask_founder"] == "s4 adapter passes"


def test_pass_bar_without_a_passing_variant_asks_the_founder():
    bar = fr.pass_bar(_table(A=(0.2, 0.2), B=(0.6, 0.1), C=(0.1, 0.01)))
    assert bar["trusted"] and bar["winner"] is None and bar["ask_founder"] == "no variant passes"


def test_pass_bar_edges_count_as_pass():
    bar = fr.pass_bar(_table(A=(0.54, 0.13)))
    assert bar["passes"]["A"]


def test_run_row_keeps_stop_times_next_to_the_s4_turn_metrics():
    import numpy as np

    from haruseq.grid import FRAME_SAMPLES

    loud = np.full(FRAME_SAMPLES, 0.1, np.float32)
    quiet = np.zeros(FRAME_SAMPLES, np.float32)
    audio = np.concatenate([loud] * 6 + [quiet] * 4)       # the model speaks frames 0-5
    user_on = [False] * 3 + [True] * 7                     # speaker_b starts at frame 3
    row = fr._run_row(audio, [5] * 10, user_on, {0, 1}, seconds=[0.1] * 9)
    assert row["interruptions"] == 1 and row["stop_times"] == [pytest.approx(3 * 0.1333, abs=1e-3)]
    assert row["text_active_share"] == 1.0 and len(row["frame_s"]) == 9


def test_model_dirs_are_the_best_checkpoints(tmp_path):
    from pathlib import Path

    d = fr.model_dirs(Path("/workspace/s4/1"), Path("/workspace/s4b/1"))
    assert d["s4_run2_best"] == Path("/workspace/s4/1/run2/speaker_a/best")
    assert d["C"] == Path("/workspace/s4b/1/C/best") and set(d) == {"s4_run2_best", "A", "B", "C"}


def test_generate_and_summary_run_on_the_tiny_model(tmp_path, monkeypatch, capsys):
    import json
    import sys
    import types

    import numpy as np
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")

    import harutrain.s4b as s4b
    from harutrain.lora import attach, save_adapter
    from harutrain.prompt import save_prompt
    from haruseq.grid import FRAME_SAMPLES
    from test_s4b_run import _call
    from test_train_run_flow import PodLike
    from tiny_haru import LATENT

    class Frame:
        def __init__(self, k):
            self.audio = np.full(FRAME_SAMPLES, 0.1 if k % 4 < 2 else 0.0, np.float32)
            self.token, self.seconds = (7 if k % 3 == 0 else 60), 0.05

    class Session:
        def __init__(self, model, card, ref, cfg):
            self.k = 0
            sess.build_prompt(None, model.codec, None)  # the patched prompt is used

        def start(self):
            return Frame(0)

        def step(self, user):
            self.k += 1
            return Frame(self.k)

    sess = types.SimpleNamespace(DuplexConfig=lambda seed=None: types.SimpleNamespace(seed=seed),
                                 DuplexSession=Session, build_prompt=None)
    prompt_mod = types.SimpleNamespace(Prompt=lambda **kw: kw)
    haru = types.SimpleNamespace(load_model=lambda d: PodLike(), session=sess, prompt=prompt_mod)
    monkeypatch.setitem(sys.modules, "haru", haru)
    monkeypatch.setitem(sys.modules, "haru.session", sess)
    monkeypatch.setitem(sys.modules, "haru.prompt", prompt_mod)
    rng = np.random.default_rng(0)
    lat = {s: rng.standard_normal((5000, LATENT)).astype(np.float32) for s in ("speaker_a", "speaker_b")}
    call = _call()
    call.track = lambda spk: np.zeros(24_000 * 600, np.float32)
    call.speech = {"speaker_a": [(10.0, 20.0)], "speaker_b": [(305.0, 320.0), (400.0, 410.0)]}
    monkeypatch.setattr("haruseq.run.load_call", lambda d: call)
    monkeypatch.setattr("haruseq.run.latent_stage", lambda c, s3, enc: lat)
    monkeypatch.setattr("haruseq.run.haru_encoder", lambda m: None)
    monkeypatch.setattr("harutrain.run.stretches_for", lambda c, n, cfg: ((0, 2250), (2250, 4500)))
    words = [{"start": 300.0 + i, "end": 300.4 + i, "word": "wort"} for i in range(30)]
    monkeypatch.setattr(s4b, "words_for", lambda c, s3, spk: words)
    from haruseq.sequence import build_prefix
    prefix = build_prefix([1, 2], np.zeros((3, LATENT), np.float32), 60, 61)
    dirs = fr.model_dirs(tmp_path / "s4" / "1", tmp_path / "s4b" / "1")
    for d in dirs.values():
        m = PodLike()
        attach(m, r=4, alpha=8)
        save_adapter(m, d)
        save_prompt(prefix, d)
    args = ["1", "--calls", str(tmp_path), "--s3", str(tmp_path), "--s4", str(tmp_path / "s4"),
            "--out", str(tmp_path / "s4b")]
    fr.main([args[0], "generate", *args[1:]])
    gen = json.loads((tmp_path / "s4b" / "1" / "freerun.json").read_text())
    assert set(gen["models"]) == {*fr.MODELS, fr.REAL}
    assert all(len(gen["models"][m]) == 15 for m in fr.MODELS) and len(gen["models"][fr.REAL]) == 5
    assert len(list((tmp_path / "s4b" / "1" / "freerun").glob("*.npy"))) == 75
    asr = {m: [{"clip": r["clip"], "seed": r["seed"], "p_de": 0.5, "avg_logprob": -1.0, "no_speech": 0.1,
                "compression_ratio": 1.0, "words_per_min": 20.0} for r in rows] for m, rows in gen["models"].items()}
    (tmp_path / "s4b" / "1" / "freerun_asr.json").write_text(json.dumps(asr))
    fr.main([args[0], "summary", *args[1:]])
    summ = json.loads((tmp_path / "s4b" / "1" / "freerun_summary.json").read_text())
    assert summ["table"]["A"]["runs"] == 15 and summ["table"][fr.REAL]["text_active_share"] > 0
    assert summ["table"]["A"]["frame_ms_mean"] == pytest.approx(50.0)
    for line in capsys.readouterr().out.splitlines():
        json.loads(line)
