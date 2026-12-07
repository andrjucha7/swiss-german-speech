"""S4d end to end on the tiny model with the tiny real-head copy (no pod, no call data):
precheck (C2 numbers, iMF step time), the repeat check against S4c, training M1 and M2
with the iMF loss (C2 at step 0 and after, held-out curve with all five numbers, saves at
the configured steps), the screen, the full job with reused S4c rows, the silence check,
and the evaluation with the iMF term."""
import json
import sys
import types

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")

import harutrain.run as run  # noqa: E402
import harutrain.s4b as s4b  # noqa: E402
import harutrain.s4c as s4c  # noqa: E402
import harutrain.s4d as s4d  # noqa: E402
from harutrain.lora import attach, save_adapter  # noqa: E402
from harutrain.prompt import load_prompt, prompt_sha, save_prompt  # noqa: E402
from haruseq.grid import FRAME_S, FRAME_SAMPLES  # noqa: E402
from test_train_run_flow import PodLike, _Codec  # noqa: E402
from tiny_haru import LATENT, synthetic_dialogue, tiny_meanflow_head  # noqa: E402

N = 80


class PodLikeMF(PodLike):
    def __init__(self):
        super().__init__()
        self.head = tiny_meanflow_head(0)


def _call():
    return types.SimpleNamespace(speech={"speaker_a": [(0.0, 1.0)], "speaker_b": [(1.0, 2.0), (5.0, 6.0)]},
                                 track=lambda spk: np.zeros(24_000 * 400, np.float32))


class Frame:
    def __init__(self, k):
        self.audio = np.full(FRAME_SAMPLES, 0.1 if k % 4 < 2 else 0.0, np.float32)
        self.token, self.seconds = (7 if k % 3 == 0 else 60), 0.05


@pytest.fixture
def pod(monkeypatch, tmp_path):
    rng = np.random.default_rng(0)
    lat = {s: rng.standard_normal((N, LATENT)).astype(np.float32) for s in ("speaker_a", "speaker_b")}
    # words in the training stretch (10-34) and fast words right at the held-out start (40)
    words = [{"start": 1.4 + 0.5 * i, "end": 1.7 + 0.5 * i, "word": "wort"} for i in range(6)]
    words += [{"start": 40 * FRAME_S + 0.01 + 0.13 * i, "end": 40 * FRAME_S + 0.12 + 0.13 * i, "word": "schnell"}
              for i in range(4)]
    call = _call()

    class Session:
        def __init__(self, model, card, ref, cfg):
            self.k = 0
            sess.build_prompt(None, model.codec, None)

        def start(self):
            return Frame(0)

        def step(self, user):
            self.k += 1
            return Frame(self.k)

    sess = types.SimpleNamespace(DuplexConfig=lambda seed=None: types.SimpleNamespace(seed=seed),
                                 DuplexSession=Session, build_prompt=None)
    prompt_mod = types.SimpleNamespace(Prompt=lambda **kw: kw)
    haru = types.SimpleNamespace(load_model=lambda d: PodLikeMF(), session=sess, prompt=prompt_mod)
    monkeypatch.setitem(sys.modules, "haru", haru)
    monkeypatch.setitem(sys.modules, "haru.session", sess)
    monkeypatch.setitem(sys.modules, "haru.prompt", prompt_mod)
    monkeypatch.setattr("haruseq.run.load_call", lambda d: call)
    monkeypatch.setattr("haruseq.run.latent_stage", lambda c, s3, enc: lat)
    monkeypatch.setattr("haruseq.run.haru_encoder", lambda m: None)
    monkeypatch.setattr("haruseq.run.cards", lambda f: {"speaker_a": "Karte", "speaker_b": "Karte"})
    monkeypatch.setattr(run, "stretches_for", lambda c, n, cfg: ((10, 34), (40, 52)))
    monkeypatch.setattr(s4c, "ref_frames", lambda c, n: [(0, 3), (60, 64)])
    monkeypatch.setattr(run, "pick_reference", lambda own, other, dur: (0.0, 0.4))
    monkeypatch.setattr(s4b, "words_for", lambda c, s3, spk: words)
    monkeypatch.setattr(s4d, "S4D", {**s4d.S4D, "max_steps": 4, "saves": [2, 4], "eval_every": 2,
                                     "min_call_window": 5})
    monkeypatch.setattr(s4d, "CONFIG", {**s4d.CONFIG, "window": 12, "r": 4, "alpha": 8})
    monkeypatch.setattr(s4d, "TIMING_STEPS", 2)
    monkeypatch.setattr(s4c, "CLIP_S", 2.0)
    monkeypatch.setattr(s4d, "CLIP_S", 2.0)
    monkeypatch.setattr("harutrain.freerun.CLIP_S", 2.0)
    monkeypatch.setattr(PodLike, "unscale_latents", lambda self, z: z.float() / 1.5 - 0.1, raising=False)
    monkeypatch.setattr(_Codec, "decode", lambda self, x: x.mean(-1).repeat_interleave(3200, dim=1), raising=False)
    for name, value in (("reset_peak_memory_stats", lambda: None), ("max_memory_allocated", lambda: 2**30),
                        ("max_memory_reserved", lambda: 2**30)):
        monkeypatch.setattr(torch.cuda, name, value)
    args = ["1", "--calls", str(tmp_path), "--s3", str(tmp_path), "--s4", str(tmp_path / "s4"),
            "--s4b", str(tmp_path / "s4b"), "--s4c", str(tmp_path / "s4c"), "--out", str(tmp_path / "s4d"),
            "--cards", "x"]
    return types.SimpleNamespace(args=args, root=tmp_path, lat=lat)


def _adapter(d, prefix):
    m = PodLikeMF()
    attach(m, r=4, alpha=8)
    save_adapter(m, d)
    save_prompt(prefix, d)


def _asr(job_dir):
    gen = json.loads((job_dir / "freerun.json").read_text())
    asr = {m: [{"clip": r["clip"], "seed": r["seed"], "p_de": 0.5 + 0.01 * r["clip"], "avg_logprob": -1.0,
                "no_speech": 0.1, "compression_ratio": 1.0, "words_per_min": 20.0} for r in rows]
           for m, rows in gen["models"].items()}
    (job_dir / "freerun_asr.json").write_text(json.dumps(asr))


def _s4c_outputs(pod, prefix):
    """What S4c left on the volume: the screened V2/V3 saves, the S4 adapter, the full test."""
    root = pod.root
    for v, k in s4d.S4C_DIRS.values():
        _adapter(root / "s4c" / "1" / v / f"step{k}", prefix)
    _adapter(root / "s4" / "1" / "run2" / "speaker_a" / "best", prefix)
    a = types.SimpleNamespace(**{k.lstrip("-").replace("-", "_"): v for k, v in
                                 zip(pod.args[1::2], pod.args[2::2])}, recording_id="1",
                              model_dir="/workspace/models/Haru-4B")
    plan = ([("untrained", "untrained", "live")], {"s4_run2_best": root / "s4" / "1" / "run2" / "speaker_a" / "best"},
            (0, 1, 2), False)
    s4c.generate_job(a, root / "s4c" / "1", "full", plan=plan)
    full = {m: {"p_de": p, "text_active_share": t} for m, p, t in
            (("untrained", 0.8, 0.24), ("s4_run2_best", 0.35, 0.09), ("V1", 0.49, 0.08), ("V2", 0.54, 0.15),
             ("V3", 0.1, 0.04), ("call_speaker_a", 0.75, 0.19))}
    (root / "s4c" / "1" / "full" / "summary.json").write_text(json.dumps({"table": full}))


def test_precheck_repeat_train_screen_full_silence(pod, capsys):
    a, root = pod.args, pod.root
    s4d.main([a[0], "precheck", *a[1:]])
    res = json.loads((root / "s4d" / "1" / "results.json").read_text())
    pre = res["precheck"]
    c2 = pre["c2"]
    assert c2["c2_ok"] and c2["leaked_m2_cut"] == 0 and c2["leaked_v3_uncut"] > 0 and c2["held_words"] == 4
    # here the training stretch ends 6 frames before the held-out one, so the cut reaches it
    assert c2["leaked_m1_cut"] == 0 and c2["m1_frames_changed"] > 0
    assert pre["timing"]["imf"]["finite"] and pre["timing"]["fm"]["finite"]
    assert pre["timing"]["estimate"]["cost"] > 0
    assert pre["refs_s"] == [[0.0, round(3 * FRAME_S, 1)], [round(60 * FRAME_S, 1), round(64 * FRAME_S, 1)]]

    from harutrain.run import training_prefix
    prefix = training_prefix(PodLikeMF(), _call(), pod.lat, "speaker_a", "Karte")
    _s4c_outputs(pod, prefix)
    s4d.main([a[0], "repeat", *a[1:]])
    rep = json.loads((root / "s4d" / "1" / "results.json").read_text())["repeat"]
    assert rep["repeats"] and rep["audio_equal"] and rep["rows_equal"]
    old = root / "s4c" / "1" / "full" / "freerun" / "untrained_clip0_seed0.npy"
    x = np.load(old)
    np.save(old, x + 1e-3)
    s4d.main([a[0], "repeat", *a[1:]])
    assert not json.loads((root / "s4d" / "1" / "results.json").read_text())["repeat"]["repeats"]

    s4d.main([a[0], "train", *a[1:]])
    res = json.loads((root / "s4d" / "1" / "results.json").read_text())
    assert set(res["variants"]) == {"M1", "M2"} and set(res["config"]) == {"M1", "M2"}
    assert "precheck" in res and "repeat" in res
    for v in ("M1", "M2"):
        r = res["variants"][v]
        assert r["c4"]["ok"] and r["c4"]["fresh_equals_no_lora"] and r["c4"]["frozen_changed"] == 0
        assert r["layout"] == "chunk1" and r["train"]["steps"] == 4
        assert [e["step"] for e in r["train"]["evals"]] == [2, 4]
        for e in r["train"]["evals"]:
            assert {"text_ce_all", "text_ce_word", "audio_loss", "imf_loss", "live_error"} <= set(e["held"])
        assert {"fm", "audio", "imf_adaptive"} <= set(r["train"]["curve"][0])
        for k in (2, 4):
            assert prompt_sha(load_prompt(root / "s4d" / "1" / v / f"step{k}")) == r["prompt"]["sha"]
    assert res["variants"]["M1"]["lr"] == 1e-5 and res["variants"]["M2"]["lr"] == 5e-5
    assert res["variants"]["M1"]["data"]["frames"] == 24
    assert res["variants"]["M2"]["data"]["frames"] == 80 - 12 - 3 - 4

    s4d.main([a[0], "freerun", "screen", "generate", *a[1:]])
    job = root / "s4d" / "1" / "screen"
    gen = json.loads(job.joinpath("freerun.json").read_text())
    assert set(gen["models"]) == {"M1@2", "M1@4", "M2@2", "M2@4"}
    _asr(job)
    s4d.main([a[0], "freerun", "screen", "summary", *a[1:]])
    assert json.loads(job.joinpath("summary.json").read_text())["picks"] == {"M1": 2, "M2": 2}

    s4d.main([a[0], "freerun", "full", "generate", *a[1:]])
    job = root / "s4d" / "1" / "full"
    gen = json.loads(job.joinpath("freerun.json").read_text())
    assert set(gen["models"]) == {"M1", "M2"} and all(len(r) == 15 for r in gen["models"].values())
    _asr(job)
    s4d.main([a[0], "freerun", "full", "summary", *a[1:]])
    summ = json.loads(job.joinpath("summary.json").read_text())
    assert summ["reused_from_s4c"] == ["V2", "V3", "call_speaker_a", "s4_run2_best", "untrained"]
    assert set(summ["pass_bar"]["passes"]) == {"s4_run2_best", "M1", "M2"} and summ["pass_bar"]["trusted"]

    s4d.main([a[0], "silence", *a[1:]])
    sil = json.loads((root / "s4d" / "1" / "results.json").read_text())["silence"]
    assert list(sil["models"]) == list(s4d.SILENCE_MODELS)
    assert all({"shrink", "seed_var", "seed_share"} <= set(m) for m in sil["models"].values())
    assert set(sil["held_eval"]) == {"untrained", "V2", "V3"}
    assert "imf_loss" in sil["held_eval"]["V2"]

    s4d.main([a[0], "freerun", "full_all", "generate", *a[1:]])
    gen = json.loads((root / "s4d" / "1" / "full_all" / "freerun.json").read_text())
    assert set(gen["models"]) == {"untrained", "s4_run2_best", "V2", "V3", "M1", "M2", "call_speaker_a"}

    for line in capsys.readouterr().out.splitlines():
        json.loads(line)  # numbers only, one JSON line each


def test_voices_compare_each_speech_window_with_both_references(pod, monkeypatch):
    root = pod.root
    out = root / "s4d" / "1"
    (out / "full" / "freerun").mkdir(parents=True)
    old = root / "s4c" / "1" / "full" / "freerun"
    old.mkdir(parents=True)
    (out / "results.json").write_text(json.dumps({"precheck": {"refs_s": [[0.0, 1.0], [2.0, 3.0]]}}))
    gen = {"clips_s": [10.0], "seeds": [0], "models": {"M1": [], "M2": []}}
    (out / "full" / "freerun.json").write_text(json.dumps(gen))
    loud = np.tile(np.r_[np.full(FRAME_SAMPLES * 10, 0.1), np.zeros(FRAME_SAMPLES * 5)], 2).astype(np.float32)
    for m, d in (("M1", out / "full"), ("M2", out / "full"), ("untrained", root / "s4c" / "1" / "full"),
                 ("V2", root / "s4c" / "1" / "full"), ("V3", root / "s4c" / "1" / "full")):
        np.save(d / "freerun" / f"{m}_clip0_seed0.npy", loud * (2.0 if m == "M2" else 1.0))
    track = {"speaker_a": np.full(24_000 * 80, 0.1, np.float32), "speaker_b": np.full(24_000 * 80, 0.2, np.float32)}
    monkeypatch.setattr("haruseq.run.load_call", lambda d: types.SimpleNamespace(track=lambda s: track[s]))
    fake = types.SimpleNamespace(EMBEDDING="pyannote/wespeaker-voxceleb-resnet34-LM",
                                 embed=lambda x, sr: np.array([1.0, 10 * float(np.abs(x).mean())]))
    monkeypatch.setitem(sys.modules, "audio_common.embedding", fake)
    s4d.main([pod.args[0], "voices", *pod.args[1:]])
    v = json.loads((out / "results.json").read_text())["voices"]
    assert v["embedding"] == "pyannote/wespeaker-voxceleb-resnet34-LM"
    assert list(v["models"]) == list(s4d.VOICE_MODELS)
    assert v["models"]["M1"]["windows"] == 2 and v["models"]["M1"]["speaker_b_share"] == 0.0
    assert v["models"]["M2"]["speaker_b_share"] == 1.0  # twice as loud: nearer the louder speaker_b reference
    assert v["models"]["call_speaker_a"]["speaker_b_share"] == 0.0


def test_evaluate_with_imf_adds_the_term_and_keeps_the_rest():
    from harutrain.batch import Example
    from harutrain.train import evaluate

    from haruseq.sequence import build_prefix

    m = PodLikeMF()
    _, mean = synthetic_dialogue(n_conv=12)
    rng = np.random.default_rng(1)
    pre = build_prefix(list(rng.integers(0, 50, 5)), rng.standard_normal((4, LATENT)), 60, 61)
    ex = Example(pre, np.array([60, 61, 7, 8, 60, 60, 61, 9, 60, 60, 60, 60]), mean, mean, (0, 12))
    kind = np.array([0, 1, 2, 2, 0, 0, 1, 2, 0, 0, 0, 0])
    a = evaluate(m, [ex], kind, 0.1, seeds=(0, 1), live=True)
    b = evaluate(m, [ex], kind, 0.1, seeds=(0, 1), live=True, imf=True)
    assert {k: b[k] for k in a} == a and b["imf_loss"] > 0
