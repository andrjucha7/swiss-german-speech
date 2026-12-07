"""S4c end to end on the tiny model (no pod, no call data): precheck (C1 numbers,
P2 pick), training V1 and V3 (C4 at step 0 and after, saves with the training
prompt, held-out curve every eval), the screen and the full free-running jobs."""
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
from harutrain.lora import attach, save_adapter  # noqa: E402
from harutrain.prompt import load_prompt, prompt_sha  # noqa: E402
from haruseq.grid import FRAME_SAMPLES  # noqa: E402
from test_train_run_flow import PodLike  # noqa: E402
from tiny_haru import LATENT  # noqa: E402

N = 80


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
    words = [{"start": 1.2 + 1.0 * i, "end": 1.5 + 1.0 * i, "word": "wort"} for i in range(9)]
    call = _call()
    samplers = []

    class Session:
        def __init__(self, model, card, ref, cfg):
            self.k, self.model = 0, model
            sess.build_prompt(None, model.codec, None)

        def start(self):
            return Frame(0)

        def step(self, user):
            self.k += 1
            if self.k == 1:  # what the head samples with in this run
                samplers.append(self.model.head.sample(torch.zeros(1, 32), torch.zeros(1, LATENT), 1.5))
            return Frame(self.k)

    sess = types.SimpleNamespace(DuplexConfig=lambda seed=None: types.SimpleNamespace(seed=seed),
                                 DuplexSession=Session, build_prompt=None)
    prompt_mod = types.SimpleNamespace(Prompt=lambda **kw: kw)
    haru = types.SimpleNamespace(load_model=lambda d: PodLike(), session=sess, prompt=prompt_mod)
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
    monkeypatch.setattr(s4c, "S4C", {**s4c.S4C, "max_steps": 4, "saves": [2, 4], "eval_every": 2, "window": 12,
                                     "r": 4, "alpha": 8, "min_call_window": 5})
    monkeypatch.setattr(s4c, "CLIP_S", 2.0)
    monkeypatch.setattr("harutrain.freerun.CLIP_S", 2.0)
    for name, value in (("reset_peak_memory_stats", lambda: None), ("max_memory_allocated", lambda: 2**30),
                        ("max_memory_reserved", lambda: 2**30)):
        monkeypatch.setattr(torch.cuda, name, value)

    def fake_p2(model, lat_, words_, prefix, held, seeds=s4c.P2_SEEDS):
        loss = {"d9": 0.42, "ontime": 0.41, "chunk1": 0.39, "chunk2": 0.40}
        return {k: {"audio_loss": v, "audio_loss_seeds": [v + 0.001 * s for s in seeds]} for k, v in loss.items()}
    monkeypatch.setattr(s4c, "score_layouts_held", fake_p2)
    args = ["1", "--calls", str(tmp_path), "--s3", str(tmp_path), "--s4", str(tmp_path / "s4"),
            "--s4b", str(tmp_path / "s4b"), "--out", str(tmp_path / "s4c"), "--cards", "x"]
    return types.SimpleNamespace(args=args, root=tmp_path, samplers=samplers, lat=lat)


def _adapter(d, prefix):
    m = PodLike()
    attach(m, r=4, alpha=8)
    save_adapter(m, d)
    from harutrain.prompt import save_prompt
    save_prompt(prefix, d)


def _asr(job_dir):
    gen = json.loads((job_dir / "freerun.json").read_text())
    asr = {m: [{"clip": r["clip"], "seed": r["seed"], "p_de": 0.5 + 0.01 * r["clip"], "avg_logprob": -1.0,
                "no_speech": 0.1, "compression_ratio": 1.0, "words_per_min": 20.0} for r in rows]
           for m, rows in gen["models"].items()}
    (job_dir / "freerun_asr.json").write_text(json.dumps(asr))


def test_precheck_train_screen_full(pod, capsys):
    a, root = pod.args, pod.root
    s4c.main([a[0], "precheck", *a[1:]])
    res = json.loads((root / "s4c" / "1" / "results.json").read_text())
    pre = res["precheck"]
    assert pre["p2_pick"]["winner"] == "chunk1" and pre["c1_ok"]
    assert set(pre["late_words"]) == {"train", "held", "call", "v3_data"}

    s4c.main([a[0], "train", "V1", "V3", *a[1:]])
    res = json.loads((root / "s4c" / "1" / "results.json").read_text())
    assert res["layout"] == "chunk1" and set(res["variants"]) == {"V1", "V3"}
    for v in ("V1", "V3"):
        r = res["variants"][v]
        assert r["c4"]["ok"] and r["c4"]["fresh_equals_no_lora"] and r["c4"]["frozen_changed"] == 0
        assert r["train"]["steps"] == 4 and [e["step"] for e in r["train"]["evals"]] == [2, 4]
        assert all("live_error" in e["held"] for e in r["train"]["evals"])
        assert sorted(int(k) for k in r["saves"]) == [2, 4]
        for k in (2, 4):
            d = root / "s4c" / "1" / v / f"step{k}"
            assert prompt_sha(load_prompt(d)) == r["prompt"]["sha"]
    assert res["variants"]["V1"]["data"]["frames"] == 24
    # V3: the whole call (80 frames) without held-out (40-52) and references (0-3, 60-64)
    assert res["variants"]["V3"]["data"]["frames"] == 80 - 12 - 3 - 4
    assert res["variants"]["V3"]["lr"] == 5e-5 and res["variants"]["V1"]["lr"] == 5e-5

    # screen: every save of the trained variants (V2 not trained here)
    monkeypatch_variants = {k: v for k, v in s4c.VARIANTS.items() if k != "V2"}
    s4c.VARIANTS.clear()
    s4c.VARIANTS.update(monkeypatch_variants)
    try:
        s4c.S4C["saves"] = [2, 4]
        s4c.main([a[0], "freerun", "screen", "generate", *a[1:]])
        job = root / "s4c" / "1" / "screen"
        gen = json.loads(job.joinpath("freerun.json").read_text())
        assert set(gen["models"]) == {"V1@2", "V1@4", "V3@2", "V3@4"}
        assert all(len(r) == 5 for r in gen["models"].values())  # 5 clips x seed 0
        _asr(job)
        s4c.main([a[0], "freerun", "screen", "summary", *a[1:]])
        picks = json.loads(job.joinpath("summary.json").read_text())["picks"]
        assert picks == {"V1": 2, "V3": 2}

        prefix = load_prompt(root / "s4c" / "1" / "V1" / "step2")
        _adapter(root / "s4" / "1" / "run2" / "speaker_a" / "best", prefix)
        s4c.main([a[0], "freerun", "full", "generate", *a[1:]])
        job = root / "s4c" / "1" / "full"
        gen = json.loads(job.joinpath("freerun.json").read_text())
        assert set(gen["models"]) == {"untrained", "s4_run2_best", "V1", "V3", "call_speaker_a"}
        assert all(len(gen["models"][m]) == 15 for m in ("untrained", "V1")) and len(gen["models"]["call_speaker_a"]) == 5
        assert gen["dirs"]["V1"].endswith("V1/step2")
        _asr(job)
        s4c.main([a[0], "freerun", "full", "summary", *a[1:]])
        summ = json.loads(job.joinpath("summary.json").read_text())
        assert set(summ["pass_bar"]["passes"]) == {"s4_run2_best", "V1", "V3"}
    finally:
        s4c.VARIANTS["V2"] = {"lr": 1e-5, "data": "stretch"}
        s4c.S4C["saves"] = [150, 300, 600]
    for line in capsys.readouterr().out.splitlines():
        json.loads(line)  # numbers only, one JSON line each


def test_p1_job_forces_each_sampler_and_restores_it(pod):
    a, root = pod.args, pod.root
    from harutrain.run import training_prefix
    prefix = training_prefix(PodLike(), _call(), pod.lat, "speaker_a", "Karte")
    _adapter(root / "s4b" / "1" / "A" / "best", prefix)
    s4c.main([a[0], "freerun", "p1", "generate", *a[1:]])
    job = root / "s4c" / "1" / "p1"
    gen = json.loads(job.joinpath("freerun.json").read_text())
    assert list(gen["models"]) == ["untrained@g10", "s4b_A@g10", "untrained@s4", "s4b_A@s4"]
    assert gen["runs"]["s4b_A@s4"] == {"model": "s4b_A", "sampler": "s4", "guidance": 1.5, "steps": 4}
    assert all(len(r) == 15 for r in gen["models"].values())
    # the forced setting changes the head output vs the live setting; each run is restored after
    from harutrain.sampler import force_sampler
    head = PodLike().head
    assert "sample" not in vars(head)
    _asr(job)
    s4c.main([a[0], "freerun", "p1", "summary", *a[1:]])
    summ = json.loads(job.joinpath("summary.json").read_text())
    assert set(summ["p1_bar"]) == {"g10", "s4", "stop"} and "better_setting" in summ
    del force_sampler
