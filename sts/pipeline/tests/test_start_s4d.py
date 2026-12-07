"""The S4d pod script: valid bash, digits-only ids, known variants and jobs, outputs under
/workspace/s4d, the pod-only real-head tests, the speaker check needs HF_TOKEN, serving a
screened save behind the login at the live setting."""
import subprocess
from pathlib import Path

SCRIPT = Path(__file__).parents[1] / "start_s4d.sh"


def _run(*args, env=None):
    return subprocess.run(["bash", str(SCRIPT), *args], capture_output=True, text=True,
                          env=env or {"PATH": "/usr/bin:/bin"})


def test_is_valid_bash():
    subprocess.run(["bash", "-n", str(SCRIPT)], check=True)


def test_rejects_non_digit_ids():
    r = _run("train", "../x")
    assert r.returncode == 2 and "digits" in r.stderr


def test_rejects_unknown_variants_and_jobs():
    assert _run("train", "100000001", "V2").returncode == 2
    assert _run("freerun", "100000001", "p1").returncode == 2
    assert _run("voices", "100000001", "screen").returncode == 2
    assert _run("after_repeat", "100000001", "nope").returncode == 2
    assert _run("serve", "100000001", "V2", "600").returncode == 2
    assert _run("serve", "100000001", "M1", "abc").returncode == 2


def test_usage_lists_every_step():
    r = _run("nope")
    assert r.returncode == 2
    for step in ("tests", "precheck", "repeat", "train", "freerun", "silence", "voices", "after_repeat", "serve"):
        assert step in r.stderr


def test_serve_without_the_save_fails():
    r = _run("serve", "100000001", "M1", "300", env={"PATH": "/usr/bin:/bin", "PREVIEW_PASSWORD": "x"})
    assert r.returncode == 1 and "/workspace/s4d/100000001/M1/step300" in r.stderr


def test_voices_need_the_hf_token():
    r = _run("after_repeat", "100000001")
    assert r.returncode == 1 and "HF_TOKEN" in r.stderr


def test_outputs_stay_under_s4d_and_the_login_is_required():
    t = SCRIPT.read_text()
    assert "chmod 700 /workspace/s4d" in t and "harutrain.s4d" in t and "/workspace/s4c" not in t.split("set -euo")[1]
    assert "S4_ADAPTER=$ADAPTER" in t and "S4C_SAMPLER=live" in t and "PREVIEW_PASSWORD" in t
    assert 'echo "$PREVIEW_PASSWORD' not in t and 'echo "$HF_TOKEN' not in t and "set -x" not in t
    assert "peft==0.22.0" in t and "freeze" in t
    assert '"$VENV2/bin/python" -m harutrain.s4d "$ID" freerun "$JOB" asr' in t
    assert "HARU_MODEL_DIR" in t and "test_s4d_imf_haru.py" in t


def test_voices_load_the_pyannote_checkpoints_as_s2():
    """The gated pyannote 3.3.2 checkpoints need torch's old load (as start_s2.sh); the pod
    run failed without it."""
    body = SCRIPT.read_text().split("voices() {", 1)[1].split("\n}", 1)[0]
    assert "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1" in body and "HF_HUB_ENABLE_HF_TRANSFER=0" in body
