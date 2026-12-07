"""The S4c pod script: valid bash, digits-only ids, known variants, jobs and sampler
settings, outputs under /workspace/s4c, the P1 gate before training, serving a
screened save behind the login."""
import subprocess
from pathlib import Path

SCRIPT = Path(__file__).parents[1] / "start_s4c.sh"


def _run(*args, env=None):
    return subprocess.run(["bash", str(SCRIPT), *args], capture_output=True, text=True,
                          env=env or {"PATH": "/usr/bin:/bin"})


def test_is_valid_bash():
    subprocess.run(["bash", "-n", str(SCRIPT)], check=True)


def test_rejects_non_digit_ids():
    r = _run("train", "../x")
    assert r.returncode == 2 and "digits" in r.stderr


def test_rejects_unknown_variants_jobs_and_samplers():
    assert _run("train", "100000001", "V4").returncode == 2
    assert _run("freerun", "100000001", "nope").returncode == 2
    assert _run("serve", "100000001", "V1", "abc").returncode == 2
    assert _run("serve", "100000001", "V1", "150", "g2").returncode == 2


def test_usage_lists_every_step():
    r = _run("nope")
    assert r.returncode == 2
    for step in ("tests", "precheck", "p1", "train", "freerun", "serve", "after_p1"):
        assert step in r.stderr


def test_serve_without_the_save_fails():
    r = _run("serve", "100000001", "V1", "300", env={"PATH": "/usr/bin:/bin", "PREVIEW_PASSWORD": "x"})
    assert r.returncode == 1 and "/workspace/s4c/100000001/V1/step300" in r.stderr


def test_outputs_stay_under_s4c_and_the_login_is_required():
    t = SCRIPT.read_text()
    assert "chmod 700 /workspace/s4c" in t and "harutrain.s4c" in t
    assert "S4_ADAPTER=$ADAPTER" in t and "S4C_SAMPLER=" in t and "PREVIEW_PASSWORD" in t
    assert 'echo "$PREVIEW_PASSWORD' not in t and "set -x" not in t
    assert "peft==0.22.0" in t and "freeze" in t
    assert 'venv-s2/bin/python" -m harutrain.s4c "$ID" freerun "$JOB" asr' in t
    assert "HARU_MODEL_DIR" in t and "test_s4c_sampler_haru.py" in t
    # the P1 gate: training starts only when the S4b-A adapter fails at both P1 settings
    assert "p1_gate" in t
