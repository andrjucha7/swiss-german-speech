"""The S4b pod script: valid bash, digits-only ids, known variants, outputs under
/workspace/s4b, serving the winner's best checkpoint behind the login."""
import subprocess
from pathlib import Path

SCRIPT = Path(__file__).parents[1] / "start_s4b.sh"


def _run(*args, env=None):
    return subprocess.run(["bash", str(SCRIPT), *args], capture_output=True, text=True,
                          env=env or {"PATH": "/usr/bin:/bin"})


def test_is_valid_bash():
    subprocess.run(["bash", "-n", str(SCRIPT)], check=True)


def test_rejects_non_digit_ids():
    r = _run("train", "../x")
    assert r.returncode == 2 and "digits" in r.stderr


def test_rejects_unknown_variants():
    assert _run("train", "100000001", "D").returncode == 2
    assert _run("serve", "100000001", "a").returncode == 2


def test_usage_lists_every_step():
    r = _run("nope")
    assert r.returncode == 2
    for step in ("tests", "precheck", "train", "freerun", "serve"):
        assert step in r.stderr


def test_serve_without_an_s4b_adapter_fails():
    r = _run("serve", "100000001", "A", env={"PATH": "/usr/bin:/bin", "PREVIEW_PASSWORD": "x"})
    assert r.returncode == 1 and "/workspace/s4b/100000001/A/best" in r.stderr


def test_outputs_stay_under_s4b_and_the_login_is_required():
    t = SCRIPT.read_text()
    assert "/workspace/s4b" in t and "chmod 700 /workspace/s4b" in t
    assert "harutrain.s4b" in t and "harutrain.freerun" in t
    assert "S4_ADAPTER=$ADAPTER" in t and "PREVIEW_PASSWORD" in t
    assert 'echo "$PREVIEW_PASSWORD' not in t and "set -x" not in t
    assert "peft==0.22.0" in t and "freeze" in t
    assert "venv-s2/bin/python\" -m harutrain.freerun \"$2\" asr" in t
    assert "HARU_MODEL_DIR" in t and "test_s4b_live_haru.py" in t
