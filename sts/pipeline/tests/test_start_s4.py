"""The S4 pod script: valid bash, digits-only ids, adapter + login for serving."""
import subprocess
from pathlib import Path

SCRIPT = Path(__file__).parents[1] / "start_s4.sh"


def test_is_valid_bash():
    subprocess.run(["bash", "-n", str(SCRIPT)], check=True)


def test_rejects_non_digit_ids():
    r = subprocess.run(["bash", str(SCRIPT), "train", "../x"], capture_output=True, text=True)
    assert r.returncode == 2 and "digits" in r.stderr


def test_serve_needs_a_known_speaker():
    r = subprocess.run(["bash", str(SCRIPT), "serve", "100000001", "bob"], capture_output=True, text=True)
    assert r.returncode == 2


def test_pins_peft_without_moving_torch_and_serves_with_adapter_and_login():
    t = SCRIPT.read_text()
    assert "peft==0.22.0" in t and "freeze" in t  # installed versions become constraints
    assert "S4_ADAPTER=" in t and "PREVIEW_PASSWORD" in t
    assert "echo \"$PREVIEW_PASSWORD" not in t and "set -x" not in t
    assert "/workspace/s4" in t and "harutrain.run" in t


def test_run2_trains_into_its_own_folder_and_serves_the_best_checkpoint_with_its_prompt():
    t = SCRIPT.read_text()
    assert 'RUN=${S4_RUN:-run2}' in t and '--run "$RUN"' in t
    assert 'ADAPTER=/workspace/s4/$2/$RUN/$3/best' in t
    assert '"$ADAPTER/prompt.npz"' in t


def test_serve_without_a_run2_adapter_fails(tmp_path):
    r = subprocess.run(["bash", str(SCRIPT), "serve", "100000001", "speaker_a"], capture_output=True, text=True,
                       env={"PATH": "/usr/bin:/bin", "PREVIEW_PASSWORD": "x"})
    assert r.returncode == 1 and "run2/speaker_a/best" in r.stderr


def test_check_scores_the_best_checkpoints_as_the_server_loads_them():
    t = SCRIPT.read_text()
    assert "check)" in t and '--run "$RUN" --check' in t


def test_serve_names_the_base_control():
    t = SCRIPT.read_text()
    assert 'S4_BASE:-' in t and "no adapter" in t


def test_diag_generates_with_haru_then_scores_with_the_s3_whisper():
    t = SCRIPT.read_text()
    assert "diag)" in t and "-m harutrain.diag " in t and "venv-s2/bin/python\" -m harutrain.diag_asr" in t
    assert "$S1_DIR" in t.split("diag)")[1].split(";;")[0]  # the server's prompt patch is imported


def test_diagtests_runs_the_founder_tests_with_haru():
    t = SCRIPT.read_text()
    assert "diagtests)" in t and "-m harutrain.diag_tests " in t


def test_every_command_has_its_log_folder():
    # check, diag and diagtests tee into $LOGS too; on a fresh volume a missing folder aborts them
    t = SCRIPT.read_text()
    for cmd in ("train)", "check)", "diag)", "diagtests)"):
        branch = t.split(f"\n  {cmd}\n")[1].split(";;")[0]
        assert 'mkdir -p "$LOGS"' in branch and "tee" in branch, cmd
