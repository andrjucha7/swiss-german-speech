import re
import subprocess
from pathlib import Path

SCRIPT = Path(__file__).parents[1] / "start_haru.sh"


def text():
    return SCRIPT.read_text()


def test_is_valid_bash():
    subprocess.run(["bash", "-n", str(SCRIPT)], check=True)


def test_pins_haru_and_downloads_into_the_volume():
    t = text()
    assert "7fe6b76" in t
    assert "/workspace/models/Haru-4B" in t
    assert "higurashi-ai/Haru-4B" in t


def test_skips_work_already_on_the_volume():
    t = text()
    # each expensive step is guarded by a check
    for step in ("clone", "install", "download"):
        assert re.search(rf"skip {step}", t), step


def test_serves_through_the_timing_launcher_and_logs_to_volume():
    t = text()
    assert "python -m haru_s1.serve" in t
    assert "PORT=8998" in t and "--port $PORT" in t and "--host 0.0.0.0" in t and "--language de" in t
    assert "/workspace/logs" in t
    assert "-$PORT.proxy.runpod.net" in t


def test_installs_the_german_cards():
    assert "python -m haru_s1.cards" in text()


def test_no_secret_values_in_the_script():
    t = text()
    assert not re.search(r"hf_[A-Za-z0-9]{20,}", t)
    assert not re.search(r"rpa_[A-Za-z0-9]{20,}", t)
