#!/usr/bin/env bash
# S3 on the RunPod pod, never on the Mac. Uses the two environments already on
# the volume: /workspace/venv-s2 (ASR, from S2) and /workspace/venv (Haru, S1).
# Installs only what is missing, without pulling another torch.
#
#   bash /workspace/s2/start_s3.sh tests          # C2 + scorer-vs-session (synthetic audio)
#   bash /workspace/s2/start_s3.sh asr   <id>     # words per speaker (cached)
#   bash /workspace/s2/start_s3.sh score <id>     # latents (cached) + 4 variants + 2 controls, x 2 dirs x 5 seeds
#
# Output: /workspace/s3/<id>/ (mode 700). stdout and the logs hold numbers only.
# Needs HF_TOKEN from a RunPod account secret only for a first download of the
# ASR models; this script never prints it.
set -euo pipefail

CODE=${S3_CODE:-/workspace/s2}
LOGS=/workspace/logs
export HF_HOME=/workspace/.cache/huggingface
export HF_HUB_ENABLE_HF_TRANSFER=0
export PYTHONPATH=$CODE${PYTHONPATH:+:$PYTHONPATH}
export PYTHONDONTWRITEBYTECODE=1
export TRANSFORMERS_VERBOSITY=error
export HARU_MODEL_DIR=/workspace/models/Haru-4B
mkdir -p "$LOGS" /workspace/s3
chmod 700 /workspace/s3

say() { echo "[start_s3 $(date +%H:%M:%S)] $*"; }

need() {  # need <venv> <module> <pip spec>
  if "$1/bin/python" -c "import $2" 2>/dev/null; then
    say "skip $3: present in $1"
  else
    say "installing $3 into $1"
    if "$1/bin/python" -m pip --version >/dev/null 2>&1; then
      "$1/bin/python" -m pip install -q --cache-dir /workspace/.cache/pip "$3" \
        -c "$CODE/constraints-pod.txt"
    else  # uv-made venv (Haru's) has no pip
      UV_CACHE_DIR=/workspace/.cache/uv uv pip install -q --python "$1/bin/python" "$3"
    fi
  fi
}

case "${2:-0}" in
  *[!0-9]*) echo "recording id must be digits only" >&2; exit 2 ;;
esac

case "${1:-}" in
  tests)
    need /workspace/venv pytest pytest
    /workspace/venv/bin/python -m pytest -q -p no:cacheprovider \
      "$CODE/tests/test_prefix_haru.py" "$CODE/tests/test_teacher_haru.py" 2>&1 | tail -20 ;;
  asr)
    : "${2:?recording id}"
    need /workspace/venv-s2 scipy scipy
    LOG=$LOGS/s3-asr-$2-$(date +%Y%m%d-%H%M%S).log
    say "ASR for recording $2, log: $LOG"
    /workspace/venv-s2/bin/python -m haruseq.run asr "$2" 2>&1 | tee "$LOG" ;;
  score)
    : "${2:?recording id}"
    LOG=$LOGS/s3-score-$2-$(date +%Y%m%d-%H%M%S).log
    say "scoring recording $2, log: $LOG"
    /workspace/venv/bin/python -m haruseq.run score "$2" 2>&1 | tee "$LOG" ;;
  *)
    echo "usage: $0 tests | asr <id> | score <id>" >&2; exit 2 ;;
esac
