#!/usr/bin/env bash
# S4b on the RunPod pod, never on the Mac. speaker_a direction only (founder
# 2026-12-05). Uses Haru's venv (/workspace/venv, S1) with peft (S4), the S2
# venv for Whisper, and the S3 words and latents of the call.
#
#   bash /workspace/s2/start_s4b.sh tests                # pod-only tests: C2 vs DuplexSession, S3 prefix/scorer
#   bash /workspace/s2/start_s4b.sh precheck <id>        # before training: live-setting error untrained vs S4,
#                                                        #   frozen model on layout A vs D9 (S3 scorer), C1 numbers
#   bash /workspace/s2/start_s4b.sh train <id> [A B C]   # train the variants (default all three)
#   bash /workspace/s2/start_s4b.sh freerun <id>         # C5/C6: free-running audio, Whisper, table + pass bar
#   bash /workspace/s2/start_s4b.sh serve <id> <A|B|C>   # C7: talk page with that variant, login first
#
# Output: /workspace/s4b/<id>/ (mode 700): <variant>/best and /last (adapter +
# training prompt), results.json, freerun/ (generated audio, mode 600),
# freerun*.json. /workspace/s4 and /workspace/s3 are only read. stdout and the
# logs hold numbers only. serve needs PREVIEW_PASSWORD from the RunPod account
# secret in the pod environment; this script never prints it.
set -euo pipefail

CODE=${S4_CODE:-/workspace/s2}
S1_DIR=${S1_DIR:-/workspace/s1}
VENV=/workspace/venv
LOGS=/workspace/logs
export HF_HOME=/workspace/.cache/huggingface
export UV_CACHE_DIR=/workspace/.cache/uv
export PYTHONPATH=$CODE:$S1_DIR${PYTHONPATH:+:$PYTHONPATH}
export PYTHONDONTWRITEBYTECODE=1
export TRANSFORMERS_VERBOSITY=error

say() { echo "[start_s4b $(date +%H:%M:%S)] $*"; }
usage() {
  echo "usage: $0 tests | precheck <id> | train <id> [A B C] | freerun <id> | serve <id> <A|B|C>" >&2
  exit 2
}

case "${2:-0}" in
  *[!0-9]*) echo "recording id must be digits only" >&2; exit 2 ;;
esac
for V in "${@:3}"; do
  case "$V" in A|B|C) ;; *) echo "variant must be A, B or C" >&2; exit 2 ;; esac
done

need_peft() {
  if "$VENV/bin/python" -c "import peft" 2>/dev/null; then
    say "skip peft: present"
  else
    say "installing peft into $VENV"
    command -v uv >/dev/null || pip install -q uv
    HOLD=$(mktemp)
    uv pip freeze --python "$VENV/bin/python" | grep -v '^-e ' >"$HOLD"
    uv pip install -q --python "$VENV/bin/python" "peft==0.22.0" -c "$HOLD"
    rm -f "$HOLD"
  fi
}

prepare() {
  need_peft
  mkdir -p "$LOGS" /workspace/s4b
  chmod 700 /workspace/s4b
}

case "${1:-}" in
  tests)
    prepare
    "$VENV/bin/python" -c "import pytest" 2>/dev/null || uv pip install -q --python "$VENV/bin/python" pytest
    HARU_MODEL_DIR=/workspace/models/Haru-4B "$VENV/bin/python" -m pytest -q -p no:cacheprovider \
      "$CODE/tests/test_s4b_live_haru.py" "$CODE/tests/test_prefix_haru.py" "$CODE/tests/test_teacher_haru.py" \
      2>&1 | tail -20 ;;
  precheck)
    : "${2:?recording id}"
    prepare
    LOG=$LOGS/s4b-precheck-$2-$(date +%Y%m%d-%H%M%S).log
    say "pre-training checks on recording $2, log: $LOG"
    "$VENV/bin/python" -m harutrain.s4b "$2" precheck 2>&1 | tee "$LOG" ;;
  train)
    : "${2:?recording id}"
    prepare
    LOG=$LOGS/s4b-train-$2-$(date +%Y%m%d-%H%M%S).log
    say "training S4b variants ${*:3} on recording $2, log: $LOG"
    "$VENV/bin/python" -m harutrain.s4b "$2" train "${@:3}" 2>&1 | tee "$LOG" ;;
  freerun)
    : "${2:?recording id}"
    prepare
    LOG=$LOGS/s4b-freerun-$2-$(date +%Y%m%d-%H%M%S).log
    say "free-running test on recording $2, log: $LOG"
    "$VENV/bin/python" -m harutrain.freerun "$2" generate 2>&1 | tee "$LOG"
    say "Whisper pass (S3 model)"
    "/workspace/venv-s2/bin/python" -m harutrain.freerun "$2" asr 2>&1 | tee -a "$LOG"
    "$VENV/bin/python" -m harutrain.freerun "$2" summary 2>&1 | tee -a "$LOG" ;;
  serve)
    : "${2:?recording id}"
    case "${3:-}" in A|B|C) ;; *) echo "variant must be A, B or C" >&2; exit 2 ;; esac
    ADAPTER=/workspace/s4b/$2/$3/best
    [ -f "$ADAPTER/adapter.safetensors" ] || { echo "no adapter in $ADAPTER: run train first" >&2; exit 1; }
    [ -f "$ADAPTER/prompt.npz" ] || { echo "no training prompt in $ADAPTER: run train first" >&2; exit 1; }
    [ -n "${PREVIEW_PASSWORD:-}" ] || { echo "PREVIEW_PASSWORD is not set: refusing to serve" >&2; exit 1; }
    need_peft
    for PID in $(pgrep -f "haru_s1.serve" || true); do
      say "stopping the running Haru server (pid $PID)"
      kill "$PID" || true
    done
    sleep 3
    say "serving with variant $3, best checkpoint, training card and voice, LoRA not merged (login required)"
    S4_ADAPTER=$ADAPTER S1_DIR=$S1_DIR bash "$S1_DIR/start_haru.sh" ;;
  *)
    usage ;;
esac
