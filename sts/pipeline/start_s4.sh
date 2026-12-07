#!/usr/bin/env bash
# S4 on the RunPod pod, never on the Mac. Uses Haru's venv (/workspace/venv, S1)
# and the S3 words and latents of the call. Adds only peft, pinned, with every
# installed package (torch, transformers) held at its version.
#
#   bash /workspace/s2/start_s4.sh train <id> [speaker_a|speaker_b]   # C1, train, C2, C4-C6, merged check
#   bash /workspace/s2/start_s4.sh check <id> [speaker_a|speaker_b]   # best checkpoint as the server loads it
#   bash /workspace/s2/start_s4.sh serve <id> <speaker_a|speaker_b>   # talk page with that adapter, login first
#   S4_BASE=1 bash /workspace/s2/start_s4.sh serve <id> <speaker_a|speaker_b>   # control: same prompt, no adapter
#   bash /workspace/s2/start_s4.sh diag <id>   # run-2 diagnosis: free-running speaker_a models, Whisper scores
#   bash /workspace/s2/start_s4.sh diagtests <id>   # founder tests: no peek, block vs stream, late words
#
# Output: /workspace/s4/<id>/$S4_RUN/ (default run2; mode 700): per speaker the
# best and the last checkpoint (adapter + training prompt) and results.json.
# Run 1 stays in /workspace/s4/<id>/<speaker>/. serve uses <speaker>/best and
# its training prompt (card + voice reference). stdout and the logs hold numbers
# only. serve needs PREVIEW_PASSWORD from the RunPod account secret in the pod
# environment; this script never prints it.
set -euo pipefail

CODE=${S4_CODE:-/workspace/s2}
S1_DIR=${S1_DIR:-/workspace/s1}
VENV=/workspace/venv
LOGS=/workspace/logs
RUN=${S4_RUN:-run2}
case "$RUN" in *[!A-Za-z0-9]*|"") echo "S4_RUN must be letters and digits only" >&2; exit 2 ;; esac
export HF_HOME=/workspace/.cache/huggingface
export UV_CACHE_DIR=/workspace/.cache/uv
export PYTHONPATH=$CODE${PYTHONPATH:+:$PYTHONPATH}
export PYTHONDONTWRITEBYTECODE=1
export TRANSFORMERS_VERBOSITY=error

say() { echo "[start_s4 $(date +%H:%M:%S)] $*"; }

case "${2:-0}" in
  *[!0-9]*) echo "recording id must be digits only" >&2; exit 2 ;;
esac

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

case "${1:-}" in
  train)
    : "${2:?recording id}"
    need_peft
    mkdir -p "$LOGS" /workspace/s4
    chmod 700 /workspace/s4
    LOG=$LOGS/s4-train-$2-$RUN-$(date +%Y%m%d-%H%M%S).log
    say "training $RUN on recording $2, log: $LOG"
    # shellcheck disable=SC2086
    "$VENV/bin/python" -m harutrain.run "$2" --run "$RUN" ${3:+--speakers $3} 2>&1 | tee "$LOG" ;;
  check)
    : "${2:?recording id}"
    need_peft
    mkdir -p "$LOGS"
    LOG=$LOGS/s4-check-$2-$RUN-$(date +%Y%m%d-%H%M%S).log
    say "server-path check of $RUN on recording $2, log: $LOG"
    # shellcheck disable=SC2086
    "$VENV/bin/python" -m harutrain.run "$2" --run "$RUN" --check ${3:+--speakers $3} 2>&1 | tee "$LOG" ;;
  diag)
    : "${2:?recording id}"
    need_peft
    mkdir -p "$LOGS"
    LOG=$LOGS/s4-diag-$2-$(date +%Y%m%d-%H%M%S).log
    say "diagnosis on recording $2 (free-running speaker_a direction), log: $LOG"
    PYTHONPATH=$CODE:$S1_DIR "$VENV/bin/python" -m harutrain.diag "$2" 2>&1 | tee "$LOG"
    say "Whisper pass (S3 model)"
    "/workspace/venv-s2/bin/python" -m harutrain.diag_asr "$2" 2>&1 | tee -a "$LOG" ;;
  diagtests)
    : "${2:?recording id}"
    need_peft
    mkdir -p "$LOGS"
    LOG=$LOGS/s4-diagtests-$2-$(date +%Y%m%d-%H%M%S).log
    say "founder tests (a) no peek, (b) block vs stream, (c) late words on recording $2, log: $LOG"
    "$VENV/bin/python" -m harutrain.diag_tests "$2" 2>&1 | tee "$LOG" ;;
  serve)
    : "${2:?recording id}"
    case "${3:-}" in speaker_a|speaker_b) ;; *) echo "speaker must be speaker_a or speaker_b" >&2; exit 2 ;; esac
    ADAPTER=/workspace/s4/$2/$RUN/$3/best
    [ -f "$ADAPTER/adapter.safetensors" ] || { echo "no adapter in $ADAPTER: run train first" >&2; exit 1; }
    [ -f "$ADAPTER/prompt.npz" ] || { echo "no training prompt in $ADAPTER: run train first" >&2; exit 1; }
    [ -n "${PREVIEW_PASSWORD:-}" ] || { echo "PREVIEW_PASSWORD is not set: refusing to serve" >&2; exit 1; }
    need_peft
    for PID in $(pgrep -f "haru_s1.serve" || true); do
      say "stopping the running Haru server (pid $PID)"
      kill "$PID" || true
    done
    sleep 3
    if [ "${S4_BASE:-}" = 1 ]; then
      say "control: base model, no adapter; training card and voice of the $3 adapter of $RUN (login required)"
    else
      say "serving with the $3 adapter of $RUN, best checkpoint, training card and voice (login required)"
    fi
    S4_ADAPTER=$ADAPTER S1_DIR=$S1_DIR bash "$S1_DIR/start_haru.sh" ;;
  *)
    echo "usage: $0 train <id> [speaker_a|speaker_b] | check <id> [speaker_a|speaker_b] | diag <id> | diagtests <id> | serve <id> <speaker_a|speaker_b>" >&2; exit 2 ;;
esac
