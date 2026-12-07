#!/usr/bin/env bash
# S4c on the RunPod pod, never on the Mac. speaker_a direction only (as S4b). Uses Haru's
# venv (/workspace/venv, S1) with peft (S4), the S2 venv for Whisper, and the S3 words
# and latents of the call.
#
#   bash /workspace/s2/start_s4c.sh tests                     # pod-only tests: sampler in DuplexSession, S3 prefix/scorer
#   bash /workspace/s2/start_s4c.sh precheck <id>             # C1 numbers, P2 layouts (no training)
#   bash /workspace/s2/start_s4c.sh p1 <id>                   # P1 free-running job (no training), then the gate
#   bash /workspace/s2/start_s4c.sh train <id> [V1 V2 V3]     # train the variants on the P2 winner layout
#   bash /workspace/s2/start_s4c.sh freerun <id> <job>        # job: p1 | screen | full | full_g10 | full_s4
#   bash /workspace/s2/start_s4c.sh after_p1 <id>             # train all three, screen, full (one go)
#   bash /workspace/s2/start_s4c.sh serve <id> <V> <step> [live|g10|s4]   # C7: talk page, login first
#
# Output: /workspace/s4c/<id>/ (mode 700): results.json, <V>/step<k>/ (adapter +
# training prompt), <job>/ (freerun.json, freerun/ audio mode 600, freerun_asr.json,
# summary.json). /workspace/s3, /workspace/s4 and /workspace/s4b are only read. stdout
# and the logs hold numbers only. serve needs PREVIEW_PASSWORD from the RunPod account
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

say() { echo "[start_s4c $(date +%H:%M:%S)] $*"; }
usage() {
  echo "usage: $0 tests | precheck <id> | p1 <id> | train <id> [V1 V2 V3] | freerun <id> <job> | after_p1 <id> | serve <id> <V1|V2|V3> <step> [live|g10|s4]" >&2
  exit 2
}

ID=${2:-0}
case "$ID" in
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

prepare() {
  need_peft
  mkdir -p "$LOGS" /workspace/s4c
  chmod 700 /workspace/s4c
}

s4c() { "$VENV/bin/python" -m harutrain.s4c "$ID" "$@"; }

job() {  # one free-running job: generate, Whisper, summary
  JOB=$1
  case "$JOB" in p1|screen|full|full_g10|full_s4) ;; *) echo "job must be p1, screen, full, full_g10 or full_s4" >&2; exit 2 ;; esac
  say "free-running job $JOB on recording $ID"
  s4c freerun "$JOB" generate
  say "Whisper pass (S3 model)"
  "/workspace/venv-s2/bin/python" -m harutrain.s4c "$ID" freerun "$JOB" asr
  s4c freerun "$JOB" summary
}

p1_gate() {  # 0 when training may start: the S4b-A adapter fails the bar at both P1 settings
  "$VENV/bin/python" - "$ID" <<'EOF'
import json, sys
s = json.load(open(f"/workspace/s4c/{sys.argv[1]}/p1/summary.json"))
stop = s["p1_bar"]["stop"]
print(json.dumps({"p1_gate": "stop: ask the founder" if stop else "go", "better_setting": s["better_setting"]["setting"]}))
sys.exit(3 if stop else 0)
EOF
}

case "${1:-}" in
  tests)
    prepare
    "$VENV/bin/python" -c "import pytest" 2>/dev/null || uv pip install -q --python "$VENV/bin/python" pytest
    HARU_MODEL_DIR=/workspace/models/Haru-4B "$VENV/bin/python" -m pytest -q -p no:cacheprovider \
      "$CODE/tests/test_s4c_sampler_haru.py" "$CODE/tests/test_s4b_live_haru.py" \
      "$CODE/tests/test_prefix_haru.py" "$CODE/tests/test_teacher_haru.py" 2>&1 | tail -20 ;;
  precheck)
    [ "$ID" != 0 ] || usage
    prepare
    LOG=$LOGS/s4c-precheck-$ID-$(date +%Y%m%d-%H%M%S).log
    say "C1 numbers and P2 on recording $ID, log: $LOG"
    s4c precheck 2>&1 | tee "$LOG" ;;
  p1)
    [ "$ID" != 0 ] || usage
    prepare
    LOG=$LOGS/s4c-p1-$ID-$(date +%Y%m%d-%H%M%S).log
    { job p1; p1_gate; } 2>&1 | tee "$LOG" ;;
  train)
    [ "$ID" != 0 ] || usage
    for V in "${@:3}"; do
      case "$V" in V1|V2|V3) ;; *) echo "variant must be V1, V2 or V3" >&2; exit 2 ;; esac
    done
    prepare
    LOG=$LOGS/s4c-train-$ID-$(date +%Y%m%d-%H%M%S).log
    say "training S4c variants ${*:3} on recording $ID, log: $LOG"
    s4c train "${@:3}" 2>&1 | tee "$LOG" ;;
  freerun)
    [ "$ID" != 0 ] || usage
    case "${3:-}" in p1|screen|full|full_g10|full_s4) ;; *) echo "job must be p1, screen, full, full_g10 or full_s4" >&2; exit 2 ;; esac
    prepare
    LOG=$LOGS/s4c-$3-$ID-$(date +%Y%m%d-%H%M%S).log
    job "$3" 2>&1 | tee "$LOG" ;;
  after_p1)
    [ "$ID" != 0 ] || usage
    prepare
    LOG=$LOGS/s4c-after-p1-$ID-$(date +%Y%m%d-%H%M%S).log
    say "P1 gate, train V1 V2 V3, screen, full; log: $LOG"
    { p1_gate && s4c train V1 V2 V3 && job screen && job full; } 2>&1 | tee "$LOG" ;;
  serve)
    [ "$ID" != 0 ] || usage
    case "${3:-}" in V1|V2|V3) ;; *) echo "variant must be V1, V2 or V3" >&2; exit 2 ;; esac
    case "${4:-}" in ''|*[!0-9]*) echo "step must be digits" >&2; exit 2 ;; esac
    SAMPLER=${5:-live}
    case "$SAMPLER" in live|g10|s4) ;; *) echo "sampler must be live, g10 or s4" >&2; exit 2 ;; esac
    ADAPTER=/workspace/s4c/$ID/$3/step$4
    [ -f "$ADAPTER/adapter.safetensors" ] || { echo "no adapter in $ADAPTER: run train first" >&2; exit 1; }
    [ -f "$ADAPTER/prompt.npz" ] || { echo "no training prompt in $ADAPTER: run train first" >&2; exit 1; }
    [ -n "${PREVIEW_PASSWORD:-}" ] || { echo "PREVIEW_PASSWORD is not set: refusing to serve" >&2; exit 1; }
    need_peft
    for PID in $(pgrep -f "haru_s1.serve" || true); do
      say "stopping the running Haru server (pid $PID)"
      kill "$PID" || true
    done
    sleep 3
    say "serving $3 step $4 at sampler $SAMPLER, training card and voice, LoRA not merged (login required)"
    S4_ADAPTER=$ADAPTER S4C_SAMPLER=$SAMPLER S1_DIR=$S1_DIR bash "$S1_DIR/start_haru.sh" ;;
  *)
    usage ;;
esac
