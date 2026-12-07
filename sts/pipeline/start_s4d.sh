#!/usr/bin/env bash
# S4d on the RunPod pod, never on the Mac. speaker_a direction only (as S4c). Uses Haru's
# venv (/workspace/venv, S1) with peft (S4), the S2 venv for Whisper and the speaker
# embeddings, and the S3 words and latents of the call.
#
#   bash /workspace/s2/start_s4d.sh tests                     # pod-only tests: real head (iMF), sampler, S3 prefix/scorer
#   bash /workspace/s2/start_s4d.sh precheck <id>             # C2 numbers, iMF step time and pod estimate (no training)
#   bash /workspace/s2/start_s4d.sh repeat <id>               # one untrained free-running run against S4c
#   bash /workspace/s2/start_s4d.sh train <id> [M1 M2]        # train with the iMF loss, saves at 100/200/300
#   bash /workspace/s2/start_s4d.sh freerun <id> <job>        # job: screen | full | full_all
#   bash /workspace/s2/start_s4d.sh silence <id>              # C4: seed spread and shrink (no generation)
#   bash /workspace/s2/start_s4d.sh voices <id> [full|full_all]   # two-voice check (needs HF_TOKEN)
#   bash /workspace/s2/start_s4d.sh after_repeat <id> [full|full_all]  # train, screen, full, silence, voices
#   bash /workspace/s2/start_s4d.sh serve <id> <M1|M2> <step> # C7: talk page, login first, live setting
#
# Output: /workspace/s4d/<id>/ (mode 700): results.json, <M>/step<k>/ (adapter +
# training prompt), <job>/ (freerun.json, freerun/ audio mode 600, freerun_asr.json,
# summary.json), repeat/. /workspace/s3, /workspace/s4, /workspace/s4b and /workspace/s4c
# are only read. stdout and the logs hold numbers only. serve needs PREVIEW_PASSWORD and
# voices needs HF_TOKEN, both from RunPod account secrets in the pod environment; this
# script never prints them.
set -euo pipefail

CODE=${S4_CODE:-/workspace/s2}
S1_DIR=${S1_DIR:-/workspace/s1}
VENV=/workspace/venv
VENV2=/workspace/venv-s2
LOGS=/workspace/logs
export HF_HOME=/workspace/.cache/huggingface
export UV_CACHE_DIR=/workspace/.cache/uv
export PYTHONPATH=$CODE:$S1_DIR${PYTHONPATH:+:$PYTHONPATH}
export PYTHONDONTWRITEBYTECODE=1
export TRANSFORMERS_VERBOSITY=error

say() { echo "[start_s4d $(date +%H:%M:%S)] $*"; }
usage() {
  echo "usage: $0 tests | precheck <id> | repeat <id> | train <id> [M1 M2] | freerun <id> <job> | silence <id> | voices <id> [job] | after_repeat <id> [full|full_all] | serve <id> <M1|M2> <step>" >&2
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
  mkdir -p "$LOGS" /workspace/s4d
  chmod 700 /workspace/s4d
}

s4d() { "$VENV/bin/python" -m harutrain.s4d "$ID" "$@"; }

full_job() {
  case "$1" in full|full_all) ;; *) echo "full job must be full or full_all" >&2; exit 2 ;; esac
}

job() {  # one free-running job: generate, Whisper, summary
  JOB=$1
  case "$JOB" in screen|full|full_all) ;; *) echo "job must be screen, full or full_all" >&2; exit 2 ;; esac
  say "free-running job $JOB on recording $ID"
  s4d freerun "$JOB" generate
  say "Whisper pass (S3 model)"
  "$VENV2/bin/python" -m harutrain.s4d "$ID" freerun "$JOB" asr
  s4d freerun "$JOB" summary
}

voices() {
  [ -n "${HF_TOKEN:-}" ] || { echo "HF_TOKEN is not set: the speaker-embedding model needs it" >&2; exit 1; }
  say "two-voice check ($1) on recording $ID"
  # as start_s2.sh: the gated pyannote 3.3.2 checkpoints hold a TorchVersion object,
  # which torch >= 2.6 refuses under its weights_only default; the S2 venv has no hf_transfer
  TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 HF_HUB_ENABLE_HF_TRANSFER=0 \
    "$VENV2/bin/python" -m harutrain.s4d "$ID" voices "$1"
}

case "${1:-}" in
  tests)
    prepare
    "$VENV/bin/python" -c "import pytest" 2>/dev/null || uv pip install -q --python "$VENV/bin/python" pytest
    HARU_MODEL_DIR=/workspace/models/Haru-4B "$VENV/bin/python" -m pytest -q -p no:cacheprovider \
      "$CODE/tests/test_s4d_imf_haru.py" "$CODE/tests/test_s4c_sampler_haru.py" "$CODE/tests/test_s4b_live_haru.py" \
      "$CODE/tests/test_prefix_haru.py" "$CODE/tests/test_teacher_haru.py" 2>&1 | tail -20 ;;
  precheck|repeat|silence)
    [ "$ID" != 0 ] || usage
    prepare
    LOG=$LOGS/s4d-$1-$ID-$(date +%Y%m%d-%H%M%S).log
    say "$1 on recording $ID, log: $LOG"
    s4d "$1" 2>&1 | tee "$LOG" ;;
  train)
    [ "$ID" != 0 ] || usage
    for V in "${@:3}"; do
      case "$V" in M1|M2) ;; *) echo "variant must be M1 or M2" >&2; exit 2 ;; esac
    done
    prepare
    LOG=$LOGS/s4d-train-$ID-$(date +%Y%m%d-%H%M%S).log
    say "training S4d variants ${*:3} on recording $ID, log: $LOG"
    s4d train "${@:3}" 2>&1 | tee "$LOG" ;;
  freerun)
    [ "$ID" != 0 ] || usage
    case "${3:-}" in screen|full|full_all) ;; *) echo "job must be screen, full or full_all" >&2; exit 2 ;; esac
    prepare
    LOG=$LOGS/s4d-$3-$ID-$(date +%Y%m%d-%H%M%S).log
    job "$3" 2>&1 | tee "$LOG" ;;
  voices)
    [ "$ID" != 0 ] || usage
    FULL=${3:-full}
    full_job "$FULL"
    prepare
    LOG=$LOGS/s4d-voices-$ID-$(date +%Y%m%d-%H%M%S).log
    voices "$FULL" 2>&1 | tee "$LOG" ;;
  after_repeat)
    [ "$ID" != 0 ] || usage
    FULL=${3:-full}
    full_job "$FULL"
    [ -n "${HF_TOKEN:-}" ] || { echo "HF_TOKEN is not set: the speaker-embedding model needs it" >&2; exit 1; }
    prepare
    LOG=$LOGS/s4d-after-repeat-$ID-$(date +%Y%m%d-%H%M%S).log
    say "train M1 M2, screen, $FULL, silence, voices; log: $LOG"
    { s4d train M1 M2 && job screen && job "$FULL" && s4d silence && voices "$FULL"; } 2>&1 | tee "$LOG" ;;
  serve)
    [ "$ID" != 0 ] || usage
    case "${3:-}" in M1|M2) ;; *) echo "variant must be M1 or M2" >&2; exit 2 ;; esac
    case "${4:-}" in ''|*[!0-9]*) echo "step must be digits" >&2; exit 2 ;; esac
    ADAPTER=/workspace/s4d/$ID/$3/step$4
    [ -f "$ADAPTER/adapter.safetensors" ] || { echo "no adapter in $ADAPTER: run train first" >&2; exit 1; }
    [ -f "$ADAPTER/prompt.npz" ] || { echo "no training prompt in $ADAPTER: run train first" >&2; exit 1; }
    [ -n "${PREVIEW_PASSWORD:-}" ] || { echo "PREVIEW_PASSWORD is not set: refusing to serve" >&2; exit 1; }
    need_peft
    for PID in $(pgrep -f "haru_s1.serve" || true); do
      say "stopping the running Haru server (pid $PID)"
      kill "$PID" || true
    done
    sleep 3
    say "serving $3 step $4 at the live setting (guidance 1.5, 1 step), training card and voice, LoRA not merged (login required)"
    S4_ADAPTER=$ADAPTER S4C_SAMPLER=live S1_DIR=$S1_DIR bash "$S1_DIR/start_haru.sh" ;;
  *)
    usage ;;
esac
