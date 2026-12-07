#!/usr/bin/env bash
# Start Haru-4B for the S1 sessions. Runs on the RunPod pod, never on the Mac.
#
# Idempotent: everything slow lands on the network volume (/workspace) once and
# is skipped on the next start. Only ffmpeg goes on the container disk, so a new
# pod installs it again (about 30 s).
#
#   bash /workspace/s1/start_haru.sh            # set up if needed, then serve
#   S1_SETUP_ONLY=1 bash /workspace/s1/start_haru.sh   # set up, do not serve
#
# Optional environment (from RunPod secrets, never from a file in the repo):
#   HF_TOKEN   only needed if Hugging Face rate-limits the anonymous download
set -euo pipefail

HARU_REPO=https://github.com/higurashi-ai/Haru.git
HARU_COMMIT=7fe6b76
HF_REPO=higurashi-ai/Haru-4B

S1_DIR=${S1_DIR:-/workspace/s1}            # this folder (infra/runpod of the repo)
SRC=/workspace/src/Haru
VENV=/workspace/venv
MODEL=/workspace/models/Haru-4B
LOGS=/workspace/logs
REFS=/workspace/refs
PORT=8998

export HF_HOME=/workspace/.cache/huggingface
export UV_CACHE_DIR=/workspace/.cache/uv
export S1_REFS_DIR=$REFS
mkdir -p "$LOGS" "$REFS" /workspace/src /workspace/models "$HF_HOME" "$UV_CACHE_DIR"

say() { echo "[start_haru $(date +%H:%M:%S)] $*"; }

# 1. ffmpeg (decodes the browser-recorded voice clips)
if command -v ffmpeg >/dev/null; then
  say "skip ffmpeg: already installed"
else
  say "installing ffmpeg"
  apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq ffmpeg >/dev/null
fi

# 2. Haru source, pinned
if [ -d "$SRC/.git" ] && [ "$(git -C "$SRC" rev-parse --short=7 HEAD)" = "$HARU_COMMIT" ]; then
  say "skip clone: $SRC is at $HARU_COMMIT"
else
  say "cloning Haru at $HARU_COMMIT"
  rm -rf "$SRC"
  git clone -q "$HARU_REPO" "$SRC"
  git -C "$SRC" checkout -q "$HARU_COMMIT"
fi

# 3. Python environment on the volume
INSTALLED=$VENV/.s1-installed-$HARU_COMMIT
if [ -f "$INSTALLED" ]; then
  say "skip install: $VENV is ready"
else
  say "installing Haru into $VENV (once, several minutes)"
  command -v uv >/dev/null || pip install -q uv
  [ -x "$VENV/bin/python" ] || uv venv -q --python python3 "$VENV"
  VIRTUAL_ENV=$VENV uv pip install -q -e "$SRC/haru[webrtc,triton]"
  touch "$INSTALLED"
fi
# shellcheck disable=SC1091
source "$VENV/bin/activate"

# 4. Weights: Haru-4B with the VibeVoice codec inside (one safetensors file)
if [ -f "$MODEL/.s1-complete" ]; then
  say "skip download: weights are in $MODEL"
else
  say "downloading $HF_REPO into $MODEL (once, about 9 GB)"
  hf download "$HF_REPO" config.json model.safetensors tokenizer.json --local-dir "$MODEL"
  touch "$MODEL/.s1-complete"
fi

# 5. German S1 character cards in the web client's preset list
export PYTHONPATH=$S1_DIR${PYTHONPATH:+:$PYTHONPATH}
python -m haru_s1.cards "$SRC/haru/haru/assets/cards/de.json" "$S1_DIR/card_de.json"

if [ -n "${S1_SETUP_ONLY:-}" ]; then
  say "setup done (S1_SETUP_ONLY set, not serving)"
  exit 0
fi

# 6. Serve (one server only)
if pgrep -f "haru_s1.serve" >/dev/null; then
  say "Haru is already running"
else
  LOG=$LOGS/haru-$(date +%Y%m%d-%H%M%S).log
  say "starting Haru, log: $LOG"
  nohup python -m haru_s1.serve --model "$MODEL" --host 0.0.0.0 --port $PORT --language de \
    --codec-backend auto >"$LOG" 2>&1 &
  ln -sf "$LOG" "$LOGS/haru-latest.log"
fi
say "web client: https://${RUNPOD_POD_ID:-<podId>}-$PORT.proxy.runpod.net"
say "voice clips: https://${RUNPOD_POD_ID:-<podId>}-$PORT.proxy.runpod.net/s1/voices"
say "follow the log: tail -f $LOGS/haru-latest.log"
