#!/usr/bin/env bash
# Poll RunPod until a GPU in EU-RO-1 can take the network volume, then grab it and exit.
#
# Each round (every ~25 s) it tries to create a throwaway pod on volume <volume-id>, in this order:
#   RTX PRO 4500 ($0.72/h), RTX 5090 ($1.19/h), RTX PRO 6000 ($2.49/h)
# Stops at the first success, so at most one pod is ever billed. Terminate the pod after use.
# (The old stopped 4090 pod <pod-id> was deleted by RunPod in 2026-11; there is no persistent pod.)
#
# API key: $RUNPOD_API_KEY, or the first line of ~/.config/runpod/api_key (chmod 600).
# Output: status lines on stdout; on success the pod JSON goes to $OUT (default ./gpu_pod.json).
set -u

KEY="${RUNPOD_API_KEY:-}"
[ -z "$KEY" ] && [ -r "$HOME/.config/runpod/api_key" ] && KEY="$(head -n1 "$HOME/.config/runpod/api_key")"
[ -z "$KEY" ] && { echo "NO_KEY: set RUNPOD_API_KEY or create ~/.config/runpod/api_key"; exit 2; }

API=https://rest.runpod.io/v1
VOLUME="${RUNPOD_VOLUME_ID:?set RUNPOD_VOLUME_ID to your network volume id}"
OUT="${OUT:-gpu_pod.json}"
INTERVAL="${INTERVAL:-25}"
TMP="$(mktemp)"
trap 'rm -f "$TMP"' EXIT

call() {  # method path [json] -> http code; body in $TMP
  curl -sS -o "$TMP" -w '%{http_code}' -X "$1" "$API$2" \
    -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' ${3:+-d "$3"}
}

code=$(call GET "/networkvolumes/$VOLUME")
[ "$code" = 200 ] || { echo "AUTH_OR_VOLUME_ERROR http=$code $(head -c 300 "$TMP")"; exit 3; }


BODY='{"name":"tts-ch-finetune-train3","cloudType":"SECURE","computeType":"GPU",
"gpuTypeIds":["NVIDIA RTX PRO 4500 Blackwell","NVIDIA GeForce RTX 5090","NVIDIA RTX PRO 6000 Blackwell Server Edition"],
"gpuTypePriority":"custom","gpuCount":1,"dataCenterIds":["EU-RO-1"],
"imageName":"runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404","containerDiskInGb":30,
"networkVolumeId":"'"$VOLUME"'","volumeMountPath":"/workspace","ports":["22/tcp"],"supportPublicIp":true,
"env":{"PUBLIC_KEY":"ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIOzOC9kDccx3mQsyTZm498Xi1RUkm03TxH06LG/AAxoA tts-ch-finetune-runpod"}}'

n=0
while :; do
  n=$((n + 1))
  code=$(call POST /pods "$BODY")
  if [ "$code" = 200 ] || [ "$code" = 201 ]; then cp "$TMP" "$OUT"; echo "GOT_GPU created round=$n $(head -c 200 "$TMP")"; exit 0; fi
  # anything other than a capacity error means the request itself is wrong: stop instead of hammering
  if ! grep -qiE 'not enough free|no longer any instances|no instances|capacity|unavailable' "$TMP"; then
    echo "UNEXPECTED create:$code $(head -c 400 "$TMP")"; exit 4
  fi
  echo "$(date -u +%H:%M:%S) round=$n busy (create:$code)"
  sleep $((INTERVAL - 5 + RANDOM % 11))
done
