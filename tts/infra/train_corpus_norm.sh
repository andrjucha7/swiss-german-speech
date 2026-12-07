#!/bin/bash
# Launch corpus LoRA training on the pod (run detached with nohup).
# The trainer resolves manifest audio paths against the CWD (unlike `voxcpm validate`,
# which uses the manifest's directory), so run from the manifests' directory.
set -e
. /workspace/venv/bin/activate
cd /workspace/project/data
for m in train.norm val.norm; do voxcpm validate --manifest $m.jsonl --sample-rate 16000; done
python /workspace/VoxCPM/scripts/train_voxcpm_finetune.py --config_path /workspace/project/conf/corpus_norm_lora_r32.yaml
echo TRAIN_DONE
