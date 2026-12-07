#!/bin/bash
# Run 3: run 1's recipe plus the targeted names/weekdays clips (run detached with nohup).
# Same 3000-step schedule as run 1 so the LR curve matches, but we only need step 2000:
# the trainer is stopped (by its own PID, not pkill -f) once that checkpoint is complete.
set -e
. /workspace/venv/bin/activate
cd /workspace/project/data
for m in train val; do voxcpm validate --manifest $m.jsonl --sample-rate 16000; done
CK=/workspace/project/out/corpus_tgt/lora_r32/step_0002000
python /workspace/VoxCPM/scripts/train_voxcpm_finetune.py --config_path /workspace/project/conf/corpus_tgt_lora_r32.yaml &
PID=$!
while kill -0 $PID 2>/dev/null; do
  if [ -f $CK/training_state.json ] && [ -f $CK/lora_weights.safetensors ]; then
    sleep 60  # let the optimizer/scheduler writes finish
    kill $PID; wait $PID || true
    echo "stopped after step 2000"
    break
  fi
  sleep 30
done
echo TRAIN_DONE
