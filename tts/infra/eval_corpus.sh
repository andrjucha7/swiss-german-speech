#!/bin/bash
# Render the held-out test prompts for base + selected checkpoints, one fresh process each.
set -e
. /workspace/venv/bin/activate
cd /workspace/project
python scripts/generate_corpus_eval.py --label base
for s in 1000 2000 2750 3000; do
  python scripts/generate_corpus_eval.py --label step$s --lora-path out/corpus/lora_r32/step_$(printf %07d $s)
done
echo EVAL_DONE
