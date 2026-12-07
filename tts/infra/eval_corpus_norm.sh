#!/bin/bash
# Run 2 comparison: render normalized test prompts with run 2's step2000 and run 1's step2000.
set -e
. /workspace/venv/bin/activate
cd /workspace/project
P=eval/test_prompts.norm.tsv
python scripts/generate_corpus_eval.py --label norm_step2000 --prompts $P --lora-path out/corpus_norm/lora_r32/step_0002000
python scripts/generate_corpus_eval.py --label step2000_normtext --prompts $P --lora-path out/corpus/lora_r32/step_0002000
echo EVAL_DONE
