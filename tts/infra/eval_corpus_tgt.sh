#!/bin/bash
# Run 3 comparison: render the names/weekdays prompts (already normalized) with run 3 and run 1, both step2000.
set -e
. /workspace/venv/bin/activate
cd /workspace/project
P=eval/names_weekdays_prompts.tsv
python scripts/generate_corpus_eval.py --label tgt_step2000 --prompts $P --lora-path out/corpus_tgt/lora_r32/step_0002000
python scripts/generate_corpus_eval.py --label step2000_names --prompts $P --lora-path out/corpus/lora_r32/step_0002000
echo EVAL_DONE
