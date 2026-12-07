#!/bin/sh
cd "$(dirname "$0")/.."
python3 eval/blind_listen.py --manifest eval/listening_set_gate0.json --results eval/results/session_gate0.json "$@"
