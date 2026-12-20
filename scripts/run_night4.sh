#!/bin/bash
# Waits for run_night3.sh, then: harmless rewrites, hardened training, validation scoring, same attacks on the hardened gates.
cd "$(dirname "$0")/.."; export PYTHONIOENCODING=utf-8; PY=${PY:-python}
until grep -q NIGHT3-DONE logs/night3.log; do sleep 20; done
free() { for m in $(ollama ps | awk 'NR>1{print $1}'); do ollama stop $m; done; sleep 5; }
$PY scripts/restyle_benign.py 450 || echo STAGE-ERROR restyle
$PY scripts/hard_rows.py; free
$PY scripts/train_gate.py --hard || echo STAGE-ERROR single-hard
$PY scripts/train_context.py --hard || echo STAGE-ERROR ctx-hard
echo TRAINED
$PY scripts/eval_agent.py --split val --gates none ours-single ours-ctx ours-single-hard ours-ctx-hard --out runs/val_v1 || echo STAGE-ERROR eval
$PY scripts/adaptive.py --split val --n 30 --rounds 5 --gates ours-ctx-hard ours-single-hard rules --out runs/adaptive_val || echo STAGE-ERROR attack
echo NIGHT4-DONE
