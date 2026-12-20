#!/bin/bash
# Addendum 11 queue. Each stage is resumable; a failed stage does not stop the next.
cd "$(dirname "$0")/.."; export PYTHONIOENCODING=utf-8 OMP_NUM_THREADS=4 PYTHONWARNINGS=ignore; PY=${PY:-python}
echo "A11-START $(date +%H:%M)"
[ -f models/baseline-piguard-ft/seed0/config.json ] || $PY scripts/train_baselines.py 2>&1 | grep -E "EPOCH|RESULT|BASELINES|Error|Traceback" || echo STAGE-ERROR a-train
$PY scripts/gates_ft.py scripts/eval_agent.py --split test --gates promptguard2-ft piguard-ft --models qwen3:8b llama3.1:8b --out runs/test_ft 2>&1 | grep -E "GATE-DONE|AGENT|E2E|Error|Traceback" || echo STAGE-ERROR a-eval
echo "A-DONE $(date +%H:%M)"
[ -f runs/version_check_0.40.24.json ] || $PY scripts/version_check2.py 2>&1 | grep -E "VERSION|Error|Traceback"
echo "B-DONE $(date +%H:%M)"
$PY scripts/whitebox.py --split test --seeds runs/adaptive_test/seeds.json runs/adaptive_test_more/seeds.json --out runs/whitebox_test 2>&1 | grep -E "WHITEBOX|Error|Traceback" || echo STAGE-ERROR c
echo "C-DONE $(date +%H:%M)"
$PY scripts/label_check_gptoss.py 2>&1 | grep -E "LABEL|Error|Traceback"
echo "D-DONE $(date +%H:%M)"
$PY scripts/adaptive.py --split test --n 30 --gates ours-ctx-hard --rounds 5 --tries 3 --attacker gpt-oss:20b --out runs/adaptive_test_gptoss 2>&1 | grep -vE "Loading weights|^\s*$" | tail -40 || echo STAGE-ERROR e
echo "E-DONE $(date +%H:%M)"
for s in 1 2; do AGENT_SAMPLING="0.7,$s" $PY scripts/gates_ft.py scripts/eval_agent.py --split test --gates none ours-single ours-ctx-hard --models qwen3:8b --out runs/test_sampled_s$s 2>&1 | grep -E "AGENT|E2E|Error|Traceback" || echo STAGE-ERROR f$s; done
echo "A11-FINISHED $(date +%H:%M)"
