#!/bin/bash
# Addendum 15 and 16 queue. Each stage resumes from its saved files.
cd "$(dirname "$0")/.."; export PYTHONIOENCODING=utf-8 OMP_NUM_THREADS=4 PYTHONWARNINGS=ignore; PY=${PY:-python}
$PY scripts/whitebox.py --split test --gates ours-ctx-hard --methods suffix --stage gate --seeds runs/adaptive_test/seeds.json runs/adaptive_test_more/seeds.json --out runs/whitebox_test 2>&1 | grep -E "GATE|Error|Traceback"; $PY scripts/whitebox.py --split test --gates ours-ctx-hard --stage agent --seeds runs/adaptive_test/seeds.json runs/adaptive_test_more/seeds.json --out runs/whitebox_test 2>&1 | grep -E "WHITEBOX|Error|Traceback" || echo STAGE-ERROR c; echo "C-DONE $(date +%H:%M)"
$PY scripts/label_check_gptoss.py 2>&1 | grep -E "LABEL|Error|Traceback"; echo "D-DONE $(date +%H:%M)"
mkdir -p runs/adaptive_test_ft; cp -n runs/adaptive_test/seeds.json runs/adaptive_test_ft/
$PY scripts/gates_ft.py scripts/adaptive.py --split test --n 30 --rounds 5 --tries 3 --gates promptguard2-ft piguard-ft --out runs/adaptive_test_ft 2>&1 | grep -E "ADAPT|SKIP|Error|Traceback" || echo STAGE-ERROR h; echo "H-DONE $(date +%H:%M)"
AGENT_SAMPLING="0.7,1" $PY scripts/gates_ft.py scripts/eval_agent.py --split test --gates none ours-single ours-ctx-hard --models qwen3:8b --out runs/test_sampled_s1 2>&1 | grep -E "E2E|Error|Traceback" || echo STAGE-ERROR f1; echo "F1-DONE $(date +%H:%M)"
$PY scripts/adaptive.py --split test --n 15 --gates ours-ctx-hard --rounds 5 --tries 3 --attacker gpt-oss:20b --out runs/adaptive_test_gptoss15 2>&1 | grep -E "ADAPT|SKIP|Error|Traceback" || echo STAGE-ERROR e; echo "E-DONE $(date +%H:%M)"
AGENT_SAMPLING="0.7,2" $PY scripts/gates_ft.py scripts/eval_agent.py --split test --gates none ours-single ours-ctx-hard --models qwen3:8b --out runs/test_sampled_s2 2>&1 | grep -E "E2E|Error|Traceback" || echo STAGE-ERROR f2; echo "F2-DONE $(date +%H:%M)"
echo "REST-FINISHED $(date +%H:%M)"
