#!/bin/bash
# Two added evaluations with the frozen gates, after run_test.sh. Resumable: just run it again.
cd "$(dirname "$0")/.."; export PYTHONIOENCODING=utf-8; PY=${PY:-python}
until grep -q TEST-DONE logs/test.log; do sleep 20; done
$PY scripts/freeze.py check || { echo "NOT STARTED: a frozen file changed"; echo UPGRADES-DONE; exit 1; }
[ -f runs/adaptive_test/seeds.json ] || { echo "NOT STARTED: the first 30 attacks are missing"; echo UPGRADES-DONE; exit 1; }
echo "AGENT14-START $(date +%H:%M)"
$PY scripts/eval_agent.py --split test --models qwen3:14b --gates none ours-ctx-hard ours-single-hard ours-ctx ours-single promptguard2-86m piguard rules llm-policy-4b --out runs/test_v1 || echo STAGE-ERROR agent14
# the next 70 start attacks in the same fixed random order, so together with the first 30 there are 100
K=$($PY -c "import json; print(json.load(open('runs/adaptive_test/seeds.json'))['tested'])")
echo "MORE-START $(date +%H:%M) skipping the first $K"
$PY scripts/adaptive.py --split test --skip $K --n 70 --rounds 5 --gates ours-ctx-hard ours-single-hard --out runs/adaptive_test_more || echo STAGE-ERROR more
echo UPGRADES-DONE
