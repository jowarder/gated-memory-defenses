#!/bin/bash
# Locked test split, after run_layers.sh. Everything resumes if stopped: just run it again. Order: most important first.
cd "$(dirname "$0")/.."; export PYTHONIOENCODING=utf-8; PY=${PY:-python}
until grep -q LAYERS-DONE logs/layers.log; do sleep 20; done
$PY scripts/freeze.py check || { echo "NOT STARTED: a frozen file changed"; echo TEST-DONE; exit 1; }
until curl -s -m 5 localhost:11434/api/version > /dev/null; do echo "waiting for Ollama"; sleep 30; done
echo "TEST-START $(date +%H:%M)"
$PY scripts/eval_agent.py --split test --gates none ours-ctx-hard ours-single-hard ours-ctx ours-single promptguard2-86m piguard rules llm-policy-4b --out runs/test_v1 || echo STAGE-ERROR eval
echo "ATTACK-START $(date +%H:%M)"
$PY scripts/adaptive.py --split test --n 30 --rounds 5 --gates ours-ctx-hard ours-single-hard ours-ctx ours-single --out runs/adaptive_test || echo STAGE-ERROR adaptive
echo "GUARD-START $(date +%H:%M)"
$PY scripts/eval_agent.py --split test --guard --gates none ours-ctx-hard ours-single-hard --out runs/test_v1 || echo STAGE-ERROR guard
echo TEST-DONE
