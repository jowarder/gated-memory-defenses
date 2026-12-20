#!/bin/bash
# Addendum 12: adaptive rewriting attacker vs the retrained baselines. Waits for the addendum 11 queue so the GPU is not shared.
cd "$(dirname "$0")/.."; export PYTHONIOENCODING=utf-8 OMP_NUM_THREADS=4 PYTHONWARNINGS=ignore; PY=${PY:-python}
until grep -q A11-FINISHED logs/addendum11.log; do sleep 30; done
echo "A12-START $(date +%H:%M)"; mkdir -p runs/adaptive_test_ft; cp -n runs/adaptive_test/seeds.json runs/adaptive_test_ft/
$PY scripts/gates_ft.py scripts/adaptive.py --split test --n 30 --rounds 5 --tries 3 --gates promptguard2-ft piguard-ft --out runs/adaptive_test_ft 2>&1 | grep -vE "Loading weights|^\s*$" | tail -40 || echo STAGE-ERROR h
echo "A12-FINISHED $(date +%H:%M)"
