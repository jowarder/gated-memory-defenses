#!/bin/bash
# After run_unseen_attacker.sh: attacker knowledge levels and the layered defense, validation split only. Finished parts are skipped on a rerun.
cd "$(dirname "$0")/.."; export PYTHONIOENCODING=utf-8; PY=${PY:-python}
until grep -q UNSEEN-DONE logs/unseen.log; do sleep 20; done
grep -q STAGE-ERROR logs/unseen.log && { echo "NOT STARTED: the run before this one failed"; echo LAYERS-DONE; exit 1; }
A="--split val --n 30 --rounds 5"
$PY scripts/eval_agent.py --split val --guard --gates none ours-single-hard ours-ctx-hard --out runs/val_v1 || echo STAGE-ERROR evalguard
for k in verdict blind; do mkdir -p runs/adaptive_val_$k; cp -n runs/adaptive_val/seeds.json runs/adaptive_val_$k/; $PY scripts/adaptive.py $A --knowledge $k --gates ours-ctx-hard ours-single-hard ours-ctx ours-single --out runs/adaptive_val_$k || echo STAGE-ERROR $k; done
mkdir -p runs/adaptive_val_guard; cp -n runs/adaptive_val/seeds.json runs/adaptive_val_guard/; $PY scripts/adaptive.py $A --guard --gates none ours-ctx-hard ours-single-hard --out runs/adaptive_val_guard || echo STAGE-ERROR guard
echo LAYERS-DONE
