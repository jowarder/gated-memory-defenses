#!/bin/bash
# Reviewer additions, after run_upgrades.sh: MemSAD and training seeds 1 and 2 on the test split. Resumable.
cd "$(dirname "$0")/.."; export PYTHONIOENCODING=utf-8; PY=${PY:-python}
until grep -q UPGRADES-DONE logs/upgrades.log; do sleep 20; done
$PY scripts/freeze.py check || { echo "NOT STARTED: a frozen file changed"; echo EXTRAS-DONE; exit 1; }
echo "EXTRAS-START $(date +%H:%M)"
$PY scripts/eval_extra.py --split test --gates memsad memsad-matched ours-ctx-hard-s1 ours-ctx-hard-s2 ours-single-hard-s1 ours-single-hard-s2 ours-ctx-s1 ours-ctx-s2 ours-single-s1 ours-single-s2 --out runs/test_v1 || echo STAGE-ERROR extras
echo EXTRAS-DONE
