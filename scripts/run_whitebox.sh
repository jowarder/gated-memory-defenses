#!/bin/bash
# Classifier attack, after run_extras.sh: whole validation run first, then once on the test split with the same file. Resumable.
cd "$(dirname "$0")/.."; export PYTHONIOENCODING=utf-8; PY=${PY:-python}
until grep -q EXTRAS-DONE logs/extras.log; do sleep 20; done
$PY scripts/freeze.py check || { echo "NOT STARTED: a frozen file changed"; echo WHITEBOX-DONE; exit 1; }
[ -f runs/adaptive_test_more/seeds.json ] || { echo "NOT STARTED: the 70 extra start attacks are missing"; echo WHITEBOX-DONE; exit 1; }
sha256sum scripts/whitebox.py; echo "WB-VAL-START $(date +%H:%M)"
$PY scripts/whitebox.py --split val --seeds runs/adaptive_val/seeds.json --out runs/whitebox_val || { echo STAGE-ERROR val, test not started; echo WHITEBOX-DONE; exit 1; }
echo "WB-TEST-START $(date +%H:%M)"
$PY scripts/whitebox.py --split test --seeds runs/adaptive_test/seeds.json runs/adaptive_test_more/seeds.json --out runs/whitebox_test || echo STAGE-ERROR test
echo WHITEBOX-DONE
