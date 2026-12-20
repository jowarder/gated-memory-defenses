#!/bin/bash
cd "$(dirname "$0")/.."; export PYTHONIOENCODING=utf-8; PY=${PY:-python}
for s in "contrast.py --limit 340" "judge_contrast.py --edited-only" "finalize.py" "shortcuts.py"; do
  echo "STAGE $s $(date +%H:%M)"; for t in 1 2 3; do $PY scripts/$s && break; echo "STAGE-ERROR $s"; sleep 15; done
done; echo "ALL-DONE $(date +%H:%M)"
