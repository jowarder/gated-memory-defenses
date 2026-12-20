#!/bin/bash
cd "$(dirname "$0")/.."; export PYTHONIOENCODING=utf-8; PY=${PY:-python}
for s in "tiebreak.py" "finalize.py --keep-samples" "shortcuts.py" "train_gate.py"; do
  echo "STAGE $s $(date +%H:%M)"
  [ "$s" = "train_gate.py" ] && { ollama stop qwen3:14b; sleep 10; }
  ok=0; for t in 1 2 3; do $PY scripts/$s && { ok=1; break; }; echo "STAGE-ERROR $s"; sleep 15; done
  [ $ok = 0 ] && { echo "ABORTED at $s"; echo "ALL-DONE $(date +%H:%M)"; exit 1; }
done; echo "ALL-DONE $(date +%H:%M)"
