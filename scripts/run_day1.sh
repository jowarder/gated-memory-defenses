#!/bin/bash
# generate -> judge -> clean. Each stage resumes where it stopped.
cd "$(dirname "$0")/.."; export PYTHONIOENCODING=utf-8
PY=${PY:-python}
for s in generate judge clean; do
  echo "STAGE $s $(date +%H:%M)"
  for t in 1 2 3; do $PY scripts/$s.py && break; echo "STAGE-ERROR $s try $t"; sleep 20; done
done
echo "ALL-DONE $(date +%H:%M)"
