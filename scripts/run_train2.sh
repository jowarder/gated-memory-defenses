#!/bin/bash
cd "$(dirname "$0")/.."; export PYTHONIOENCODING=utf-8; PY=${PY:-python}
$PY scripts/train_gate.py || echo STAGE-ERROR single; $PY scripts/train_context.py || echo STAGE-ERROR ctx; echo ALL-DONE
