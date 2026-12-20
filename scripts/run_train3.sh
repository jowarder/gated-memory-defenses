#!/bin/bash
cd "$(dirname "$0")/.."; export PYTHONIOENCODING=utf-8
${PY:-python} scripts/train_context.py || echo STAGE-ERROR ctx; echo ALL-DONE
