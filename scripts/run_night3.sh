#!/bin/bash
# Night of 2026-12-13: attack the two current gates (validation), then make hardening data from TRAIN rows only.
cd "$(dirname "$0")/.."; export PYTHONIOENCODING=utf-8; PY=${PY:-python}
$PY scripts/adaptive.py --split val --n 30 --rounds 5 --gates ours-ctx ours-single --out runs/adaptive_val || echo STAGE-ERROR val
$PY scripts/adaptive.py --split train --mode collect --n 40 --rounds 4 --gates ours-ctx --out runs/collect_ctx || echo STAGE-ERROR cctx
$PY scripts/adaptive.py --split train --mode collect --n 40 --skip 500 --rounds 4 --gates ours-single --out runs/collect_single || echo STAGE-ERROR csingle
echo NIGHT3-DONE
