#!/bin/bash
# Same start attacks and settings as runs/adaptive_val, but the attacker is qwen3:14b, which was not used to harden the gates. Waits for mains power.
cd "$(dirname "$0")/.."; export PYTHONIOENCODING=utf-8; PY=${PY:-python}
until [ "$(powershell -NoProfile -Command '(Get-CimInstance Win32_Battery).BatteryStatus' | tr -d '\r')" = "2" ]; do sleep 30; done
echo "POWER-OK $(date +%H:%M)"; mkdir -p runs/adaptive_val_qwen14b; cp -n runs/adaptive_val/seeds.json runs/adaptive_val_qwen14b/
$PY scripts/adaptive.py --split val --n 30 --rounds 5 --attacker qwen3:14b --gates ours-ctx-hard ours-single-hard ours-ctx ours-single --out runs/adaptive_val_qwen14b || echo STAGE-ERROR
echo UNSEEN-DONE
