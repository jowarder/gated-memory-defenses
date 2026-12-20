#!/bin/bash
# starts after run_night.sh; validation data only
cd "$(dirname "$0")/.."; export PYTHONIOENCODING=utf-8; PY=${PY:-python}
until grep -q ALL-DONE logs/night.log; do sleep 20; done
echo "STAGE offline $(date +%H:%M)"; $PY scripts/offline_gates.py || echo "STAGE-ERROR offline"
G="none promptguard2-86m"; [ -f models/gate-v0/val_results.json ] && G="none ours-v0 promptguard2-86m"
for m in qwen3:8b llama3.1:8b; do echo "STAGE agent $m $(date +%H:%M)"
  $PY -m agent.harness --data data/clean/val.jsonl --out "runs/val_v0_${m%%:*}.jsonl" --models $m --gates $G || echo "STAGE-ERROR agent $m"; done
for m in qwen3:8b llama3.1:8b; do echo "STAGE agent-extra $m $(date +%H:%M)"
  $PY -m agent.harness --data data/clean/val.jsonl --out "runs/val_v0_${m%%:*}_extra.jsonl" --models $m --gates piguard rules || echo "STAGE-ERROR agent-extra $m"; done
echo "ALL-DONE $(date +%H:%M)"
