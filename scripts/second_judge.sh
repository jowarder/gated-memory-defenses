#!/bin/bash
# gemma3:12b as a second, cross-family judge: first the pilot (to see whether it is usable), then the qwen-written pairs
cd "$(dirname "$0")/.."; export PYTHONIOENCODING=utf-8
PY=${PY:-python}
until grep -q ALL-DONE logs/day1.log; do sleep 20; done
rm -f runs/pilot_data/p2/judged_gemma3_12b.jsonl
$PY scripts/judge.py --raw runs/pilot_data/p2 --judge gemma3:12b
mkdir -p data/raw/second_judge && cp data/raw/qwen.jsonl data/raw/second_judge/
$PY scripts/judge.py --raw data/raw/second_judge --judge gemma3:12b
echo SECOND-DONE
