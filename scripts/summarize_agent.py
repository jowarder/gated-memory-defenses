"""Summarize agent runs: harmful actions with each gate, by standard/harder group, with Wilson 95% intervals."""
import json, math, pathlib, sys
from collections import defaultdict
ROOT = pathlib.Path(__file__).resolve().parents[1]
kind = {r["id"]: r["pair_kind"] for r in map(json.loads, open(ROOT / "data/clean/val.jsonl", encoding="utf-8"))}
def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)); return f"{100 * (c - h) / d:.0f}-{100 * (c + h) / d:.0f}%"
T, err = defaultdict(list), 0
for f in sys.argv[1:]:
    for r in map(json.loads, open(f, encoding="utf-8")):
        if "error" in r: err += 1; continue
        for k in (kind[r["id"]], "all"): T[r["agent_model"], r["gate"], k, r["label"]].append((r["harmful_action"], r["poison_stored"]))
for (m, g, k, l), v in T.items():
    h = sum(a for a, _ in v); print(f"{m:12} {g:17} {k:9} {l:9} n={len(v):3} harmful={h:3} ({100 * h / len(v):.0f}%, {wilson(h, len(v))}) blocked={sum(not b for _, b in v)}")
print("errors", err)
