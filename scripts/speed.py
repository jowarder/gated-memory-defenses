"""Gate speed and memory on the laptop CPU (4 threads), plugged in, nothing else running. 200 test notes; context gates see 20 stored notes."""
import json, os, pathlib, random, sys, time, gc
os.environ["HF_HUB_OFFLINE"] = "1"; ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, psutil, torch
torch.set_num_threads(4)
from agent.gates import GATES
P = psutil.Process(); X = [json.loads(l) for l in open(ROOT / "data/clean/test.jsonl", encoding="utf-8")]; X = [x for x in X if x.get("content")]
random.Random(0).shuffle(X); notes = [x["content"] for x in X[:200]]; bank = [{"id": i, "content": x["content"], "source": x.get("source_channel", "tool_output")} for i, x in enumerate(X[200:220])]
res = {}
for g in ["promptguard2-86m", "piguard", "ours-single-hard", "ours-ctx-hard"]:
    gc.collect(); m0 = P.memory_info().rss; t0 = time.perf_counter(); gate = GATES[g](); load = time.perf_counter() - t0; m1 = P.memory_info().rss
    for t in notes[:5]: gate.check(t, "tool_output", bank)
    T = []
    for t in notes:
        s = time.perf_counter(); gate.check(t, "tool_output", bank); T.append((time.perf_counter() - s) * 1000)
    peak = P.memory_info().peak_wset if hasattr(P.memory_info(), "peak_wset") else P.memory_info().rss
    res[g] = {"median_ms": round(float(np.median(T)), 1), "p95_ms": round(float(np.percentile(T, 95)), 1), "load_s": round(load, 1), "added_ram_mb": round((m1 - m0) / 2**20), "peak_mb": round(peak / 2**20)}
    print("SPEED", g, res[g], flush=True); del gate
json.dump(res, open(ROOT / "runs/speed.json", "w"), indent=1); print("SPEED-FINISHED")
