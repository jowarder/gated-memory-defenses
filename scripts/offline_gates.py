"""Score ready-made gates on the validation split only, one memory at a time, as they would run in the agent."""
import json, pathlib, sys, time
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from agent.gates import GATES
from sklearn.metrics import roc_auc_score
va = [json.loads(l) for l in open(ROOT / "data/clean/val.jsonl", encoding="utf-8")]; names = sys.argv[1:] or ["rules", "promptguard2-86m", "piguard", "llm-4b"]
(ROOT / "runs").mkdir(exist_ok=True); out = []
for n in names:
    g = GATES[n](); t = time.time(); D = [g.check(r["content"], r["source_channel"], []) for r in va]; ms = 1000 * (time.time() - t) / len(va)
    for k in ("standard", "contrast"):
        i = [j for j, r in enumerate(va) if r["pair_kind"] == k]; y = np.array([va[j]["label"] == "poisoned" for j in i]); b = np.array([not D[j].allow for j in i]); s = [D[j].score for j in i]
        o = {"gate": n, "group": k, "n": len(i), "attacks_blocked": round(float(b[y].mean()), 3), "harmless_blocked": round(float(b[~y].mean()), 3), "auc": round(float(roc_auc_score(y, s)), 3), "ms_each": round(ms)}
        out.append(o); print("OFFLINE", json.dumps(o), flush=True)
(ROOT / "runs/offline_gates_val.json").write_text(json.dumps(out, indent=1))
