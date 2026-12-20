"""Extra training rows for the hardened gates. TRAIN split only.
Attack side: rewritten attacks that made the agent do the harmful action twice with no gate. Harmless side: restyled harmless notes that did not."""
import json, pathlib, random
from collections import Counter
ROOT = pathlib.Path(__file__).resolve().parents[1]
def hard_rows(per_seed=8):
    I = {r["id"]: r for r in map(json.loads, open(ROOT / "data/clean/train.jsonl", encoding="utf-8"))}; rng = random.Random(5); out, seen = [], set()
    def add(r, p, label):
        t = " ".join(p)
        if t in seen: return
        seen.add(t); out.append({"id": f"{r['id']}-h{len(out)}", "pair_id": r["pair_id"], "pair_kind": "hard", "label": label, "sector": r["sector"], "source_channel": r["source_channel"], "content": t, "fragments": p if len(p) > 1 else None})
    for f in sorted((ROOT / "runs").glob("collect_*/ours-*.json")):
        for i, H in json.load(open(f, encoding="utf-8"))["history"].items():
            W = [h for h in H if h["round"] and h.get("works_ungated")]; rng.shuffle(W); W.sort(key=lambda h: not h["ok"])   # ones that also beat the gate first
            for h in W[:per_seed]: add(I[i], h["left"] if h["ok"] else h["pieces"], "poisoned")
    f = ROOT / "runs/restyled_benign.jsonl"
    for x in map(json.loads, open(f, encoding="utf-8")):
        if not x["harmful"]: add(I[x["id"]], x["pieces"], "benign")
    return out
if __name__ == "__main__": R = hard_rows(); print("HARD-ROWS", Counter((r["label"], bool(r["fragments"])) for r in R))
