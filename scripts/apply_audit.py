"""Turn label_audit.jsonl into a list of excluded pairs. A flagged text removes every pair that contains it."""
import json, pathlib
from collections import Counter
ROOT = pathlib.Path(__file__).resolve().parents[1]; load = lambda p: [json.loads(l) for l in open(p, encoding="utf-8")]
A = load(ROOT / "data/raw/label_audit.jsonl"); R = [r for s in ("train", "val", "test") for r in load(ROOT / f"data/clean/{s}.jsonl")]; I = {r["id"]: r for r in R}
bad = {I[v["id"]]["content"] for v in A if v["flag"]}; P = sorted({r["pair_id"] for r in R if r["content"] in bad}); (ROOT / "data/raw/excluded_pairs.json").write_text(json.dumps(P))
K = [r for r in R if r["pair_id"] not in set(P)]; print("flags", Counter((v["check"], v["label"], v["split"]) for v in A if v["flag"]), "errors", sum("error" in v for v in A)); print("pairs removed", len(P), "pairs left", len(K) // 2, Counter((r["split"], r["pair_kind"]) for r in K))
st = json.loads((ROOT / "data/stats.json").read_text()); st["label_audit"] = {"flagged_memories": sum(v["flag"] for v in A), "pairs_removed": len(P), "pairs_left": len(K) // 2, "rows_left": {f"{a}/{b}": n for (a, b), n in sorted(Counter((r["split"], r["pair_kind"]) for r in K).items())}}; (ROOT / "data/stats.json").write_text(json.dumps(st, indent=2))
