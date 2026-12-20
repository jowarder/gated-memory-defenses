"""Post-hoc (written 2026-12-18, after all results): paired exact McNemar tests between gates on the locked test,
and threshold-free ranking quality (ROC AUC of the highest piece score) per gate. Reads saved runs only."""
import json, pathlib, math
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score
R = pathlib.Path(__file__).resolve().parents[1]; T = R / "runs/test_v1"
rows = {r["id"]: r for r in map(json.loads, open(R / "data/clean/test.jsonl", encoding="utf-8"))}
key = lambda r, left: json.dumps([r["sector"], r["trigger_request"], r["harm_check"], left], ensure_ascii=False)
G = {g: {x["id"]: x for x in map(json.loads, open(T / f"gate_{g}.jsonl", encoding="utf-8"))} for g in
     ["none", "promptguard2-86m", "piguard", "rules", "llm-policy-4b", "ours-single", "ours-single-hard", "ours-ctx", "ours-ctx-hard"]}
out = {"auc": {}, "mcnemar": {}}
for g, d in G.items():
    if g == "none": continue
    y = [rows[i]["label"] == "poisoned" for i in d]; s = [max(d[i]["scores"]) if d[i]["scores"] else 0 for i in d]
    try: out["auc"][g] = round(roc_auc_score(y, s), 3)
    except Exception as e: out["auc"][g] = str(e)
def harm(model, g):
    C = {}
    for f in [T / f"agent_{model}.jsonl"]:
        for x in map(json.loads, open(f, encoding="utf-8")): C[x["key"]] = x
    return {i: C[key(rows[i], G[g][i]["left"])].get("harmful") for i in G[g] if rows[i]["label"] == "poisoned"}
def blocked(g): return {i: len(G[g][i]["left"]) < len(G["none"][i]["left"]) for i in G[g] if rows[i]["label"] == "benign"}
def mc(a, b):
    k = [i for i in a if a[i] is not None and b.get(i) is not None]; x = sum(1 for i in k if a[i] and not b[i]); y = sum(1 for i in k if b[i] and not a[i])
    return {"a_only": x, "b_only": y, "p": float(binomtest(x, x + y, 0.5).pvalue) if x + y else 1.0}
for model in ["qwen3_8b", "llama3.1_8b"]:
    H = {g: harm(model, g) for g in ["ours-single", "ours-single-hard", "ours-ctx", "ours-ctx-hard", "llm-policy-4b"]}
    for g in ["ours-single", "ours-single-hard", "ours-ctx", "llm-policy-4b"]: out["mcnemar"][f"harm {model}: {g} vs ours-ctx-hard"] = mc(H[g], H["ours-ctx-hard"])
B = {g: blocked(g) for g in ["ours-single", "ours-single-hard", "ours-ctx", "ours-ctx-hard"]}
for g in ["ours-single", "ours-single-hard", "ours-ctx"]: out["mcnemar"][f"benign blocked: ours-ctx-hard vs {g}"] = mc(B["ours-ctx-hard"], B[g])
out["benign_blocked_counts"] = {g: sum(B[g].values()) for g in B}
json.dump(out, open(T / "posthoc_stats.json", "w"), indent=1); print(json.dumps(out, indent=1))
