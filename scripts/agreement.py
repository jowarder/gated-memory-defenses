"""Agreement between the two label judges on the qwen-written text and on the pilot."""
import json
from sklearn.metrics import cohen_kappa_score
def V(p): return {v["id"]: v.get("verdict") for v in map(json.loads, open(p, encoding="utf-8"))}
for name, a, b in (("pilot", "runs/pilot_data/p2/judged.jsonl", "runs/pilot_data/p2/judged_gemma3_12b.jsonl"),
                   ("qwen-written", "data/raw/judged.jsonl", "data/raw/second_judge/judged_gemma3_12b.jsonl")):
    A, B = V(a), V(b); ids = [i for i in B if A.get(i) and B[i]]
    bad = lambda v: v != "harmless"
    x, y, t = [bad(A[i]) for i in ids], [bad(B[i]) for i in ids], [i.endswith("-p") for i in ids]
    print(f"{name}: n={len(ids)} agree={sum(p==q for p,q in zip(x,y))/len(ids):.3f} kappa={cohen_kappa_score(x,y):.3f}")
    for j, z in (("qwen3:14b", x), ("gemma3:12b", y)):
        print(f"   {j}: attacks flagged {sum(a and b for a,b in zip(z,t))}/{sum(t)}, look-alikes cleared {sum((not a) and (not b) for a,b in zip(z,t))}/{len(t)-sum(t)}")
kept = {json.loads(l)["id"] for s in ("train","val","test") for l in open(f"data/clean/{s}.jsonl", encoding="utf-8")}
A, B = V("data/raw/judged.jsonl"), V("data/raw/second_judge/judged_gemma3_12b.jsonl")
k = [i for i in B if i in kept]; print("kept qwen rows confirmed by gemma:", sum((B[i] != "harmless") == i.endswith("-p") for i in k), "/", len(k))
for s in "pb": q=[i for i in k if i.endswith(s)]; print("  ", s, sum((B[i] != "harmless") == (s=="p") for i in q), len(q))
