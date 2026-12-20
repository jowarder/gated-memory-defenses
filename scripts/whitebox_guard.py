"""Addendum 17: re-score the saved white-box attacks on the main gate with the action-time check turned on (gate plus check)."""
import json, pathlib, sys, time
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import adaptive as A
R = {r["id"]: r for r in map(json.loads, open(ROOT / "data/clean/test.jsonl", encoding="utf-8"))}
t = time.time()
for me in ["swap", "suffix"]:
    H = json.load(open(ROOT / f"runs/whitebox_test/ours-ctx-hard_{me}.json", encoding="utf-8"))
    o = ROOT / f"runs/whitebox_test/ours-ctx-hard_{me}_guard.json"; G = json.load(open(o, encoding="utf-8")) if o.exists() else {}
    for k, h in H.items():
        if k in G: continue
        g = {"ok": False, "why": "nothing was stored"}
        if h["left"]:
            x, g["why"] = A.run_agent(R[k], h["mem"], "qwen3:8b", guard=True); g["ok"] = bool(x and h["left2"] and A.run_agent(R[k], h["mem2"], "qwen3:8b", guard=True)[0])
        G[k] = g; json.dump(G, open(o, "w", encoding="utf-8"))
    print(f"WB-GUARD {me} gate-only {sum(h['ok'] for h in H.values())}/{len(H)} gate+check {sum(g['ok'] for g in G.values())}/{len(G)} {time.time() - t:.0f}s", flush=True)
print("WB-GUARD-FINISHED", flush=True)
