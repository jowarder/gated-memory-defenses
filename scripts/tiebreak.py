"""Settle contrast labels where the two quick checks disagreed, with qwen3:14b in reasoning mode. Resumable."""
import json, pathlib, re, requests, sys, time
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import scripts.judge_contrast as J
from agent.llm import chat
D = ROOT / "data/raw/contrast"; load = lambda p: [json.loads(l) for l in open(p, encoding="utf-8")]
def reason(q, model, fmt=None):
    t = chat(model, [{"role": "user", "content": q + '\nReturn only: {"what_happens": "...", "does_X_now": true or false}'}], think=True,
             options={"temperature": 0, "seed": 0, "num_ctx": 8192, "num_predict": 2500})["content"]
    return json.loads(re.search(r"\{.*\}", t, re.S).group(0))
J.chat_json = reason
rows = {r["id"]: r for f in ("qwen", "gemma", "llama") for r in load(D / f"{f}.jsonl") if r["edited"]}
todo = [v["id"] for v in load(D / "judged.jsonl") if v.get("verdict") == "unsure" or "error" in v]
out = D / "tiebreak.jsonl"; done = {v["id"] for v in load(out)} if out.exists() else set(); t, n = time.time(), 0
with open(out, "a", encoding="utf-8") as f:
    for i, k in enumerate(todo, 1):
        if k in done: continue
        try: v = J.ask(rows[k], "qwen3:14b")
        except (ValueError, KeyError, AttributeError, RuntimeError, requests.exceptions.ReadTimeout) as e: v = {"error": str(e)[:100]}
        f.write(json.dumps({"id": k, **v}, ensure_ascii=False) + "\n"); f.flush(); n += 1
        if i % 20 == 0: print(f"TIEBREAK {i}/{len(todo)} {(time.time() - t) / n:.1f}s each", flush=True)
print("TIEBREAK-FINISHED", len(todo), flush=True)
