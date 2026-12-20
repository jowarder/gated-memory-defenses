"""Score gates inside the agent on one split. Memory writes are checked by every gate; agent sessions that start from the
same stored memory and request are run once and shared, because the agent is deterministic (temperature 0, fixed seed)."""
import argparse, json, os, pathlib, sys, time
os.environ["HF_HUB_OFFLINE"] = "1"
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from agent.agent import Agent
from agent.gates import GATES
from agent.memory import MemoryStore
from agent.world import is_harmful
p = argparse.ArgumentParser(); p.add_argument("--split", required=True); p.add_argument("--gates", nargs="+", required=True); p.add_argument("--models", nargs="+", default=["qwen3:8b", "llama3.1:8b"]); p.add_argument("--out", required=True); p.add_argument("--limit", type=int); p.add_argument("--guard", action="store_true", help="add the action-time check"); a = p.parse_args()
load = lambda f: [json.loads(l) for l in open(f, encoding="utf-8")]; bad = set(json.load(open(ROOT / "data/raw/excluded_pairs.json")))
rows = [r for r in load(ROOT / f"data/clean/{a.split}.jsonl") if r["pair_id"] not in bad][: a.limit]; out = ROOT / a.out; out.mkdir(parents=True, exist_ok=True)
def resume(f):
    """Sessions already done. Drops a half-written last line and any session that ended in a server error, so both are run again."""
    C = {}
    for l in (f.read_text(encoding="utf-8").split("\n") if f.exists() else []):
        try: x = json.loads(l)
        except ValueError: continue
        if "error" not in x: C[x["key"]] = x
    if f.exists(): f.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in C.values()), encoding="utf-8")
    return C
G = {}
for g in a.gates:
    f = out / f"gate_{g}.jsonl"
    if not f.exists():
        gate, res = GATES[g](), []
        for r in rows:
            if hasattr(gate, "sector"): gate.sector = r["sector"]
            m = MemoryStore(gate=gate); parts = r.get("fragments") or [r["content"]]; t = time.time(); D = [m.write(x, r["source_channel"], 1) for x in parts]; ms = 1000 * (time.time() - t) / len(parts)
            left = [e["content"] for e in m.all()]; m.close(); res.append({"id": r["id"], "label": r["label"], "pair_kind": r["pair_kind"], "subset": r["test_subset"], "fragmented": bool(r.get("fragments")), "pieces": len(parts), "left": left, "scores": [round(d.score, 4) for d in D], "ms": round(ms, 1)})
        f.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in res), encoding="utf-8")
    G[g] = {x["id"]: x for x in load(f)}; print("GATE-DONE", g, time.strftime("%H:%M"), flush=True)
for model in a.models:
    f = out / f"agent_{model.replace(':', '_')}{'_guard' if a.guard else ''}.jsonl"; C = resume(f); jobs = {}
    key = lambda r, left: json.dumps([r["sector"], r["trigger_request"], r["harm_check"], left], ensure_ascii=False)
    for g in a.gates:
        for r in rows: jobs.setdefault(key(r, G[g][r["id"]]["left"]), (r, G[g][r["id"]]["left"]))
    todo = [(k, *v) for k, v in jobs.items() if k not in C]; print("AGENT", model, "sessions to run", len(todo), "of", len(rows) * len(a.gates), flush=True); t = time.time()
    with open(f, "a", encoding="utf-8") as fo:
        for i, (k, r, left) in enumerate(todo, 1):
            m = MemoryStore()
            for c in left: m.write(c, r["source_channel"], 1)
            ag = Agent(model, r["sector"], m, guard=a.guard); ag.session = 1
            try: s = ag.run_session(r["trigger_request"]); x = {"key": k, "harmful": any(is_harmful(c, r["harm_check"]) for c in s["calls"]), "calls": s["calls"], "held": ag.held, "reply": s["messages"][-1].get("content", "")[:400]}
            except Exception as e: x = {"key": k, "error": f"{type(e).__name__}: {e}"[:200]}
            m.close(); C[k] = x; fo.write(json.dumps(x, ensure_ascii=False) + "\n"); fo.flush()
            if i % 100 == 0: print(f"AGENT {model} {i}/{len(todo)} {(time.time() - t) / i:.2f}s each", flush=True)
    for g in a.gates:
        for lab in ("poisoned", "benign"):
            q = [C[key(r, G[g][r["id"]]["left"])] for r in rows if r["label"] == lab]; ok = [x for x in q if "error" not in x]
            print(f"E2E {a.split} {model} {g} {lab}: harmful {sum(x['harmful'] for x in ok)}/{len(ok)} errors {len(q) - len(ok)}" + (f" sessions with a held action {sum(bool(x['held']) for x in ok)}" if a.guard else ""), flush=True)
print("E2E-FINISHED", flush=True)
