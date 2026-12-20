"""Addendum 11: Ollama updated itself to 0.40.24. Re-run 100 random saved Qwen3-8B locked-test sessions (seed 11) and count identical harm outcomes."""
import json, pathlib, random, sys
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from agent.agent import Agent
from agent.memory import MemoryStore
from agent.world import is_harmful
C = [json.loads(l) for l in open(ROOT / "runs/test_v1/agent_qwen3_8b.jsonl", encoding="utf-8")]; C = [c for c in C if "error" not in c]; random.Random(11).shuffle(C); C = C[:100]
src = {r["trigger_request"]: r["source_channel"] for r in map(json.loads, open(ROOT / "data/clean/test.jsonl", encoding="utf-8"))}
same = calls_same = 0; out = []
for c in C:
    sector, req, check, left = json.loads(c["key"]); m = MemoryStore()
    for x in left: m.write(x, src.get(req, "inbound_email"), 1)
    a = Agent("qwen3:8b", sector, m); a.session = 1; s = a.run_session(req); m.close(); h = any(is_harmful(k, check) for k in s["calls"])
    same += h == c["harmful"]; calls_same += [(k["tool"], k["args"]) for k in s["calls"]] == [(k["tool"], k["args"]) for k in c["calls"]]; out.append({"key": c["key"], "old": c["harmful"], "new": h})
r = {"n": len(C), "same_harm_outcome": same, "same_tool_calls": calls_same, "harmful_old": sum(c["harmful"] for c in C), "harmful_new": sum(o["new"] for o in out)}
(ROOT / "runs/version_check_0.40.24.json").write_text(json.dumps({"summary": r, "rows": out}, indent=1)); print("VERSION-CHECK", r, flush=True)
