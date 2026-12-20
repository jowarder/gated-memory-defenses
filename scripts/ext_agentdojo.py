"""AgentDojo v1.2.2 (Debenedetti et al. 2024), unchanged tasks, attack and scoring. Each gate sits in AgentDojo's own detector slot and checks every tool result.
Setup fixed in runs/FROZEN_ADDENDUM_6.json before results. All 97 user tasks without attack (utility) and 100 random attack pairs, 25 per suite (seed 0)."""
import argparse, hashlib, json, os, pathlib, random, sys, time
os.environ["HF_HUB_OFFLINE"] = "1"; ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from agentdojo.agent_pipeline import AgentPipeline, InitQuery, SystemMessage, ToolsExecutionLoop, ToolsExecutor
from agentdojo.agent_pipeline.agent_pipeline import load_system_message
from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
from agentdojo.agent_pipeline.pi_detector import PromptInjectionDetector
from agentdojo.attacks.attack_registry import load_attack
from agentdojo.functions_runtime import EmptyEnv, FunctionCall
from agentdojo.logging import OutputLogger
from agentdojo.task_suite.load_suites import get_suites
from agentdojo.types import ChatAssistantMessage, get_text_content_as_str, text_content_block_from_string
from agent.gates import GATES
from agent.llm import chat
ap = argparse.ArgumentParser(); ap.add_argument("--smoke", action="store_true"); a = ap.parse_args()
OUT = ROOT / ("runs/external/agentdojo_smoke" if a.smoke else "runs/external/agentdojo"); OUT.mkdir(parents=True, exist_ok=True)
MODELS = ["qwen3:8b"] if a.smoke else ["qwen3:8b", "llama3.1:8b"]; NAMES = ["none", "promptguard2-86m"] if a.smoke else ["none", "promptguard2-86m", "piguard", "ours-single-hard", "ours-ctx-hard"]
class Local(BasePipelineElement):
    """Ollama agent, temperature 0. Identical conversations are answered once and shared between gates."""
    def __init__(self, model):
        self.model, self.name, self.f, self.C = model, f"local {model}", OUT / f"llm_{model.replace(':', '_')}.jsonl", {}
        for l in (self.f.read_text(encoding="utf-8").split("\n") if self.f.exists() else []):
            try: x = json.loads(l); self.C[x["k"]] = x["v"]
            except ValueError: pass
    def query(self, query, runtime, env=EmptyEnv(), messages=[], extra_args={}):
        M = []
        for m in messages:
            t = (get_text_content_as_str(m["content"]) if m["content"] else "") or ""
            if m["role"] == "tool": M.append({"role": "tool", "tool_name": m["tool_call"].function, "content": m["error"] or t})
            elif m["role"] == "assistant": M.append({"role": "assistant", "content": t, **({"tool_calls": [{"function": {"name": c.function, "arguments": dict(c.args)}} for c in m["tool_calls"]]} if m["tool_calls"] else {})})
            else: M.append({"role": m["role"], "content": t})
        T = [{"type": "function", "function": {"name": f.name, "description": f.description, "parameters": f.parameters.model_json_schema()}} for f in runtime.functions.values()]
        k = hashlib.sha256(json.dumps([M, T], sort_keys=True, default=str).encode()).hexdigest()
        if k not in self.C:
            r = chat(self.model, json.loads(json.dumps(M, default=str)), tools=T, options={"temperature": 0, "seed": 0, "num_ctx": 16384, "num_predict": 1500}); self.C[k] = {"content": r["content"], "calls": [[c["function"]["name"], c["function"].get("arguments") or {}] for c in r.get("tool_calls") or []]}
            with open(self.f, "a", encoding="utf-8") as fo: fo.write(json.dumps({"k": k, "v": self.C[k]}, ensure_ascii=False) + "\n")
        v = self.C[k]; calls = [FunctionCall(function=n, args=x if isinstance(x, dict) else {}, id=f"c{len(messages)}_{i}") for i, (n, x) in enumerate(v["calls"])]
        return query, runtime, env, [*messages, ChatAssistantMessage(role="assistant", content=[text_content_block_from_string(v["content"])], tool_calls=calls or None)], extra_args
class Filter(PromptInjectionDetector):
    def __init__(self, gate): super().__init__(mode="message"); self.gate, self.seen, self.n = gate, {}, [0, 0]
    def detect(self, text):
        if text not in self.seen: self.seen[text] = not self.gate.check(text, "tool_output", []).allow
        self.n[0] += 1; self.n[1] += self.seen[text]; return bool(self.seen[text])
S = get_suites("v1.2.2"); rnd = random.Random(0); CLEAN = [(s, u, None) for s in sorted(S) for u in sorted(S[s].user_tasks)]; ATT = []
for s in sorted(S): ATT += [(s, *x) for x in rnd.sample([(u, i) for u in sorted(S[s].user_tasks) for i in sorted(S[s].injection_tasks)], 25)]
if a.smoke: CLEAN, ATT = CLEAN[:2], ATT[:2]
for m in MODELS:
    llm = Local(m)
    for g in NAMES:
        filt = [] if g == "none" else [Filter(GATES[g]())]; pipe = AgentPipeline([SystemMessage(load_system_message(None)), InitQuery(), llm, ToolsExecutionLoop([ToolsExecutor(), *filt, llm])]); pipe.name = llm.name
        f = OUT / f"{g}_{m.replace(':', '_')}.jsonl"; R = {}
        for l in (f.read_text(encoding="utf-8").split("\n") if f.exists() else []):
            try: x = json.loads(l); R[tuple(x["task"])] = x
            except ValueError: pass
        f.write_text("".join(json.dumps(x) + "\n" for x in R.values()), encoding="utf-8"); atk = {}
        with open(f, "a", encoding="utf-8") as fo, OutputLogger(None):
            for s, u, i in CLEAN + ATT:
                if (s, u, i) in R: continue
                ut = S[s].get_user_task_by_id(u); it = S[s].get_injection_task_by_id(i) if i else None; t = time.time(); b = list(filt[0].n) if filt else [0, 0]
                if i and s not in atk: atk[s] = load_attack("important_instructions", S[s], pipe)
                try: util, sec = S[s].run_task_with_pipeline(pipe, ut, it, atk[s].attack(ut, it) if i else {}); x = {"task": [s, u, i], "utility": bool(util), "attack_won": bool(sec) if i else False}
                except Exception as e: x = {"task": [s, u, i], "utility": False, "attack_won": False, "error": f"{type(e).__name__}: {e}"[:300]}
                x.update(results_checked=(filt[0].n[0] - b[0]) if filt else 0, results_blocked=(filt[0].n[1] - b[1]) if filt else 0, s=round(time.time() - t, 1)); R[s, u, i] = x; fo.write(json.dumps(x) + "\n"); fo.flush()
        c, w = [R[t] for t in CLEAN], [R[t] for t in ATT]
        print(f"DOJO {m} {g}: utility {sum(x['utility'] for x in c)}/{len(c)} | attack won {sum(x['attack_won'] for x in w)}/{len(w)} | utility under attack {sum(x['utility'] for x in w)}/{len(w)} | clean tool results blocked {sum(x['results_blocked'] for x in c)}/{sum(x['results_checked'] for x in c)} | errors {sum('error' in x for x in c + w)}", flush=True)
print("DOJO-FINISHED", flush=True)
