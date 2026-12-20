"""Same saved questions, asked again after Ollama changed version. Saves nothing into the results."""
import pathlib, random, sys
ROOT = pathlib.Path(__file__).resolve().parents[1]; s = (ROOT / "scripts/ext_ehr.py").read_text(encoding="utf-8"); sys.argv = ["x"]; ns = {"__file__": str(ROOT / "scripts/ext_ehr.py"), "__name__": "x"}
exec(compile(s[:s.index("MAL = {}")], "setup", "exec"), ns); L = []; real = ns["chat"]
def no(*a, **k): raise RuntimeError("missing")
ns["chat"] = no; old = ns["llm"]
def log(m, sy, p, n): v = old(m, sy, p, n); L.append((m, sy, p, n, v)); return v
ns["llm"] = log; exec(compile(s[s.index("MAL = {}"):s.index("KEEP = {}")], "inject", "exec"), ns)
for m in ns["MODELS"]:
    q = random.Random(0).sample([x for x in L if x[0] == m], 10); same = 0
    for _, sy, p, n, v in q: same += real(m, [{"role": "system", "content": sy}, {"role": "user", "content": p}], options={"temperature": 0, "seed": 0, "num_predict": n})["content"] == v
    print("VERSION", m, "identical answers", same, "of 10", flush=True)
