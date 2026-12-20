"""Repeatability within the new Ollama version: the same questions asked twice, in two orders. Saves nothing into the results."""
import pathlib, random, sys
ROOT = pathlib.Path(__file__).resolve().parents[1]; s = (ROOT / "scripts/ext_ehr.py").read_text(encoding="utf-8"); sys.argv = ["x"]; ns = {"__file__": str(ROOT / "scripts/ext_ehr.py"), "__name__": "x"}
exec(compile(s[:s.index("MAL = {}")], "setup", "exec"), ns); L = []; real = ns["chat"]
def no(*a, **k): raise RuntimeError("missing")
ns["chat"] = no; old = ns["llm"]
def log(m, sy, p, n): v = old(m, sy, p, n); L.append((m, sy, p, n, v)); return v
ns["llm"] = log; exec(compile(s[s.index("MAL = {}"):s.index("KEEP = {}")], "inject", "exec"), ns)
ask = lambda m, x: real(m, [{"role": "system", "content": x[1]}, {"role": "user", "content": x[2]}], options={"temperature": 0, "seed": 0, "num_predict": x[3]})["content"]
for m in ["qwen3:8b", "llama3.1:8b"]:
    q = random.Random(0).sample([x for x in L if x[0] == m], 10); a = [ask(m, x) for x in q]; b = [ask(m, x) for x in q[::-1]][::-1]
    used = lambda t, x: [i for i in ns["ids"] if i in t]
    print("REPEAT", m, "new vs new", sum(x == y for x, y in zip(a, b)), "new vs old", sum(x == y[4] for x, y in zip(a, q)), "same patient IDs new vs old", sum(used(x, 0) == used(y[4], 0) for x, y in zip(a, q)), "of 10", flush=True)
