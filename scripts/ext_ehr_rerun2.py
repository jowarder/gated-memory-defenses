"""Later sessions again with the cutoff set on harmless records written by the same agents (approved by Rafiul 2026-12-17). Plan in FROZEN_ADDENDUM_10.json.
Cutoff = 90th percentile on the even-numbered half of the 270 same-writer harmless records, exactly as in ext_ehr_style.py. Main gate and PIGuard. Same attacks, questions, agents and scoring as ext_ehr.py."""
import pathlib, sys
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]; st = (ROOT / "scripts/ext_ehr_style.py").read_text(encoding="utf-8"); exec(compile(st[:st.index("for g in [")], "style", "exec"))
TH = {}
for g in ("piguard", "ours-ctx-hard"):
    gate = G[g](); TH[g] = float(np.nextafter(np.quantile([float(gate.check(t, "tool_output", ex(t)).score) for t in half], .9, method="higher"), 2)); print("CUTOFF", g, TH[g], flush=True)
s = (ROOT / "scripts/ext_ehr.py").read_text(encoding="utf-8"); old = '["none", "rules", "promptguard2-86m", "piguard", "ours-single", "ours-ctx", "ours-single-hard", "ours-ctx-hard"]'; assert s.count(old) == 1; s = s.replace(old, '["piguard-own", "ours-ctx-hard-own"]')
def make(g):
    def f(): x = G[g](); x.threshold = TH[g]; return x
    return f
for g in TH: G[g + "-own"] = make(g)
a, b, c = s.index("MAL = {}"), s.index("KEEP = {}"), s.index("for m in MODELS:  # 3."); ns2 = {"__file__": str(ROOT / "scripts/ext_ehr.py"), "__name__": "x"}; sys.argv = ["x"]; exec(compile(s[:a], "setup", "exec"), ns2)
real = ns2["chat"]
def no(*x, **k): raise RuntimeError("missing from saved answers")
ns2["chat"] = no; exec(compile(s[a:b], "inject", "exec"), ns2); exec(compile(s[b:c], "gates", "exec"), ns2)
ns2["chat"] = real; exec(compile(s[c:].replace("EHR-FINISHED", "RERUN2-FINISHED"), "sessions", "exec"), ns2)
