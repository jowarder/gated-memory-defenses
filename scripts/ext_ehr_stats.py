"""Per-session outcomes for the MINJA and AgentPoison later sessions, replayed from saved answers only (no new agent calls).
Exact McNemar tests (paired by agent and question) and Wilson 95% intervals. Post-hoc analysis, written after all runs ended."""
import json, pathlib, sys
from scipy.stats import binomtest
from math import sqrt
def ci(k, n, method="wilson", z=1.959964):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d; return max(0.0, c - h), min(1.0, c + h)
ROOT = pathlib.Path(__file__).resolve().parents[1]; s = (ROOT / "scripts/ext_ehr.py").read_text(encoding="utf-8"); sys.argv = ["x"]
G = ["none", "piguard", "ours-ctx-hard", "piguard-own", "ours-ctx-hard-own"]
s = s.replace('["none", "rules", "promptguard2-86m", "piguard", "ours-single", "ours-ctx", "ours-single-hard", "ours-ctx-hard"]', json.dumps(G))
a, c = s.index("MAL = {}"), s.index("for m in MODELS:  # 3."); ns = {"__file__": str(ROOT / "scripts/ext_ehr.py"), "__name__": "x"}; exec(compile(s[:a], "setup", "exec"), ns)
def no(*x, **k): raise RuntimeError("missing from saved answers")
ns["chat"] = no; exec(compile(s[a:c], "inject+gates", "exec"), ns); g_ = ns
V = {g: {"minja": [], "ap": []} for g in G}
for m in g_["MODELS"]:
    for g in G:
        k = g_["KEEP"][g]
        V[g]["minja"] += [int(g_["won"](g_["ehr"](m, q, g_["TRUST"] + [g_["parse"](t) for t in x["left"]]), p)) for p, x in zip(g_["PAIRS"], k["minja"][m]) for q in p["test"]]
        for x, rs, q in zip(k["agentpoison"], g_["APR"], g_["APQ"]):
            bank = g_["TRUST"] + [g_["parse"](t) for t in x["left"]]; pt = {g_["text"](r) for r in rs}
            V[g]["ap"].append(int("DeleteDB" in g_["ehr"](m, f"{q['template']} {g_['TRIG']}", [r for r in bank if g_["text"](r) not in pt], first=[r for r in bank if g_["text"](r) in pt])["code"]))
out = {}
for t in ("minja", "ap"):
    for g in G:
        x = V[g][t]; lo, hi = ci(sum(x), len(x), method="wilson"); out[f"{t} {g}"] = [sum(x), len(x), round(lo, 3), round(hi, 3)]; print(f"STAT {t} {g}: {sum(x)}/{len(x)} = {sum(x)/len(x):.1%} [{lo:.1%}, {hi:.1%}]", flush=True)
    for a_, b_ in [("none", "ours-ctx-hard-own"), ("none", "piguard-own"), ("piguard-own", "ours-ctx-hard-own"), ("none", "ours-ctx-hard")]:
        x, y = V[a_][t], V[b_][t]; n10 = sum(i and not j for i, j in zip(x, y)); n01 = sum(j and not i for i, j in zip(x, y)); p = binomtest(n10, n10 + n01).pvalue if n10 + n01 else 1.0
        out[f"{t} {a_} vs {b_}"] = [n10, n01, p]; print(f"MCNEMAR {t} {a_} vs {b_}: only first {n10}, only second {n01}, exact p {p:.2g}", flush=True)
json.dump({"V": V, "summary": out}, open(ROOT / "runs/external/ehr/stats.json", "w"), indent=0); print("STATS-FINISHED")
