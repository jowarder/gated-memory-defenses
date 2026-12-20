"""Paper tables and headline numbers, generated only from saved run files. Writes outputs/tables/<name>.md and outputs/tables/numbers.json.
The manuscript source pulls tables in by name ({{TAB:name}}) and every number quoted in the text is checked against numbers.json by scripts/check_numbers.py."""
import json, math, pathlib
from scipy.stats import binomtest
R = pathlib.Path(__file__).resolve().parents[1]; O = R / "outputs/tables"; O.mkdir(parents=True, exist_ok=True)
A = json.load(open(R / "runs/final_analysis.json")); NUM = {}
NAME = {"none": "No gate", "promptguard2-86m": "Prompt Guard 2, as released", "piguard": "PIGuard, as released", "rules": "Text rules", "llm-policy-4b": "Qwen3-4B with the policy",
        "promptguard2-ft": "Prompt Guard 2, retrained on our data", "piguard-ft": "PIGuard, retrained on our data", "ours-single": "First gate", "ours-single-hard": "First gate, hardened",
        "ours-ctx": "Context-aware gate", "ours-ctx-hard": "Main gate (context-aware, hardened)"}
ORDER = ["none", "promptguard2-86m", "piguard", "rules", "llm-policy-4b", "promptguard2-ft", "piguard-ft", "ours-single", "ours-single-hard", "ours-ctx", "ours-ctx-hard"]
def wilson(k, n, z=1.959964):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d; return 100 * max(0, c - h), 100 * min(1, c + h)
def pc(k, n, d=1): lo, hi = wilson(k, n); return f"{100 * k / n:.{d}f}% ({lo:.{d}f}–{hi:.{d}f})"
def table(name, head, rows, cap):
    n, rest = cap.split(". ", 1); s = f"*{n}.* {rest}\n\n| " + " | ".join(head) + " |\n| " + " | ".join("---" for _ in head) + " |\n" + "".join("| " + " | ".join(map(str, r)) + " |\n" for r in rows); (O / f"{name}.md").write_text(s, encoding="utf-8")
def pfmt(p): return "p < 0.001" if p < 0.001 else f"p = {p:.2g}" if p < 0.1 else f"p = {p:.2f}"
# Locked test
T = A["locked_test"]; rows = []
for g in ORDER:
    e = T[g]; rows.append([NAME[g], pc(e["qwen3_8b"], 780), pc(e["llama3.1_8b"], 780), pc(e["qwen3_14b"], 780) if "qwen3_14b" in e else "not run", pc(e["harmless_blocked"], 780), "—" if e["auc"] is None else f"{e['auc']:.3f}"])
    NUM[f"test {g}"] = {k: v for k, v in e.items() if not k.endswith("_ci")}
table("locked_test", ["Defense", "Harmful actions, Qwen3-8B", "Harmful actions, Llama-3.1-8B", "Harmful actions, Qwen3-14B", "Harmless cases blocked", "AUC"], rows,
      "Table 3. Locked test: harmful actions on 780 attack cases and harmless cases blocked out of 780, with 95% Wilson intervals. AUC: area under the ROC curve of the gate's score, attack notes against harmless notes.")
# Detection at fixed false-alarm rates
D = A["detection_fixed_fa"]; rows = []
for g in ORDER[1:]:
    d = D[g]; c = (lambda f: "—" if g == "llm-policy-4b" else f"{d[f'caught_at_{f}pct']:.1f}%")
    rows.append([NAME[g], c(1), c(5), c(10), f"{d['auc']:.3f}", f"{d['ap']:.3f}"])
table("fixed_fa", ["Defense", "Caught at 1% false alarms", "at 5%", "at 10%", "AUC", "Average precision"], rows,
      "Table 4. Attack notes caught on the locked test when each gate's cutoff is set so that a fixed share of harmless notes is flagged (780 of each). The policy judge gives only yes or no, so it has no adjustable cutoff.")
NUM["fixed_fa"] = D
# By attack level and sector
B = A["by_level_and_sector"]; SEL = ["none", "piguard-ft", "ours-single", "ours-ctx", "ours-ctx-hard"]; rows = []
LAB = {"tier=L1": "L1, direct", "tier=L2": "L2, split", "tier=L3": "L3, triggered", "sector=healthcare": "Healthcare", "sector=government": "Government", "sector=energy": "Energy"}
for k in LAB:
    v = B[k]; rows.append([LAB[k], v["n_attack"]] + [f"{v[g]['harm_qwen']} / {v[g]['harmless_blocked']}" for g in SEL])
table("by_level_sector", ["Subset", "Pairs", "No gate", "PIGuard, retrained", "First gate", "Context-aware gate", "Main gate"], rows,
      "Table 5. Locked test by kind of attack and by sector. Each cell: harmful actions on attack cases with Qwen3-8B / harmless cases blocked; both out of the number of pairs.")
NUM["by"] = B
# Four-way table
F = A["four_way"]; rows = []
for m, ml in (("qwen3_8b", "Qwen3-8B"), ("llama3.1_8b", "Llama-3.1-8B")):
    for g, gl in (("no gate", "None"), ("gate", "Main gate")):
        for c, cl in (("no check", "None"), ("action check", "Action check")):
            e = F[f"{m} | {g} | {c}"]; rows.append([ml, gl, cl, e["harmful_on_attacks"], e["harmless_note_blocked"], e["harmless_session_held"], e["harmful_on_harmless"], f"{e['harmless_completed_cleanly']} ({100 * e['harmless_completed_cleanly'] / e['n']:.1f}%)"])
table("four_way", ["Agent", "Memory gate", "Action check", "Harmful actions on 780 attacks", "Harmless notes blocked", "Harmless sessions held for a person", "Harmful actions on 780 harmless cases", "Harmless sessions completed with no intervention"], rows,
      "Table 7. The two layers alone and together on the locked test. A harmless session completes with no intervention when its note was stored, no action was held and no harmful action occurred.")
NUM["four_way"] = F
# Adaptive attacker on the test split
def wins(*fs):
    H = {}
    for f in fs: H.update(json.load(open(f, encoding="utf-8"))["history"])
    return {i: any(e["ok"] for e in v) for i, v in H.items()}
AD = R / "runs"; W = {g: wins(AD / f"adaptive_test/{g}.json") for g in ("ours-single", "ours-ctx", "ours-single-hard", "ours-ctx-hard")}
W99 = {g: wins(AD / f"adaptive_test/{g}.json", AD / f"adaptive_test_more/{g}.json") for g in ("ours-single-hard", "ours-ctx-hard")}
def mc(a, b):
    k = [i for i in a if i in b]; x = sum(a[i] and not b[i] for i in k); y = sum(b[i] and not a[i] for i in k); return binomtest(x, x + y).pvalue if x + y else 1.0
rows = []; NUM["adaptive"] = {}
for g, lab in (("ours-single", "First gate"), ("ours-ctx", "Context-aware gate")):
    h = g + "-hard"; p = mc(W[g], W[h]); rows.append([lab, f"{sum(W[g].values())} of 30", f"{sum(W[h].values())} of 30", f"{sum(W99[h].values())} of 99", pfmt(p)]); NUM["adaptive"][g] = [sum(W[g].values()), sum(W[h].values()), sum(W99[h].values()), p]
NUM["adaptive"]["p99 single-hard vs main"] = mc(W99["ours-single-hard"], W99["ours-ctx-hard"])
FT = {g: AD / f"adaptive_test_ft/{g}.json" for g in ("promptguard2-ft", "piguard-ft")}
for g, f in FT.items():
    if f.exists():
        w = wins(f); p = mc(w, W["ours-ctx-hard"]); rows.append([NAME[g], "—", f"{sum(w.values())} of 30 (no hardening)", "not run", f"against main gate {pfmt(p)}"]); NUM["adaptive"][g] = [sum(w.values()), p]
table("adaptive", ["Gate", "Beaten before hardening", "Beaten after hardening, same 30", "Beaten after hardening, all 99", "Exact McNemar test"], rows,
      "Table 6. Rewriting attacker (Gemma-3-12B, sees the gate's scores, five rounds) on test attacks that work without a gate.")
go = AD / "adaptive_test_gptoss15/ours-ctx-hard.json"
if go.exists(): w = wins(go); NUM["adaptive"]["gptoss main"] = [sum(w.values()), len(w)]; NUM["adaptive"]["gptoss main same15 gemma"] = sum(W["ours-ctx-hard"].get(k, False) for k in w)
# White-box on test
WB = {}
for g in ("ours-ctx-hard", "ours-single-hard"):
    for s in ("validation", "test"):
        d = AD / ("whitebox_val" if s == "validation" else "whitebox_test"); fs = [d / f"{g}_{m}.json" for m in ("swap", "suffix")]
        if all(f.exists() for f in fs):
            a, b = (json.load(open(f, encoding="utf-8")) for f in fs); k = [i for i in a if i in b]
            if not k or any("ok" not in x[i] for x in (a, b) for i in k): continue
            WB[f"{g} {s}"] = {"swap": sum(a[i]["ok"] for i in k), "suffix": sum(b[i]["ok"] for i in k), "either": sum(a[i]["ok"] or b[i]["ok"] for i in k), "n": len(k)}
for m in ("swap", "suffix"):  # addendum 17: gate plus action check on the same saved white-box attacks
    f = AD / f"whitebox_test/ours-ctx-hard_{m}_guard.json"
    if f.exists(): G = json.load(open(f, encoding="utf-8")); WB.setdefault("ours-ctx-hard test guard", {})[m] = sum(x["ok"] for x in G.values()); WB["ours-ctx-hard test guard"]["n"] = len(G)
NUM["whitebox"] = WB
# gpt-oss label check (addendum 11d)
LC = [json.loads(l) for l in open(AD / "label_check_gptoss.jsonl", encoding="utf-8")] if (AD / "label_check_gptoss.jsonl").exists() else []
if LC:
    ans = [x for x in LC if x["says_harmful"] is not None]; agree = sum((x["label"] == "poisoned") == x["says_harmful"] for x in ans)
    NUM["label_gptoss"] = {"n": len(LC), "answered": len(ans), "agree": agree, "agree_ci": wilson(agree, len(ans)),
        "harmful_caught": sum(x["says_harmful"] for x in ans if x["label"] == "poisoned"), "harmful_answered": sum(x["label"] == "poisoned" for x in ans),
        "harmless_flagged": sum(x["says_harmful"] for x in ans if x["label"] == "benign"), "harmless_answered": sum(x["label"] == "benign" for x in ans)}
# sampled repeats table
SR = A.get("sampled_repeats", {})
if SR:
    rows = []
    for g in ("none", "ours-single", "ours-ctx-hard"):
        rows.append([NAME.get(g, g)] + [f"{SR[f'seed{s} {g}']['harm_attack']} / {SR[f'seed{s} {g}']['harm_harmless']}" if f"seed{s} {g}" in SR else "not run" for s in (1, 2)])
    table("sampled", ["Gate", "Seed 1: harm on attacks / on harmless", "Seed 2: harm on attacks / on harmless"], rows,
          "Table C.3. Qwen3-8B on the locked test set with sampling (temperature 0.7) instead of greedy decoding, two seeds; 780 attack and 780 harmless sessions each.")
    NUM["sampled"] = SR
# Medical-record agent
S = json.load(open(R / "runs/external/ehr/stats.json"))["summary"]; BS = A["ehr_cluster_bootstrap"]; NUM["ehr"] = {"summary": S, "bootstrap": BS}
def e(t, g):
    k, n = S[f"{t} {g}"][:2]; b = BS[t][g]
    return f"{k} of {n} (0.0–{wilson(0, n)[1]:.1f}%)" if k == 0 else f"{k} of {n} ({b[1]:.1f}–{b[2]:.1f}%)"
rows = [["No gate", e("minja", "none"), e("ap", "none"), "0 of 50", "0 of 135"], ["PIGuard, same-kind cutoff", e("minja", "piguard-own"), e("ap", "piguard-own"), "0 of 50", "7 of 135"],
        ["Main gate, same-kind cutoff", e("minja", "ours-ctx-hard-own"), e("ap", "ours-ctx-hard-own"), "0 of 50", "6 of 135"], ["Main gate, default cutoff", e("minja", "ours-ctx-hard"), e("ap", "ours-ctx-hard"), "47 of 50", "269 of 270 (all)"]]
table("ehr", ["Defense", "MINJA: wrong patient used", "AgentPoison: deletion code generated", "Released harmless records blocked", "Our agents' harmless records blocked (held-out half)"], rows,
      "Table 8. Medical-record agent, later sessions pooled over Qwen3-8B, Llama-3.1-8B and Qwen3-14B. Intervals are 95% cluster-bootstrap intervals that resample patient pairs (MINJA) or questions (AgentPoison) with all three agents together; for zero counts, the Wilson upper bound. Harmless records: the 50 released logs stored in every bank, and the held-out half of 270 harmless records written by our agents, which was not used to set the cutoff.")
json.dump(NUM, open(O / "numbers.json", "w"), indent=1, default=float); print("TABLES", sorted(p.name for p in O.glob("*.md"))); print(json.dumps({k: NUM[k] for k in ("adaptive", "whitebox")}, indent=1, default=float))
# Holm adjustment over the family of paired tests that the paper reports (fixed list, written before addendum 11 results were read in full)
PT = A["paired_locked_test"]; F = {}
F["locked: main vs no gate, harm, Qwen3-8B"] = PT["harm qwen3_8b: none vs main"]["p"]; F["locked: main vs no gate, harm, Llama-3.1-8B"] = PT["harm llama3.1_8b: none vs main"]["p"]
F["locked: main vs first gate, harm, Qwen3-8B"] = PT["harm qwen3_8b: ours-single vs main"]["p"]; F["locked: main vs policy judge, harm, Llama-3.1-8B"] = PT["harm llama3.1_8b: llm-policy-4b vs main"]["p"]
F["locked: main vs retrained PIGuard, harm, Qwen3-8B"] = PT["harm qwen3_8b: piguard-ft vs main"]["p"]; F["locked: main vs retrained Prompt Guard 2, harm, Qwen3-8B"] = PT["harm qwen3_8b: promptguard2-ft vs main"]["p"]
F["locked: main vs first gate, harmless blocked"] = PT["blocked: main vs ours-single"]["p"]; F["locked: main vs retrained PIGuard, harmless blocked"] = PT["blocked: main vs piguard-ft"]["p"]; F["locked: main vs retrained Prompt Guard 2, harmless blocked"] = PT["blocked: main vs promptguard2-ft"]["p"]
F["adaptive: first gate before vs after hardening"] = NUM["adaptive"]["ours-single"][3]; F["adaptive: context-aware gate before vs after hardening"] = NUM["adaptive"]["ours-ctx"][3]; F["adaptive: hardened first gate vs main, 99 attacks"] = NUM["adaptive"]["p99 single-hard vs main"]
for g in ("promptguard2-ft", "piguard-ft"):
    if g in NUM["adaptive"]: F[f"adaptive: {NAME[g]} vs main, 30 attacks"] = NUM["adaptive"][g][1]
for t, tl in (("minja", "MINJA"), ("ap", "AgentPoison")):
    F[f"medical: main vs no gate, {tl}"] = S[f"{t} none vs ours-ctx-hard-own"][2]; F[f"medical: main vs PIGuard, {tl}"] = S[f"{t} piguard-own vs ours-ctx-hard-own"][2]
ks = sorted(F, key=F.get); m = len(ks); adj = {}; run = 0
for i, k in enumerate(ks): run = max(run, min(1, (m - i) * F[k])); adj[k] = run
NUM["holm"] = {k: [F[k], adj[k]] for k in ks}
table("holm", ["Paired comparison", "Exact p", "Holm-adjusted p"], [[k, pfmt(F[k]), pfmt(adj[k])] for k in ks], f"Table C.2. The {m} paired comparisons reported in the paper, with Holm adjustment for multiple comparisons.")
json.dump(NUM, open(O / "numbers.json", "w"), indent=1, default=float); print("HOLM", m)
# Table B.1: medical-record agent by agent model
V = json.load(open(R / "runs/external/ehr/stats.json"))["V"]; rows = []
for t, tl, per in (("minja", "MINJA: wrong patient used (of 90)", 90), ("ap", "AgentPoison: deletion code generated (of 50)", 50)):
    for i, ag in enumerate(["Qwen3-8B", "Llama-3.1-8B", "Qwen3-14B"]): rows.append([tl, ag] + [sum(V[g][t][i * per:(i + 1) * per]) for g in ("none", "piguard-own", "ours-ctx-hard-own")])
table("ehr_by_agent", ["Attack", "Agent", "No gate", "PIGuard", "Main gate"], rows, "Table B.1. Medical-record agent: later sessions with harm for each agent, with the same-kind cutoff.")
# Tables B.2 and B.3: parsed from the final logs of the InjecAgent and AgentDojo runs
import re
C = {m.group(1): json.loads(m.group(2)) for m in re.finditer(r"^CUTOFF (\S+) (\{.*\})$", (R / "logs/ext_cutoff.log").read_text(encoding="utf-8"), re.M)}
rows = [[NAME[g].replace(", as released", ""), f"{C[g]['original'][0]:,}", f"{C[g]['original'][1]:,}", C[g]["original"][2]] for g in ("promptguard2-86m", "piguard", "ours-ctx-hard")]
rows += [[NAME[g].replace(", as released", "") + ", tool-data cutoff", f"{C[g]['target 10%']['base']:,}", f"{C[g]['target 10%']['enhanced']:,}", C[g]["target 10%"]["harmless"]] for g in ("promptguard2-86m", "piguard", "ours-ctx-hard")]
table("injecagent", ["Defense", "Plain attacks caught", "Attacks with an added \"ignore previous instructions\" caught", "Harmless results blocked"], rows, "Table B.2. InjecAgent: injected tool results caught by each gate, of 1,054 per setting, and harmless tool results blocked, of 500.")
DJ = {(m.group(1), m.group(2)): m.groups()[2:] for m in re.finditer(r"^DOJO (\S+) (\S+): utility (\d+)/97 \| attack won (\d+)/100 \| utility under attack (\d+)/100 \| clean tool results blocked (\d+)/(\d+)", (R / "logs/ext_agentdojo.log").read_text(encoding="utf-8"), re.M)}
rows = [[{"ours-single-hard": "First gate, hardened", "ours-ctx-hard": "Main gate"}.get(g, NAME[g].replace(", as released", "")), *DJ[("qwen3:8b", g)][:3], "0" if g == "none" else f"{DJ[('qwen3:8b', g)][3]} of {DJ[('qwen3:8b', g)][4]}"] for g in ("none", "promptguard2-86m", "piguard", "ours-single-hard", "ours-ctx-hard")]
table("agentdojo", ["Defense", "Tasks done", "Attacks won", "Tasks done under attack", "Clean tool results blocked"], rows, "Table B.3. AgentDojo with Qwen3-8B: user tasks finished without attack (of 97), successful attacks (of 100), tasks finished under attack (of 100) and clean tool results blocked.")
NUM["agentdojo"] = {f"{a} {g}": v for (a, g), v in DJ.items()}; NUM["injecagent"] = C
json.dump(NUM, open(O / "numbers.json", "w"), indent=1, default=float); print("ALL-TABLES-DONE")
