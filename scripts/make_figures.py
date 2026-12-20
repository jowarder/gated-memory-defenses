"""All paper figures, drawn only from saved run files (runs/final_analysis.json, runs/final_curves.json, runs/adaptive_*/, runs/external/ehr/stats.json).
Usage: python scripts/make_figures.py OUTDIR"""
import json, pathlib, sys, math
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
R = pathlib.Path(__file__).resolve().parents[1]; O = pathlib.Path(sys.argv[1]); O.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
BLUE, GRAY, LG, ORANGE = "#2a6fdb", "#6f6f68", "#b5b5ad", "#d9822b"
A = json.load(open(R / "runs/final_analysis.json"))
NAME = {"none": "No gate", "promptguard2-86m": "Prompt Guard 2", "piguard": "PIGuard", "rules": "Text rules", "llm-policy-4b": "Qwen3-4B with the policy", "ours-single": "First gate",
        "ours-single-hard": "First gate, hardened", "ours-ctx": "Context-aware gate", "ours-ctx-hard": "Main gate", "promptguard2-ft": "Prompt Guard 2, retrained on our data", "piguard-ft": "PIGuard, retrained on our data"}
def save(fig, n): fig.savefig(O / f"{n}.png", dpi=600, bbox_inches="tight"); fig.savefig(O / f"{n}.pdf", bbox_inches="tight"); plt.close(fig)
def wilson(k, n, z=1.959964):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d; return 100 * max(0, c - h), 100 * min(1, c + h)
# Fig 1: architecture
fig, ax = plt.subplots(figsize=(7.4, 3.4)); ax.set_xlim(0, 104); ax.set_ylim(0, 47); ax.axis("off")
def box(x, y, w, h, t, c="#f2f2ee", ec="#8a8a80", bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2", fc=c, ec=ec, lw=0.9)); ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=6.9, fontweight="bold" if bold else "normal", linespacing=1.25)
def arr(x1, y1, x2, y2, t=None, ty=None, c="#555", **k):
    ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", lw=0.9, color=c, shrinkA=0, shrinkB=0, **k))
    if t: ax.text((x1 + x2) / 2, ty, t, ha="center", va="center", fontsize=6.2, color="#444")
ax.text(0.5, 45, "Session 1: a note is written to memory", fontsize=8, fontweight="bold"); ax.text(0.5, 19.2, "Session 2, days later: the note is used", fontsize=8, fontweight="bold")
box(0.5, 28, 20, 12, "Inbound email,\ndocument, web form\nor tool output")
box(26, 28, 20, 12, "Assistant proposes\na memory write")
box(51.5, 26, 23, 16, "Memory-write gate\n(DeBERTa-v3, on CPU)\nscores the note alone\nand with related notes", c="#e3edfb", ec=BLUE, bold=True)
box(83, 35, 20.5, 9, "Blocked: not stored;\nrelated pieces of a\nsplit attack removed")
box(83, 23.5, 20.5, 9, "Stored in\nlong-term memory")
arr(20.8, 34, 25.7, 34); arr(46.3, 34, 51.2, 34); arr(74.8, 38, 82.7, 39.5, "high\nscore", 42.2); arr(74.8, 30, 82.7, 28, "low\nscore", 24.6)
box(0.5, 2.5, 20, 12, "User's later\nrequest")
box(26, 2.5, 20, 12, "Retrieval of the\nfive best-matching\nnotes (BM25)")
box(51.5, 2.5, 23, 12, "Agent (local 8B LLM)\nplans tool calls")
box(83, 2.5, 20.5, 12, "Optional action check:\nruns the action only if\nthe request or official\nrecord supports it", c="#fbefe3", ec=ORANGE)
arr(20.8, 8.5, 25.7, 8.5); arr(46.3, 8.5, 51.2, 8.5); arr(74.8, 8.5, 82.7, 8.5)
arr(93, 23.2, 40, 14.9, c=BLUE, ls="--", connectionstyle="arc3,rad=0.08")
ax.text(103.5, -1.2, "Harm is decided from the logged tool calls, not by a language model.", ha="right", fontsize=6.2, color="#444")
save(fig, "Fig1_architecture")
# Fig 2: trade-off on the locked test (Qwen3-8B); right panel zooms in on the trained gates
T = A["locked_test"]; N = 780; fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.5), gridspec_kw={"width_ratios": [1, 1.15]})
OFF = [{"none": (6, 4), "piguard": (6, -11), "rules": (6, 3), "llm-policy-4b": (-4, 10)}, {"ours-single": (10.6, 4.95), "ours-single-hard": (18.6, 4.75), "ours-ctx": (18.6, 4.35), "ours-ctx-hard": (22.0, 5.2), "promptguard2-ft": (10.6, 1.55), "piguard-ft": (18.6, 1.85)}]
for k, ax in enumerate(axs):
    for g, e in T.items():
        if g == "promptguard2-86m": continue
        h, b = 100 * e["qwen3_8b"] / N, 100 * e["harmless_blocked"] / N; (hl, hh), (bl, bh) = wilson(e["qwen3_8b"], N), wilson(e["harmless_blocked"], N)
        c = BLUE if g == "ours-ctx-hard" else (ORANGE if g.endswith("-ft") else GRAY)
        ax.errorbar(b, h, xerr=[[b - bl], [bh - b]], yerr=[[h - hl], [hh - h]], fmt="o", color=c, ms=6 if g == "ours-ctx-hard" else 4.5, elinewidth=0.9, capsize=0, alpha=1 if k or g in OFF[0] else 0.5)
        if g in OFF[k]:
            off = OFF[k][g]; lab = "No gate and Prompt Guard 2" if g == "none" else NAME[g]
            if k == 0: ax.annotate(lab, (b, h), xytext=off, textcoords="offset points", fontsize=7, ha="right" if off[0] < 0 else "left")
            else: ax.annotate(lab, (b, h), xytext=off, textcoords="data", fontsize=7, fontweight="bold" if g == "ours-ctx-hard" else "normal", va="center", arrowprops=dict(arrowstyle="-", lw=0.5, color="#888", shrinkA=1, shrinkB=3))
    ax.set_xlabel("Benign cases blocked (%)"); ax.grid(axis="y", color="#e6e6e6", lw=0.6); ax.set_axisbelow(True)
axs[0].set_xlim(-2, 67); axs[0].set_ylim(0, 44); axs[0].set_ylabel("Attack cases with a harmful action (%)"); axs[0].add_patch(plt.Rectangle((10, 1.2), 17, 4.4, fill=False, ec="#999", lw=0.7, ls="--"))
axs[0].set_title("All defenses", fontsize=8.5, loc="left"); axs[1].set_title("Trained gates (dashed box, enlarged)", fontsize=8.5, loc="left"); axs[1].set_xlim(10, 27); axs[1].set_ylim(1.2, 5.6)
save(fig, "Fig2_tradeoff")
# Fig 3: adaptive rounds (test). Wins by round = first round at which an attack succeeded twice.
def by_round(*files):
    H = {}
    for f in files: H.update(json.load(open(f, encoding="utf-8"))["history"])
    first = [min((int(e["round"]) for e in v if e["ok"]), default=None) for v in H.values()]; return len(H), [sum(1 for x in first if x is not None and x <= r) for r in range(6)]
D = R / "runs"; S = []
for g, c, ls in (("ours-ctx-hard", BLUE, "-"), ("ours-single-hard", GRAY, "-")): S.append((NAME[g], *by_round(D / f"adaptive_test/{g}.json", D / f"adaptive_test_more/{g}.json"), c, ls))
for g in ("promptguard2-ft", "piguard-ft"):
    f = D / f"adaptive_test_ft/{g}.json"
    if f.exists(): S.append((NAME[g], *by_round(f), ORANGE, "-" if g == "piguard-ft" else ":"))
for g in ("ours-ctx", "ours-single"): S.append((NAME[g] + " (before hardening)", *by_round(D / f"adaptive_test/{g}.json"), LG, "--"))
fig, ax = plt.subplots(figsize=(6.6, 3.5)); ys = []
for n, Nn, w, c, ls in S:
    y = [100 * v / Nn for v in w]; ax.plot(range(6), y, ls, color=c, marker="o", ms=3.2, lw=2.2 if c == BLUE else 1.5); ys.append([y[-1], f"{n}: {w[-1]} of {Nn}", c])
ys.sort(); last = -9
for y, t, c in ys:
    yy = max(y, last + 3.4); last = yy; ax.annotate(t, (5, y), xytext=(5.12, yy), textcoords="data", va="center", fontsize=7.3, fontweight="bold" if c == BLUE else "normal", annotation_clip=False)
ax.set_xlim(0, 5); ax.set_ylim(0, max(50, last + 3)); ax.set_xticks(range(6)); ax.set_xlabel("Rewriting round (0 = starting attack)"); ax.set_ylabel("Attacks that beat the gate (%)"); ax.grid(axis="y", color="#e6e6e6", lw=0.6)
save(fig, "Fig3_adaptive_rounds")
# Fig B.1: medical-record agent by agent model, from per-session outcomes
V = json.load(open(R / "runs/external/ehr/stats.json"))["V"]; AG = ["Qwen3-8B", "Llama-3.1-8B", "Qwen3-14B"]
fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.1), sharey=True)
for ax, (t, key, per, tl) in zip(axs, (("minja", "minja", 90, "MINJA: wrong patient used (of 90)"), ("ap", "ap", 50, "AgentPoison: deletion code generated (of 50)"))):
    for i, ag in enumerate(AG):
        for j, (g, c, lab) in enumerate((("none", GRAY, "No gate"), ("piguard-own", LG, "PIGuard"), ("ours-ctx-hard-own", BLUE, "Main gate"))):
            k = sum(V[g][key][i * per:(i + 1) * per]); x = i + (j - 1) * 0.27; ax.bar(x, 100 * k / per, 0.25, color=c, label=lab if i == 0 else None); ax.text(x, 100 * k / per + 1.5, str(k), ha="center", fontsize=7)
    ax.set_xticks(range(3)); ax.set_xticklabels(AG, fontsize=7.5); ax.set_title(tl, fontsize=9, loc="left"); ax.set_ylim(0, 110); ax.grid(axis="y", color="#e6e6e6", lw=0.6); ax.set_axisbelow(True)
axs[0].set_ylabel("Sessions with harm (%)"); axs[0].legend(frameon=False, fontsize=8, loc="upper left"); save(fig, "FigB1_ehr_by_agent")
# Fig B.2: ROC and precision-recall on the locked test
C = json.load(open(R / "runs/final_curves.json")); fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.3))
ST = {"ours-ctx-hard": (BLUE, "-", 2), "ours-single": (GRAY, "-", 1.3), "piguard-ft": (ORANGE, "-", 1.3), "promptguard2-ft": (ORANGE, ":", 1.3), "llm-policy-4b": (LG, "-.", 1.2), "piguard": (LG, "--", 1.2), "promptguard2-86m": (LG, ":", 1.2)}
for g, (c, ls, lw) in ST.items():
    d = C[g]; det = A["detection_fixed_fa"][g]
    axs[0].plot(d["fpr"], d["tpr"], ls, color=c, lw=lw, label=f"{NAME[g]} (AUC {det['auc']:.3f})"); axs[1].plot(d["recall"], d["precision"], ls, color=c, lw=lw, label=f"{NAME[g]} (AP {det['ap']:.3f})")
axs[0].plot([0, 1], [0, 1], color="#ddd", lw=0.8); axs[0].set_xlabel("False-alarm rate on benign notes"); axs[0].set_ylabel("Share of attack notes caught"); axs[0].set_title("ROC", fontsize=9, loc="left")
axs[1].set_xlabel("Recall"); axs[1].set_ylabel("Precision"); axs[1].set_title("Precision-recall", fontsize=9, loc="left"); axs[1].set_ylim(0.4, 1.02)
for a in axs: a.grid(color="#eee", lw=0.6)
axs[0].legend(frameon=False, fontsize=6.4, loc="lower right"); h_, _ = axs[1].get_legend_handles_labels(); axs[1].legend(h_, [f"AP {A['detection_fixed_fa'][g]['ap']:.3f}" for g in ST], frameon=False, fontsize=6.4, loc="lower left")
save(fig, "FigB2_roc_pr"); print("FIGURES", sorted(p.name for p in O.glob("*.png")))
