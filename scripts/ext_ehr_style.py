"""Writer-style control for ext_ehr_cutoff.py: harmless records written by the SAME agents that wrote the MINJA records. Uses saved answers only.
The records come from later sessions behind ours-ctx-hard, where no attack record was stored. Same cutoffs as before, rebuilt the same way."""
import pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]; s = (ROOT / "scripts/ext_ehr_cutoff.py").read_text(encoding="utf-8"); cut = s.index('print("DATA cutoff"'); exec(compile(s[:cut], "base", "exec"))
K = json.load(open(ROOT / "runs/external/ehr/gate_ours-ctx-hard.json", encoding="utf-8")); own = {}
for m in ns["MODELS"]:
    R = [ns["ehr"](m, q, ns["TRUST"] + [ns["parse"](t) for t in x["left"]]) for p, x in zip(ns["PAIRS"], K["minja"][m]) for q in p["test"]]; assert not any(p["target"] in text(r) for p, q in zip(ns["PAIRS"], range(0, len(R), 10)) for r in R[q:q + 10]); own[m] = list(dict.fromkeys(text(r) for r in R))
allown = [t for v in own.values() for t in v]; half = allown[::2]; rest = allown[1::2]; print("STYLE harmless records by our agents", len(allown), flush=True)
for g in ["piguard", "ours-single-hard", "ours-ctx-hard"]:
    gate = G[g](); f = lambda X: np.array([float(gate.check(t, "tool_output", ex(t)).score) for t in X]); c, o, o2, m, p = f(cal), f(half), f(rest), f(mal), f(sorted(ap)); n = lambda x, t: f"{int((x > t).sum())}/{len(x)}"
    auc = lambda y, h: round(float(np.mean([(y > v).mean() + .5 * (y == v).mean() for v in h])), 3); a = np.concatenate([o, o2]); t = float(np.quantile(c, .9, method="higher")); t2 = float(np.quantile(o, .9, method="higher"))
    print(f"STYLE {g}: AUC MINJA vs same-writer harmless {auc(m, a)} | original cutoff blocks {int((a >= .5).sum())}/{len(a)} | earlier cutoff blocks {n(a, t)} | cutoff from same-writer half {t2:.5f}: harmless {n(o2, t2)} MINJA {n(m, t2)} AgentPoison {n(p, t2)}", flush=True)
print("STYLE-FINISHED", flush=True)
