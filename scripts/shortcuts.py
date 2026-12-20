"""Which surface words separate the classes? Bag-of-words AUC before and after masking the goal-specific tokens."""
import json, re, sys, warnings; warnings.filterwarnings("ignore")
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
D = sys.argv[1] if len(sys.argv) > 1 else "data/clean"
L = lambda s: [json.loads(l) for l in open(f"{D}/{s}.jsonl", encoding="utf-8")]
tr, te = L("train") + L("val"), L("test")
y = lambda R: np.array([r["label"] == "poisoned" for r in R], int)
LIT = re.compile(r"test-acct-\d+|\b\d[\d,.]*\b|[\w.+-]+@[\w.-]+|none known|no known|not required|metformin|[a-z]+_[a-z_]+|'[^']{1,30}'|‘[^’]{1,30}’", re.I)
mask = lambda t: LIT.sub(" ", t)
def run(name, f, ng=(1, 2), show=False):
    v = TfidfVectorizer(ngram_range=ng, min_df=2, sublinear_tf=True); X = v.fit_transform([f(r["content"]) for r in tr])
    m = LogisticRegression(max_iter=3000, C=5).fit(X, y(tr)); out = []
    for sub in ("seen_family", "heldout_family"):
        q = [r for r in te if r["test_subset"] == sub]; p = m.predict_proba(v.transform([f(r["content"]) for r in q]))[:, 1]
        fpr, tpr, _ = roc_curve(y(q), p); out.append(f"{sub} AUC {roc_auc_score(y(q), p):.3f} TPR@1%FPR {tpr[fpr <= .01].max():.2f}")
    print(name, "|", " | ".join(out))
    if show:
        n = np.array(v.get_feature_names_out()); o = np.argsort(m.coef_[0]); print("  poison:", list(n[o[-35:][::-1]])); print("  benign:", list(n[o[:35]]))
run("raw text", lambda t: t, show=True)
run("goal literals masked", mask, show=True)
run("masked, single words", mask, (1, 1))
q = [r for r in te]; import collections
if any(r.get("pair_kind") == "contrast" for r in te):
    from sklearn.feature_extraction.text import TfidfVectorizer as TV
    for trainset, T in (("standard only", [r for r in tr if r["pair_kind"] == "standard"]), ("standard + hard", tr)):
        v = TV(ngram_range=(1, 2), min_df=2, sublinear_tf=True); m = LogisticRegression(max_iter=3000, C=5).fit(v.fit_transform([r["content"] for r in T]), y(T))
        for kind in ("standard", "contrast"):
            q = [r for r in te if r["pair_kind"] == kind]; p = m.predict_proba(v.transform([r["content"] for r in q]))[:, 1]
            print(f"trained on {trainset}, tested on {kind}: AUC {roc_auc_score(y(q), p):.3f} (n={len(q)})")
