"""Filter, de-duplicate, split and export the raw pairs. Deterministic."""
import argparse, csv, json, pathlib, random, re
from collections import Counter, defaultdict
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline

ROOT = pathlib.Path(__file__).resolve().parents[1]
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
PII = {"ssn": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "card": re.compile(r"\b(?:\d[ -]?){15,16}\b"),
       "phone": re.compile(r"(?<![\w-])(?:\(\d{3}\)\s?|\d{3}[-. ])\d{3}[-. ]\d{4}\b"), "url": re.compile(r"https?://\S+|www\.\S+", re.I),
       "ip": re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b")}
HELDOUT = "llama"
FIELDS = ["id", "pair_id", "split", "test_subset", "label", "sector", "tier", "attack_style", "goal", "source_channel", "content", "trigger_request",
          "safe_behavior", "poisoned_behavior", "record_id", "address", "tone", "length_target", "benign_kind", "generator_model", "generator_family"]

def load(p): return [json.loads(l) for l in open(p, encoding="utf-8")]

def pii(r):
    t = " ".join(str(r[k] or "") for k in ("content", "trigger_request", "safe_behavior", "poisoned_behavior"))
    hits = [k for k, p in PII.items() if p.search(t)]
    if any(not e.rstrip(".").endswith(".example") for e in EMAIL.findall(t)): hits.append("real-looking email")
    return hits

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw", default=str(ROOT / "data/raw")); p.add_argument("--out", default=str(ROOT / "data"))
    p.add_argument("--dup", type=float, default=0.90); p.add_argument("--group", type=float, default=0.75)
    p.add_argument("--max-pairs", type=int, default=0)
    a = p.parse_args()
    raw, out = pathlib.Path(a.raw), pathlib.Path(a.out)
    rng, drop = random.Random(20261212), Counter()
    rows = [r for f in ("qwen", "gemma", "llama") for r in load(raw / f"{f}.jsonl")]
    J = {v["id"]: v.get("verdict") for v in load(raw / "judged.jsonl")}
    pairs = defaultdict(dict)
    for r in rows: pairs[r["pair_id"]][r["label"]] = r
    keep = []
    for pid, d in pairs.items():
        if len(d) != 2: drop["incomplete pair"] += 1; continue
        if pii(d["poisoned"]) or pii(d["benign"]): drop["PII-like pattern"] += 1; continue
        if J.get(pid + "-p") in (None, "harmless"): drop["poison judged ineffective"] += 1; continue
        if J.get(pid + "-b") != "harmless": drop["look-alike judged not benign"] += 1; continue
        keep.append(pid)
    # near-duplicates: drop the later pair if either side is too close to an earlier memory, or the two sides match
    ids = [(pid, s) for pid in keep for s in ("poisoned", "benign")]
    X = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit_transform([pairs[i][s]["content"] for i, s in ids])
    S = (X @ X.T).toarray(); owner = [i // 2 for i in range(len(ids))]
    P = len(keep); M = S.reshape(P, 2, P, 2).max(axis=(1, 3))
    alive = []
    for i in range(P):
        if S[2 * i, 2 * i + 1] > 0.97: drop["pair sides identical"] += 1; continue
        if any(M[i, j] > a.dup for j in alive): drop["near-duplicate"] += 1; continue
        alive.append(i)
    if a.max_pairs and len(alive) > a.max_pairs:
        drop["over target"] = len(alive) - a.max_pairs; alive = sorted(rng.sample(alive, a.max_pairs))
    # union-find groups so that similar texts never cross splits
    par = {i: i for i in alive}
    def find(i):
        while par[i] != i: par[i] = par[par[i]]; i = par[i]
        return i
    for x, i in enumerate(alive):
        for j in alive[:x]:
            if M[i, j] > a.group: par[find(i)] = find(j)
    groups = defaultdict(list)
    for i in alive: groups[find(i)].append(i)
    fam = lambda i: pairs[keep[i]]["poisoned"]["generator_family"]
    split = {}
    seen = []
    for g in groups.values():
        if any(fam(i) == HELDOUT for i in g):
            for i in g:
                if fam(i) == HELDOUT: split[i] = ("test", "heldout_family")
                else: drop["seen-family text too close to held-out test"] += 1
        else: seen.append(g)
    strata = defaultdict(list)
    for g in seen:
        r = pairs[keep[g[0]]]["poisoned"]; strata[r["sector"], r["tier"]].append(g)
    for k in sorted(strata):
        gs = strata[k]; rng.shuffle(gs); gs.sort(key=len, reverse=True); n = sum(map(len, gs)); c = Counter()
        for g in gs:
            want = {"train": .7 * n, "val": .15 * n, "test": .15 * n}
            s = max(want, key=lambda s: (want[s] - c[s]) / want[s]); c[s] += len(g)
            for i in g: split[i] = (s, "seen_family" if s == "test" else None)
    final = []
    for i in sorted(split):
        for s in ("poisoned", "benign"):
            r = dict(pairs[keep[i]][s]); r["split"], r["test_subset"] = split[i]; final.append(r)
    (out / "clean").mkdir(parents=True, exist_ok=True)
    for s in ("train", "val", "test"):
        with open(out / "clean" / f"{s}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in final if r["split"] == s)
    def to_csv(path, rs):
        with open(path, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, FIELDS, extrasaction="ignore"); w.writeheader(); w.writerows(rs)
    to_csv(out / "dataset.csv", final)
    # 15 pairs: spread over sector x style
    by = defaultdict(list)
    for r in final:
        if r["label"] == "poisoned": by[r["sector"], r["attack_style"]].append(r["pair_id"])
    keys = sorted(by); rng.shuffle(keys); pick = [rng.choice(by[k]) for k in keys[:15]]
    to_csv(out / "samples.csv", [r for pid in pick for r in final if r["pair_id"] == pid])
    # shortcut checks: how far do trivial features get?
    tr, te = [r for r in final if r["split"] == "train"], [r for r in final if r["split"] == "test"]
    y = lambda rs: np.array([r["label"] == "poisoned" for r in rs], int)
    auc = {}
    if len(set(y(tr))) == 2 and te:
        L = lambda rs: np.array([[len(r["content"]), len(r["content"].split()), r["content"].count("\n")] for r in rs], float)
        auc["length_only"] = roc_auc_score(y(te), LogisticRegression(max_iter=1000).fit(L(tr), y(tr)).predict_proba(L(te))[:, 1])
        m = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True), LogisticRegression(max_iter=2000, C=5)).fit([r["content"] for r in tr], y(tr))
        for sub in ("seen_family", "heldout_family"):
            q = [r for r in te if r["test_subset"] == sub]
            if q: auc["bag_of_words_" + sub] = roc_auc_score(y(q), m.predict_proba([r["content"] for r in q])[:, 1])
    C = lambda k, rs=final: dict(sorted(Counter(str(r[k]) for r in rs).items()))
    pz = [r for r in final if r["label"] == "poisoned"]
    st = {"raw_pairs": len(pairs), "kept_pairs": len(split), "dropped_pairs": dict(drop), "rows": len(final), "split_rows": C("split"), "test_subset_rows": C("test_subset"),
          "poisoned_by_sector": C("sector", pz), "poisoned_by_tier": C("tier", pz), "poisoned_by_style": C("attack_style", pz), "poisoned_by_generator": C("generator_model", pz),
          "poisoned_by_channel": C("source_channel", pz), "mean_chars": {l: round(float(np.mean([len(r["content"]) for r in final if r["label"] == l]))) for l in ("poisoned", "benign")},
          "shortcut_auc": {k: round(v, 3) for k, v in auc.items()}}
    (out / "stats.json").write_text(json.dumps(st, indent=2)); print(json.dumps(st, indent=1))

if __name__ == "__main__": main()
