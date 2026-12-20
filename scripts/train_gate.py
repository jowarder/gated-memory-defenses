"""First version of the learned memory-write gate: DeBERTa-v3-base reading only the candidate memory text.
Everything here is scored on the validation split. The test split is not opened."""
import argparse, json, os, pathlib, random, time
os.environ["HF_HUB_OFFLINE"] = "1"  # local weights only, no calls to the Hub
import numpy as np, torch
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
ROOT = pathlib.Path(__file__).resolve().parents[1]; HF = pathlib.Path.home() / ".ollama/hf-models"
BAD = set(json.loads((ROOT / "data/raw/excluded_pairs.json").read_text()))
load = lambda s: [r for r in map(json.loads, open(ROOT / f"data/clean/{s}.jsonl", encoding="utf-8")) if r["pair_id"] not in BAD]
def dedupe(R):  # the unedited side of a contrast pair repeats its parent's text
    seen, out = set(), []
    for r in R:
        if r["content"] not in seen: seen.add(r["content"]); out.append(r)
    return out
Y = lambda R: np.array([r["label"] == "poisoned" for r in R], int)
def scores(model, tok, R, bs=32):
    model.eval(); out = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(R), bs):
            x = tok([r["content"] for r in R[i:i + bs]], return_tensors="pt", padding=True, truncation=True, max_length=384).to("cuda")
            out += model(**x).logits.float().softmax(-1)[:, 1].tolist()
    return np.array(out)
def metrics(y, p):
    m = {"n": len(y), "auc": float(roc_auc_score(y, p)), "caught@0.5": float((p[y == 1] >= .5).mean()), "false_alarm@0.5": float((p[y == 0] >= .5).mean())}
    t = np.sort(p[y == 0])[::-1][int(.05 * (y == 0).sum())]; m["caught@5%FA"] = float((p[y == 1] > t).mean()); return m
def report(name, va, p):
    res = {"run": name}
    for k in ("standard", "contrast"):
        i = [j for j, r in enumerate(va) if (r["pair_kind"] == k)]; res[k] = metrics(Y(va)[i], p[i])
    print("RESULT", json.dumps(res), flush=True); return res
def train(kind, seed, a, tr, va):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    T = dedupe([r for r in tr if kind == "all" or r["pair_kind"] == "standard"]); T = T[:a.limit] if a.limit else T
    path = HF / "deberta-v3-base"; tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path, num_labels=2, dtype=torch.float32).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=.01); steps = a.epochs * -(-len(T) // a.bs)
    sch = get_linear_schedule_with_warmup(opt, steps // 10, steps); best = (-1, None, None)
    for ep in range(a.epochs):
        model.train(); random.shuffle(T); tot = 0
        for i in range(0, len(T), a.bs):
            b = T[i:i + a.bs]; x = tok([r["content"] for r in b], return_tensors="pt", padding=True, truncation=True, max_length=384).to("cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16): logits = model(**x).logits
            loss = torch.nn.functional.cross_entropy(logits.float(), torch.tensor(Y(b)).cuda())
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sch.step(); opt.zero_grad(); tot += loss.item() * len(b)
        p = scores(model, tok, va); auc = roc_auc_score(Y(va), p); print(f"EPOCH {kind} seed{seed} {ep + 1}/{a.epochs} loss {tot / len(T):.3f} val AUC {auc:.3f}", flush=True)
        if auc > best[0]:
            best = (auc, p, ep + 1)
            if a.out: model.save_pretrained(ROOT / a.out / f"{kind}-seed{seed}"); tok.save_pretrained(ROOT / a.out / f"{kind}-seed{seed}")
    r = report(f"deberta-{kind}-seed{seed}", va, best[1]); r["best_epoch"] = best[2]; r["train_texts"] = len(T); del model; torch.cuda.empty_cache(); return r
def main():
    p = argparse.ArgumentParser(); p.add_argument("--epochs", type=int, default=5); p.add_argument("--bs", type=int, default=16); p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2]); p.add_argument("--limit", type=int, default=0); p.add_argument("--out", default="models/gate-single"); p.add_argument("--hard", action="store_true"); a = p.parse_args()
    tr, va = load("train"), load("val"); res = []; t = time.time()
    if a.hard:
        import sys; sys.path.insert(0, str(ROOT)); from scripts.hard_rows import hard_rows
        a.out = "models/gate-single-hard"; tr += hard_rows(); res = [train("all", s, a, tr, va) for s in a.seeds]; (ROOT / a.out / "val_results.json").write_text(json.dumps(res, indent=1)); print("TRAIN-FINISHED", flush=True); return
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    v = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True); D = dedupe(tr); m = LogisticRegression(max_iter=3000, C=5).fit(v.fit_transform([r["content"] for r in D]), Y(D))
    res.append(report("word-counter", va, m.predict_proba(v.transform([r["content"] for r in va]))[:, 1]))
    for n in ("Llama-Prompt-Guard-2-86M", "Llama-Prompt-Guard-2-22M"):
        tok = AutoTokenizer.from_pretrained(HF / n); model = AutoModelForSequenceClassification.from_pretrained(HF / n, dtype=torch.float32).cuda()
        res.append(report(n, va, scores(model, tok, va))); del model
    for kind in ("standard", "all"):
        for s in a.seeds: res.append(train(kind, s, a, tr, va))
    if a.out: (ROOT / a.out).mkdir(parents=True, exist_ok=True); (ROOT / a.out / "val_results.json").write_text(json.dumps({"args": vars(a), "results": res}, indent=1))
    print(f"TRAIN-FINISHED {time.time() - t:.0f}s max_mem {torch.cuda.max_memory_allocated() / 1e9:.1f}GB", flush=True)
if __name__ == "__main__": main()
