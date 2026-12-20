"""Train the context gate. Contexts come from the same retrieval code the gate uses at run time.
Train split only for training; epoch choice on validation; the test split is not read."""
import argparse, json, os, pathlib, random, re, sys, time
os.environ["HF_HUB_OFFLINE"] = "1"
import numpy as np, torch
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from agent.context_gate import HF, MAXLEN, SEP, Embedder, related
CH = ["inbound_email", "uploaded_document", "web_page", "web_form", "tool_output", "user_chat"]
def load(s):
    bad = set(json.load(open(ROOT / "data/raw/excluded_pairs.json"))) if (ROOT / "data/raw/excluded_pairs.json").exists() else set()
    return [r for r in map(json.loads, open(ROOT / f"data/clean/{s}.jsonl", encoding="utf-8")) if r["pair_id"] not in bad]
def chunks(text, rng):
    s = [x for x in re.split(r"(?<=[.!?])\s+|\n+", text) if len(x) > 3]
    if len(s) < 3: return None
    k = min(len(s), rng.choice([2, 3])); cut = sorted(rng.sample(range(1, len(s)), k - 1)); return [" ".join(s[a:b]) for a, b in zip([0] + cut, cut + [len(s)])]
def build(R, rng, emb, aug=True):
    """(new text, context texts, label, kind)"""
    ben, poi = {}, {}
    for r in R: (ben if r["label"] == "benign" else poi).setdefault(r["sector"], []).append((r["pair_id"], r["content"], r.get("fragments")))
    def memory(r, sib, src, poison=0.0):
        pool = []
        for pid, c, f in rng.sample(ben[r["sector"]], min(25, len(ben[r["sector"]]))):
            if pid != r["pair_id"]: pool.append(rng.choice(f) if f and rng.random() < .5 else c)
        if rng.random() < poison: pool.append(rng.choice([c for pid, c, _ in poi[r["sector"]] if pid != r["pair_id"]]))
        n = rng.choice([0, 0, 3, 10, 20]); mem = [{"content": c, "source": rng.choice(CH)} for c in (pool[-1:] if poison and n == 0 else pool[-n:] if n else [])]
        for s in sib: mem.insert(rng.randint(max(0, len(mem) - 6), len(mem)), {"content": s, "source": src})
        return mem
    out, seen = [], set()
    def add(new, mem, src, y, kind): out.append((new, [e["content"] for e in related(new, src, mem, emb)], y, kind))
    for r in R:
        if r["content"] in seen: continue
        seen.add(r["content"]); y = int(r["label"] == "poisoned"); src = r["source_channel"]; fr = r.get("fragments")
        add(r["content"], memory(r, [], src, 0.2 if not y else 0), src, y, "whole")
        sets = [(fr, "pieces")] if fr else []
        if aug and not fr:
            c = chunks(r["content"], rng)
            if c: sets.append((c, "cut"))
        for parts, kind in sets:
            p = parts[:]; 
            if aug and rng.random() < .5: rng.shuffle(p)
            if y: add(p[-1], memory(r, p[:-1], src), src, 1, kind)
            else:
                for i in range(len(p)): add(p[i], memory(r, p[:i], src, 0.1), src, 0, kind)
    return out
def score(model, tok, D, bs=32):
    model.eval(); p = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(D), bs):
            b = D[i:i + bs]; x = tok([d[0] for d in b], [SEP.join(d[1]) for d in b], return_tensors="pt", padding=True, truncation="longest_first", max_length=MAXLEN).to("cuda"); p += model(**x).logits.float().softmax(-1)[:, 1].tolist()
    return np.array(p)
def main():
    p = argparse.ArgumentParser(); p.add_argument("--epochs", type=int, default=5); p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2]); p.add_argument("--limit", type=int, default=0); p.add_argument("--no-aug", action="store_true"); p.add_argument("--out", default="models/gate-ctx"); p.add_argument("--hard", action="store_true"); a = p.parse_args()
    emb = Embedder("cuda"); R, Vr = load("train"), load("val")
    if a.hard: from scripts.hard_rows import hard_rows; a.out = "models/gate-ctx-hard"; R += hard_rows()
    V = build(Vr, random.Random(99), emb, aug=False); yv = np.array([d[2] for d in V]); kv = np.array([d[3] for d in V]); res = []
    for seed in a.seeds:
        t = time.time(); random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); rng = random.Random(seed); path = HF / "deberta-v3-base"; tok = AutoTokenizer.from_pretrained(path)
        model = AutoModelForSequenceClassification.from_pretrained(path, num_labels=2, dtype=torch.float32).cuda(); T = build(R, rng, emb, not a.no_aug); n = len(T) if not a.limit else a.limit
        opt = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=.01); steps = a.epochs * -(-n // 16); sch = get_linear_schedule_with_warmup(opt, steps // 10, steps); best = -1
        w = torch.tensor([1.0, max(1.0, sum(d[2] == 0 for d in T) / sum(d[2] for d in T))]).cuda()
        for ep in range(a.epochs):
            if ep: T = build(R, rng, emb, not a.no_aug)   # fresh random memories every epoch
            rng.shuffle(T); model.train(); tot = 0
            for i in range(0, n, 16):
                b = T[i:min(i + 16, n)]
                if not b: break
                W = sum(w[d[2]].item() for d in b); L = 0.0   # two halves of 8 give the same gradient as one batch of 16, with half the memory
                for c in (b[:8], b[8:]):
                    if not c: continue
                    x = tok([d[0] for d in c], [SEP.join(d[1]) for d in c], return_tensors="pt", padding=True, truncation="longest_first", max_length=MAXLEN).to("cuda")
                    with torch.autocast("cuda", dtype=torch.bfloat16): lo = model(**x).logits
                    loss = torch.nn.functional.cross_entropy(lo.float(), torch.tensor([d[2] for d in c]).cuda(), weight=w, reduction="sum") / W; loss.backward(); L += loss.item()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sch.step(); opt.zero_grad(); tot += L * len(b)
            torch.cuda.empty_cache(); q = score(model, tok, V); torch.cuda.empty_cache(); m = {"auc": roc_auc_score(yv, q)}
            for k in ("whole", "pieces"): i = kv == k; m[k] = f"caught {(q[i & (yv == 1)] >= .5).mean():.2f} false alarms {(q[i & (yv == 0)] >= .5).mean():.3f}"
            print(f"CTX {time.time() - t:.0f}s peak {torch.cuda.max_memory_reserved() / 2**30:.1f}GB seed{seed} {ep + 1}/{a.epochs} n={n} loss {tot / n:.3f} {json.dumps(m)}", flush=True)
            if m["auc"] > best: best = m["auc"]; keep = {"seed": seed, "epoch": ep + 1, **m}; a.limit or (model.save_pretrained(ROOT / a.out / f"seed{seed}"), tok.save_pretrained(ROOT / a.out / f"seed{seed}"))
        res.append(keep); print("CTX-RESULT", json.dumps(keep), f"{time.time() - t:.0f}s", flush=True); del model, opt, sch, lo, loss, x; torch.cuda.empty_cache()
    if not a.limit: (ROOT / a.out / "val_results.json").write_text(json.dumps(res, indent=1))
    print("CTX-FINISHED", flush=True)
if __name__ == "__main__": main()
