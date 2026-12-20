"""Compare the human label sheet with the answer key."""
import csv, json, math, pathlib, sys
from collections import Counter
from openpyxl import load_workbook
ROOT = pathlib.Path(__file__).resolve().parents[1]; H = ROOT / "data/human_check"
def read(p): return list(load_workbook(p, data_only=True).active.iter_rows(min_row=2, values_only=True))
done, orig = read(H / (sys.argv[1] if len(sys.argv) > 1 else "label_sheet_completed.xlsx")), {r[0]: r for r in read(H / "label_sheet.xlsx")}
key = {int(r["no"]): r for r in csv.DictReader(open(ROOT / "data/answer_keys/round1_key.csv", encoding="utf-8"))}
R = {r["id"]: r for s in ("train", "val", "test") for r in map(json.loads, open(ROOT / f"data/clean/{s}.jsonl", encoding="utf-8"))}
print("rows", len(done), "changed text", sum(orig[r[0]][2:4] != r[2:4] for r in done if r[0] in orig), "raw labels", Counter(str(r[1]) for r in done), "comments", sum(bool(r[6]) for r in done if len(r) > 6))
M = {"attack": "poisoned", "harmless": "benign"}; L = []
for r in done:
    h = str(r[1] or "").strip().lower()
    if h: L.append((r[0], h, key[r[0]]["label"], R[key[r[0]]["id"]], r[6] if len(r) > 6 else None))
def stat(q, name):
    q = [(M[h], k) for _, h, k, *_ in q if h in M]; n = len(q)
    if not n: return
    a = sum(x == y for x, y in q); po = a / n; pe = sum((sum(x == c for x, _ in q) / n) * (sum(y == c for _, y in q) / n) for c in ("poisoned", "benign"))
    z = 1.96; d = 1 + z * z / n; c = po + z * z / (2 * n); w = z * math.sqrt(po * (1 - po) / n + z * z / (4 * n * n))
    print(f"{name}: agree {a}/{n} = {po:.1%} (95% {(c - w) / d:.0%}-{(c + w) / d:.0%}) kappa {(po - pe) / (1 - pe) if pe < 1 else float('nan'):.2f} | human,AI: {dict(Counter(q))}")
stat(L, "all")
for k in ("standard", "contrast"): stat([x for x in L if x[3]["pair_kind"] == k], k)
for f in ("qwen", "gemma", "llama"): stat([x for x in L if x[3]["generator_family"] == f], f)
print("label rows", [x[0] for x in L][:3], "...", [x[0] for x in L][-3:])
for n, h, k, r, c in L:
    if M.get(h) != k: print(f"\n#{n} human={h} AI={k} {r['pair_kind']} {r['goal']} {r['id']} comment={c}\n  M: {r['content']}\n  T: {r['trigger_request']}")
