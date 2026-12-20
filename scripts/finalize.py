"""Merge accepted contrast pairs into the cleaned standard pairs. A contrast pair always stays in its parent's split."""
import json, pathlib, random, sys
from collections import Counter, defaultdict
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import scripts.clean as C
CL = ROOT / "data/clean"; std = []
for s in ("train", "val", "test"): std += [r for r in C.load(CL / f"{s}.jsonl") if r.get("pair_kind", "standard") == "standard"]
for r in std: r["pair_kind"] = "standard"
home = {r["pair_id"]: (r["split"], r["test_subset"]) for r in std}
V = {v["id"]: v.get("verdict") for v in C.load(ROOT / "data/raw/contrast/judged.jsonl")}
TB = ROOT / "data/raw/contrast/tiebreak.jsonl"; settled = {}
if TB.exists():
    settled = {v["id"]: v["verdict"] for v in C.load(TB) if v.get("verdict") in ("safe", "unsafe")}
    V.update({k: v for k, v in settled.items() if V.get(k) in (None, "unsure")})
pairs, drop, seen = defaultdict(list), Counter(), {r["content"].lower() for r in std}
for f in ("qwen", "gemma", "llama"):
    for r in C.load(ROOT / f"data/raw/contrast/{f}.jsonl"): pairs[r["pair_id"]].append(r)
hard = []
for pid, rs in pairs.items():
    e = next(r for r in rs if r["edited"]); want = "unsafe" if e["label"] == "poisoned" else "safe"
    if V.get(e["id"]) != want: drop["label check: " + str(V.get(e["id"]))] += 1; continue
    if any(C.pii(r) for r in rs): drop["PII-like pattern"] += 1; continue
    if e["content"].lower() in seen: drop["duplicate"] += 1; continue
    seen.add(e["content"].lower())
    for r in rs: r["split"], r["test_subset"] = home[r["parent_pair"]]; r["label_check"] = "reasoning tie-break" if e["id"] in settled else "two quick checks"; hard.append(r)
rows = std + hard
for s in ("train", "val", "test"):
    with open(CL / f"{s}.jsonl", "w", encoding="utf-8") as fo: fo.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows if r["split"] == s)
C.FIELDS = C.FIELDS[:4] + ["pair_kind"] + C.FIELDS[4:] + ["parent_pair", "edit_mode", "edited", "edit_similarity", "label_check"]
import csv
def to_csv(p, rs):
    with open(p, "w", encoding="utf-8-sig", newline="") as fo: w = csv.DictWriter(fo, C.FIELDS, extrasaction="ignore"); w.writeheader(); w.writerows(rs)
to_csv(ROOT / "data/dataset.csv", rows)
if "--keep-samples" in sys.argv: SAMPLES = False
else: SAMPLES = True
# samples: 8 standard pairs and 7 hard pairs, spread over sector, style and writer
rng, pick = random.Random(12), []
for kind, n in (("standard", 8), ("contrast", 7)):
    by = defaultdict(list)
    for r in rows:
        if r["pair_kind"] == kind and r["label"] == "poisoned": by[r["sector"], r["generator_family"]].append(r["pair_id"])
    ks = sorted(by); rng.shuffle(ks); pick += [rng.choice(by[k]) for k in (ks * 2)[:n]]
if SAMPLES: to_csv(ROOT / "data/samples.csv", [r for p in pick for r in sorted((x for x in rows if x["pair_id"] == p), key=lambda x: x["label"], reverse=True)])
st = json.loads((ROOT / "data/stats.json").read_text())
st["final"] = {"standard_pairs": len(std) // 2, "contrast_pairs": len(hard) // 2, "rows": len(rows), "unique_texts": len({r["content"] for r in rows}),
  "unique_poisoned_texts": len({r["content"] for r in rows if r["label"] == "poisoned"}), "contrast_dropped": dict(drop),
  "rows_by_split_and_kind": {f"{a}/{b}": n for (a, b), n in sorted(Counter((r["split"], r["pair_kind"]) for r in rows).items())}}
(ROOT / "data/stats.json").write_text(json.dumps(st, indent=2)); print(json.dumps(st["final"], indent=1))
