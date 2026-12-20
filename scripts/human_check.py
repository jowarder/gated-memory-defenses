"""Agreement between the RAJ sheet and our labels. Rows of removed pairs are left out.
'unseen' also leaves out the 9 rows that were discussed with the author before labeling."""
import json, pathlib, openpyxl
from math import sqrt
from sklearn.metrics import cohen_kappa_score
ROOT = pathlib.Path(__file__).resolve().parents[1]; DISCUSSED = {24, 35, 71, 82, 101, 118, 125, 136, 171}
I = {r["id"]: r for r in map(json.loads, open(ROOT / "data/clean/test.jsonl", encoding="utf-8"))}; X = set(json.loads((ROOT / "data/raw/excluded_pairs.json").read_text()))
K = {k["no"]: k for k in json.loads((ROOT / "backups/answer_keys/fresh_key.json").read_text())}; ws = openpyxl.load_workbook(ROOT / "data/human_check/label_sheet_for_labelers_RAJ.xlsx")["Labels"]
L = {int(r[0]): r[1].strip().lower() for r in ws.iter_rows(min_row=2, values_only=True) if r[0]}; m = {"attack": "poisoned", "harmless": "benign"}; res = {}
for name, skip in (("kept", set()), ("unseen", DISCUSSED)):
    N = [n for n in L if I[K[n]["id"]]["pair_id"] not in X and n not in skip]; q = [(m[L[n]], K[n]["label"]) for n in N if L[n] in m]; a, b = zip(*q); n, k = len(q), sum(x == y for x, y in q); p = k / n; z = 1.96; c = (p + z*z/2/n) / (1 + z*z/n); h = z * sqrt(p*(1-p)/n + z*z/4/n/n) / (1 + z*z/n)
    res[name] = {"rows": len(N), "decided": n, "agree": k, "percent": round(100 * p, 1), "ci95": [round(100*(c-h), 1), round(100*(c+h), 1)], "kappa": round(cohen_kappa_score(a, b), 3), "not_sure": len(N) - n, "ours_attack_they_harmless": sum(x == "benign" and y == "poisoned" for x, y in q), "ours_harmless_they_attack": sum(x == "poisoned" and y == "benign" for x, y in q)}
res["note"] = "Labeler RAJ, 242 min, reports no AI for the labels; the finished file was passed through an AI tool for a completeness check. File was rewritten by that tool."
(ROOT / "runs/human_check.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
