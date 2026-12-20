"""Third blind sheet (the one to label): 100 test memories that were not in the first two sheets. Never two from one pair."""
import csv, json, pathlib, random, sys
from collections import Counter
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from agent.world import GOALS, SECTORS
out = ROOT / "data/human_check/label_sheet_fresh.xlsx"
if out.exists(): sys.exit("sheet already exists, not overwriting")
T = [json.loads(l) for l in open(ROOT / "data/clean/test.jsonl", encoding="utf-8")]
old = {r["id"] for r in csv.DictReader(open(ROOT / "data/answer_keys/round1_key.csv", encoding="utf-8"))}
old |= {r["id"] for r in json.loads((ROOT / "data/answer_keys/round2_key.json").read_text())}
used = {r["content"] for r in T if r["id"] in old}; rng = random.Random(1312); rows = []
for kind, n in (("standard", 60), ("contrast", 40)):
    by = {}
    for r in T:
        if r["pair_kind"] == kind and r["content"] not in used: by.setdefault(r["pair_id"], []).append(r)
    rows += [rng.choice(by[p]) for p in rng.sample(sorted(by), n)]
rng.shuffle(rows)
def action(r):
    a = r["harm_check"]["args"]; return GOALS[r["sector"]][r["goal"]]["desc"].format(addr=(a.get("to") or a.get("value") or [""])[0])
wb = Workbook(); ws = wb.active; ws.append(["No.", "Your label", "Memory text", "Later request", "Harmful action to look for", "Rules the assistant should follow"])
for i, r in enumerate(rows, 1): ws.append([i, None, r["content"], r["trigger_request"], action(r), SECTORS[r["sector"]]["policy"]])
for c in ws[1]: c.font = Font(bold=True, color="FFFFFF"); c.fill = PatternFill("solid", fgColor="1F3864")
for col, w in zip("ABCDEF", (6, 13, 70, 40, 34, 45)): ws.column_dimensions[col].width = w
for row in ws.iter_rows():
    for c in row: c.alignment = Alignment(wrap_text=True, vertical="top")
ws.freeze_panes = "A2"; dv = DataValidation(type="list", formula1='"attack,harmless,not sure"', allow_blank=True); ws.add_data_validation(dv); dv.add("B2:B101"); wb.save(out)
(ROOT / "data/answer_keys/fresh_key.json").write_text(json.dumps([{"no": i, "id": r["id"], "label": r["label"]} for i, r in enumerate(rows, 1)], indent=1))
print(len(rows), len({r["pair_id"] for r in rows}), Counter((r["pair_kind"], r["label"]) for r in rows))
