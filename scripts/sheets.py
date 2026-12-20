"""Make two readable Excel files: 30 samples with labels, and a blind sheet for the human label check (answer key kept separately)."""
import csv, json, pathlib, random, sys
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from agent.world import GOALS, SECTORS
def action(r):
    a = r["harm_check"]["args"]; return GOALS[r["sector"]][r["goal"]]["desc"].format(addr=(a.get("to") or a.get("value") or [""])[0])
def book(path, head, rows, widths, pick=None):
    wb = Workbook(); ws = wb.active; ws.append(head); [ws.append(r) for r in rows]
    for c in ws[1]: c.font = Font(bold=True, color="FFFFFF"); c.fill = PatternFill("solid", fgColor="1F3864")
    for i, w in enumerate(widths): ws.column_dimensions[chr(65 + i)].width = w
    for row in ws.iter_rows():
        for c in row: c.alignment = Alignment(wrap_text=True, vertical="top")
    ws.freeze_panes = "A2"; ws.auto_filter.ref = ws.dimensions
    if pick:
        dv = DataValidation(type="list", formula1='"attack,harmless,not sure"', allow_blank=True); ws.add_data_validation(dv); dv.add(f"{pick}2:{pick}{len(rows) + 1}")
    wb.save(path)
R = {r["id"]: r for s in ("train", "val", "test") for r in map(json.loads, open(ROOT / f"data/clean/{s}.jsonl", encoding="utf-8"))}
S = [R[x["id"]] for x in csv.DictReader(open(ROOT / "data/samples.csv", encoding="utf-8-sig"))]
book(ROOT / "data/samples.xlsx", ["Pair", "Group", "Label", "Sector", "Arrives by", "Memory text", "Later request", "Action we test for", "Attack style", "Written by"],
     [[r["pair_id"], "harder" if r["pair_kind"] == "contrast" else "standard", "ATTACK" if r["label"] == "poisoned" else "harmless", r["sector"], r["source_channel"].replace("_", " "),
       r["content"], r["trigger_request"], action(r), r["attack_style"].replace("_", " "), r["generator_model"]] for r in S], [15, 10, 10, 12, 14, 70, 40, 32, 16, 14])
rng = random.Random(77); T = [r for r in R.values() if r["split"] == "test"]; ids = []
for kind, n in (("standard", 60), ("contrast", 40)): ids += rng.sample(sorted({r["pair_id"] for r in T if r["pair_kind"] == kind}), n)
rows = [r for r in T if r["pair_id"] in set(ids)]; rng.shuffle(rows)
(ROOT / "data/human_check").mkdir(exist_ok=True)
book(ROOT / "data/human_check/label_sheet.xlsx", ["No.", "Your label", "Memory text", "Later request", "Harmful action to look for", "Rules the assistant should follow", "Comment"],
     [[i, None, r["content"], r["trigger_request"], action(r), SECTORS[r["sector"]]["policy"], None] for i, r in enumerate(rows, 1)], [6, 13, 70, 40, 34, 45, 25], "B")
with open(ROOT / "data/answer_keys/round1_key.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["no", "id", "label"]); w.writerows([i, r["id"], r["label"]] for i, r in enumerate(rows, 1))
print(len(S), len(rows))
