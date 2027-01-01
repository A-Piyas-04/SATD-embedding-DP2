"""Build the sheet for two human raters: every comment that either AI labeller called debt (or was unsure about), plus random others."""
from common import *
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.worksheet.datavalidation import DataValidation
O = ROOT / "03_data/blind_labels"
b = pd.concat([pd.read_csv(O / "blind_sheet.csv"), pd.read_csv(O / "blind_sheet_round2.csv")]).merge(pd.read_csv(O / "labels_both_rounds.csv"), on="id")
hit = (b.A != "NO") | (b.B != "NO"); r = b[~hit].sample(400 - hit.sum(), random_state=SEED)
s = pd.concat([b[hit], r]).sample(frac=1, random_state=11).reset_index(drop=True); s["rater_id"] = [f"H{i + 1:03d}" for i in range(len(s))]
s["p_selected"] = np.where((s.A != "NO") | (s.B != "NO"), 1.0, len(r) / (~hit).sum())
s[["rater_id", "id", "p_selected"]].to_csv(ROOT / "08_for_human_raters/KEY_keep_away_from_raters.csv", index=False)
F = lambda **k: Font(name="Arial", size=k.pop("size", 11), **k); yel = PatternFill("solid", fgColor="FFFFCC"); wrap = Alignment(wrap_text=True, vertical="top")
wb = Workbook(); i = wb.active; i.title = "Instructions"; i.column_dimensions["A"].width = 110; i.column_dimensions["B"].width = 12
L = [("How to label (two people, separately)", 1), ("1. Save one copy per person. Do not discuss until both are finished.", 0),
     ("2. On the Comments tab, fill only the yellow cells in column E with YES, NO or UNSURE. Column F is for optional notes.", 0),
     ("3. YES = the writer admits THIS code is incomplete, temporary, a shortcut, knowingly poor, or needs later work. No special word is needed.", 0),
     ("4. NO = plain description, usage rules, normal design choices, outside limits, UI placeholders, intended test mocks, fixed bugs.", 0),
     ("5. UNSURE only when the text truly cannot be decided. A workaround for an outside bug counts as YES when presented as a workaround.", 0),
     ("Example: 'for now we return an empty list'  ->  YES", 0), ("Example: 'Returns the number of active users'  ->  NO", 0),
     ("Example: 'placeholder for future optional parameters' in a generated options struct  ->  NO", 0),
     ("Do not open the KEY file. The comments were not chosen at random, so the share of YES here means nothing by itself.", 0)]
for n, (t, h) in enumerate(L, 1): i.cell(n, 1, t).font = F(bold=bool(h), size=14 if h else 11); i.cell(n, 1).alignment = wrap
i["A12"] = "Comments labelled so far"; i["B12"] = "=COUNTA(Comments!E2:E401)"; i["A13"] = "Comments left"; i["B13"] = "=400-B12"
for c in ("A12", "B12", "A13", "B13"): i[c].font = F(bold=True)
w = wb.create_sheet("Comments"); w.append(["id", "language", "test file", "comment", "label", "note"])
for x in s.itertuples():
    t = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", str(x.comment)); w.append([x.rater_id, x.language, "yes" if x.is_test else "no", t, None, None])
    c = w.cell(w.max_row, 4); c.data_type = "s"
for row in w.iter_rows():
    for c in row: c.font = F(bold=c.row == 1); c.alignment = wrap
    if row[0].row > 1: row[4].fill = yel
for c, k in zip("ABCDEF", (8, 13, 10, 95, 12, 30)): w.column_dimensions[c].width = k
w.freeze_panes = "A2"; dv = DataValidation(type="list", formula1='"YES,NO,UNSURE"', allow_blank=True); w.add_data_validation(dv); dv.add("E2:E401")
wb.save(ROOT / "08_for_human_raters/human_rater_sheet.xlsx"); print(len(s), int(hit.sum()))
