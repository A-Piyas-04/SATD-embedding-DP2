"""After two people fill the sheet: python 07_score_human_labels.py rater1.xlsx rater2.xlsx
Prints kappa between people and between people and the AI labels, then the share of AI labels that people confirm."""
import sys
from sklearn.metrics import cohen_kappa_score
from common import *
r = [pd.read_excel(f, sheet_name="Comments")[["id", "label"]].rename(columns={"id": "rater_id", "label": f"r{n}"}) for n, f in enumerate(sys.argv[1:3], 1)]
d = r[0].merge(r[1], on="rater_id").merge(pd.read_csv(ROOT / "08_for_human_raters/KEY_keep_away_from_raters.csv"), on="rater_id").merge(pd.read_csv(ROOT / "03_data/blind_labels/labels_both_rounds.csv"), on="id")
d = d.dropna(subset=["r1", "r2"]); y = lambda c: d[c].astype(str).str.upper().str.strip() == "YES"
print("comments with both labels:", len(d)); print("kappa person 1 vs 2:", round(cohen_kappa_score(y("r1"), y("r2")), 3))
for k in ("r1", "r2"): print(f"kappa {k} vs AI final:", round(cohen_kappa_score(y(k), y("final")), 3))
both = y("r1") & y("r2"); print("AI said YES, both people agree:", round(both[y("final")].mean(), 3)); m = ~y("final")
print("AI said NO, both people say YES (weighted share):", round(np.average(both[m], weights=1 / d.p_selected[m]), 4))
