"""Q5. Fine-tuned transformer and frozen embeddings under random vs family-grouped splits (typing SATD).
python 02_leakage.py <artifact> <light|ft> [number of folds to run]"""
import sys, time
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from xgboost import XGBClassifier
from common import *
name, mode = sys.argv[1:3]; nf = int(sys.argv[3]) if len(sys.argv) > 3 else 5
d = load_sutoyo(name); d = d[d.y != "Not"].reset_index(drop=True); y = d.y.values; o = d.ori.values
print(name, len(d), "orig", o.sum(), d.fam.nunique(), "families", flush=True)
splits = {"random": list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(d.t, y)),
          "grouped": list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(d.t, y, d.fam))}
lab = np.unique(y); R = []
def light(tr, te, k):
    if k in ("tfidf", "emb"): m = Light(k).fit(d.t[tr], y[tr]); return m.m.predict(m.X(list(d.t[te])))
    yi = np.searchsorted(lab, y[tr])
    return lab[XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, tree_method="hist", n_jobs=2, random_state=SEED)
               .fit(embed(list(d.t[tr])), yi).predict(embed(list(d.t[te])))]
for reg, S in splits.items():
    for f, (tr, te) in enumerate(S[:nf]):
        leak = np.isin(d.fam.values[te], d.fam.values[tr])
        for k in (["tfidf", "emb", "emb_xgb"] if mode == "light" else ["ft"]):
            for aug in ([True, False] if reg == "grouped" and mode == "light" else [True]):
                q = tr if aug else tr[o[tr]]; t0 = time.time()
                p = FT(epochs=4, cap=None).fit(d.t.values[q], y[q]).predict(d.t.values[te]) if k == "ft" else light(q, te, k)
                R.append(pd.DataFrame({"artifact": name, "model": k, "split": reg, "aug": aug, "fold": f, "i": te, "y": y[te], "p": p,
                                       "ori": o[te], "fam": d.fam.values[te], "leak": leak}))
                pd.concat(R).to_csv(ROOT / f"05_results/q5_preds_{name}_{mode}.csv", index=False)
                print(reg, f, k, aug, round(time.time() - t0), "s", flush=True)
