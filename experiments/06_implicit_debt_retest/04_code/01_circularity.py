"""Q1. How much of implicit-SATD detection survives when the defining phrases are hidden or never seen?
python 01_circularity.py light | ft [half]
Scenes: seen    = train on all six phrase families (other repos)
        heldout = train without family f, test on family f (other repos)
        human   = train only on human Sutoyo comments, markers removed (MIDE's marker-blind branch setting)
Each scene is run on raw text and on masked text (trigger phrase deleted, random span deleted from negatives)."""

import numpy as np, pandas as pd
from common import *
import json, sys, time
D, trig = load_aidev()
mode = sys.argv[1]; kinds = ["tfidf", "intent", "emb", "emb+intent"] if mode == "light" else ["ft"]
halves = [0, 1] if mode == "light" or len(sys.argv) < 3 else [int(sys.argv[2])]
out = ROOT / f"05_results/q1_scores_{mode}{'' if len(halves) == 2 else halves[0]}.csv"
make = lambda k: FT() if k == "ft" else Light(k)
print(D.groupby("y").size().to_dict(), D[D.y == 1].fam.value_counts().to_dict(), "multi", int((D.nfam > 1).sum()), flush=True)
rows = []
def save(kind, scene, cond, fam, half, te, s):
    rows.append(pd.DataFrame({"model": kind, "scene": scene, "cond": cond, "heldout": fam, "half": half, "i": te.index, "s": np.round(s, 5)}))
    pd.concat(rows).to_csv(out, index=False)
H = load_sutoyo(); H = H[H.ori].drop_duplicates("key").copy(); H["t"] = H.t.map(strip_markers); H["yy"] = (H.y != "Not").astype(int)
for kind in kinds:
    for cond, col in (("raw", "t"), ("masked", "masked")):
        for half in halves:
            tr, te = D[D.half != half], D[D.half == half]
            t0 = time.time(); m = make(kind).fit(tr[col], tr.y); save(kind, "seen", cond, "", half, te, m.score(te[col]))
            for f in (FAMILIES if kind != "ft" or cond == "masked" else []):
                trf = tr[~tr[f]]; tef = te[(te.y == 0) | (te[f] & (te.nfam == 1))]
                save(kind, "heldout", cond, f, half, tef, make(kind).fit(trf[col], trf.y).score(tef[col]))
            print(kind, cond, half, round(time.time() - t0), "s", flush=True)
    # human-only training; one fit, tested on raw and masked AI/human comments of the test halves
    h = H if kind != "ft" else pd.concat([H[H.yy == 1], H[H.yy == 0].sample(4000, random_state=SEED)])
    m = make(kind).fit(h.t, h.yy); te = D[D.half.isin(halves)]
    for cond, col in (("raw", "t"), ("masked", "masked")): save(kind, "human", cond, "", -1, te, m.score(te[col]))
    print(kind, "human done", flush=True)
