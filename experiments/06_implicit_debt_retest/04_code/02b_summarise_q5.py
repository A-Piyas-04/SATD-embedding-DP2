from common import *
import glob
from sklearn.metrics import f1_score
R = []
for f in sorted(glob.glob(str(ROOT / "05_results/q5_preds_*.csv"))):
    d = pd.read_csv(f); lab = sorted(d.y.unique())
    for (a, m, s, g), x in d.groupby(["artifact", "model", "split", "aug"]):
        if x.fold.nunique() < 5: continue            # incomplete run (audit fix)
        for sc, q in (("all rows", x), ("originals only", x[x.ori])):
            c, u = pd.factorize(q.fam); r = np.random.default_rng(SEED); B = []; y, p = q.y.values, q.p.values
            by = pd.Series(np.arange(len(q))).groupby(c).apply(np.array).tolist()
            for _ in range(300):
                i = np.concatenate([by[j] for j in r.integers(0, len(by), len(by))]); B.append(f1_score(y[i], p[i], average="macro", labels=lab, zero_division=0))
            R.append(dict(artifact=a, model=m, split=s, train_aug=g, scored_on=sc, folds=x.fold.nunique(), n=len(q), leak_pct=round(100 * q.leak.mean(), 1),
                macro_f1=round(f1_score(y, p, average="macro", labels=lab, zero_division=0), 3), lo=round(np.percentile(B, 2.5), 3), hi=round(np.percentile(B, 97.5), 3)))
R = pd.DataFrame(R); R.to_csv(ROOT / "05_results/q5_summary.csv", index=False)
print(R[((R.split == "random") & (R.scored_on == "all rows")) | ((R.split == "grouped") & (R.scored_on == "originals only"))].to_string())
