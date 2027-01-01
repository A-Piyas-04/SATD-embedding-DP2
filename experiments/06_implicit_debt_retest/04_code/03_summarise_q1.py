"""Summarise Q1: AUC (length-matched negatives, repo bootstrap) and recall at 5% FPR."""
import json
from common import *
D, _ = load_aidev(); T = {}
import glob
S = pd.concat([pd.read_csv(f, keep_default_na=False) for f in sorted(glob.glob(str(ROOT / "05_results/q1_scores_*.csv*")))])
S["half"] = S.half.astype(int); S["s"] = S.s.astype(float); S["i"] = S.i.astype(int)
S = S.join(D[["y", "fam", "nfam", "repo", "half", "t"]].rename(columns={"half": "h2"}), on="i")
ai = D.author_type.eq("ai"); rows = []
def add(model, scene, cond, fam, g):
    # scores from different fits are made comparable by ranking against that fit's own negatives
    z = g.s.copy()
    if scene != "human":
        for _, q in g.groupby("half"): z.loc[q.index] = np.searchsorted(np.sort(q.s[q.y == 0]), q.s, side="right") / max((q.y == 0).sum(), 1)
    g = g.assign(z=z.values); w = len_weights(g.t, g.y)
    a = auc_ci(g.y, g.z, g.repo, w)
    n = (g.y == 0).values; o = np.argsort(g.z.values[n]); cw = np.cumsum(w[n][o]) / w[n].sum()
    wthr = g.z.values[n][o][min(np.searchsorted(cw, .95), n.sum() - 1)]      # threshold on length-matched controls (audit fix)
    thr = np.quantile(g.z[g.y == 0], .95); rows.append(dict(model=model, scene=scene, cond=cond, family=fam or "all", n_pos=int(g.y.sum()),
        auc=a[0], lo=a[1], hi=a[2], auc_unweighted=round(roc_auc_score(g.y, g.z), 4), recall_at_5fpr=round(float((g.z[g.y == 1] > wthr).mean()), 4), recall_at_5fpr_not_length_matched=round(float((g.z[g.y == 1] > thr).mean()), 4)))
S = S.reset_index(drop=True)
for (m, sc, c), g in S.groupby(["model", "scene", "cond"], sort=False):
    if sc == "heldout":
        for f, h in g.groupby("heldout"): add(m, sc, c, f, h.reset_index(drop=True))
    else:
        add(m, sc, c, "", g.reset_index(drop=True))
        for f in FAMILIES: add(m, sc, c, f, g[(g.y == 0) | ((g.fam == f) & (g.nfam == 1))].reset_index(drop=True))
R = pd.DataFrame(rows); R.to_csv(ROOT / "05_results/q1_summary.csv", index=False)
F = R[R.family != "all"]; P = F.pivot_table(index=["model", "scene", "cond"], values=["auc", "recall_at_5fpr"], aggfunc="mean").round(3)
P.to_csv(ROOT / "05_results/q1_family_average.csv"); print(P); print(R[R.family == "all"].to_string())
print(F[F.scene.isin(["seen", "heldout"])].pivot_table(index=["model", "cond", "scene"], columns="family", values="auc").round(3).to_string())
