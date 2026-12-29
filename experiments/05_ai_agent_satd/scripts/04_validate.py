"""Precision of the SATD word lists on a blind 150-comment sample, and duplicate-robust re-estimates.

Labels were assigned by an AI assistant that saw only file name and text (not the author type).
They are a first pass: two human raters should relabel data/processed/label_sample.csv.
"""
import json, os
import numpy as np, pandas as pd
import statsmodels.api as sm, statsmodels.formula.api as smf
from statsmodels.stats.proportion import proportion_confint
W = os.environ.get("WORK", "data/processed")
YES = [1,3,5,6,9,13,14,15,17,18,19,20,22,24,25,26,29,30,31,33,34,38,39,40,41,42,43,50,51,52,53,54,60,61,63,67,68,69,70,71,72,73,
       76,78,80,81,82,84,85,87,89,90,91,94,95,96,97,99,101,102,105,106,108,110,111,114,115,116,117,120,124,125,126,127,128,136,
       137,140,142,145,146,148,150]
L = pd.read_csv(f"{W}/label_sample.csv"); L["is_satd"] = L.sid.isin(YES).astype(int)
L.to_csv(f"{W}/label_sample_ai_labelled.csv", index=False)
out = {"precision": {}}
for (k, a), g in L.groupby(["kind", "atype"]):
    lo, hi = proportion_confint(g.is_satd.sum(), len(g), method="wilson")
    out["precision"][f"{k}_{a}"] = [int(g.is_satd.sum()), len(g), round(lo, 2), round(hi, 2)]
E = pd.read_parquet(f"{W}/commits.parquet"); S = pd.read_parquet(f"{W}/satd.parquet")
E = E[E.atype.isin(["ai", "human"]) & ~E["merge"] & E.added.between(1, 10000)].copy()
E["is_ai"] = (E.atype == "ai").astype(int)
for c in ["added", "files", "idx"]: E["l_" + c] = np.log1p(E[c])
E["lang2"] = E.lang.where(E.lang.map(E.lang.value_counts()) >= 300, "Other")
S = S[~S.moved].merge(E[["sha", "repo_id", "atype", "pr_id", "idx"]], on="sha").sort_values(["pr_id", "idx"], kind="stable")
def fit(d, y):
    m = smf.glm(f"{y} ~ is_ai + l_added + l_files + C(lang2) + l_idx", d, family=sm.families.Binomial()).fit(cov_type="cluster", cov_kwds={"groups": d.repo_id.values})
    lo, hi = np.exp(m.conf_int().loc["is_ai"])
    return {"or": round(float(np.exp(m.params["is_ai"])), 3), "ci": [round(float(lo), 3), round(float(hi), 3)], "p": float(f"{m.pvalues['is_ai']:.2g}"), "n": len(d)}
out["dedup"] = {}
twin = E.duplicated(["repo_id", "atype", "author", "files", "added", "comments", "lang"]) & (E.added > 20)
out["likely_copied_commits_pct"] = {a: round(100 * float(twin[E.atype == a].mean()), 1) for a in ["ai", "human"]}
for k, sel in {"strict": S.strict, "implicit": S.implicit & ~S.strict}.items():
    s = S[sel]; u = s.drop_duplicates(["repo_id", "key"])
    out["dedup"][k + "_blocks"] = {a: [int((s.atype == a).sum()), int((u.atype == a).sum())] for a in ["ai", "human"]}
    E["y"] = E.sha.isin(u.sha).astype(int)
    kl = E.groupby("atype").added.sum() / 1000
    r = {a: float((u.atype == a).sum() / kl[a]) for a in kl.index}
    p = {a: out["precision"][f"{k}_{a}"][0] / out["precision"][f"{k}_{a}"][1] for a in r}
    out["dedup"][k] = {"pct": {a: round(100 * float(E.y[E.atype == a].mean()), 2) for a in r}, **fit(E, "y"),
                       "without_copied_commits": fit(E[~twin], "y"), "per_kloc": {a: round(v, 3) for a, v in r.items()},
                       "per_kloc_precision_adjusted": {a: round(r[a] * p[a], 3) for a in r}}
u = S[(S.strict | S.implicit)].drop_duplicates(["repo_id", "key"]); E["y"] = E.sha.isin(u.sha).astype(int)
out["dedup"]["explicit_or_implicit"] = {"pct": {a: round(100 * float(E.y[E.atype == a].mean()), 2) for a in ["ai", "human"]}, **fit(E, "y")}
sh = u.assign(imp=~u.strict).groupby("atype").imp.mean()
out["dedup"]["implicit_share_of_all"] = {a: round(100 * float(v), 1) for a, v in sh.items()}
json.dump(out, open(f"{W}/validation.json", "w"), indent=1); print(json.dumps(out))
