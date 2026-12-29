"""Statistics linking AI authorship to SATD. Reads the output of 01_mine_aidev.py.

Writes <WORK>/measures.json and prints it.   python 02_link_measures.py
"""
import json
import os
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.contingency_tables import StratifiedTable, Table2x2

warnings.filterwarnings("ignore")
WORK = os.environ.get("WORK", "work")
RAW = os.environ.get("RAW", WORK)
MAX_ADDED = 10_000            # bulk imports are not authored line by line
RNG = np.random.default_rng(42)
out = {}


def r(x, n=4):
    if isinstance(x, (list, tuple, np.ndarray)):
        return [r(i, n) for i in x]
    x = float(x)
    return x if not np.isfinite(x) else float(f"{x:.{n}g}")


def term(fit, name):
    lo, hi = fit.conf_int().loc[name]
    return {"ratio": r(np.exp(fit.params[name])), "ci": r([np.exp(lo), np.exp(hi)]),
            "p": r(fit.pvalues[name]), "n": int(fit.nobs)}


def clustered(formula, d, family):
    return smf.glm(formula, d, family=family).fit(cov_type="cluster", cov_kwds={"groups": d.repo_id.values})


def boot_ratio(d, num, den, n=1000):
    """AI/human ratio of pooled rates, resampling repositories."""
    g = d.groupby(["repo_id", "is_ai"])[[num, den]].sum().unstack(fill_value=0)
    a, h = g[num].get(1), g[num].get(0)
    A, H = g[den].get(1), g[den].get(0)
    v = np.column_stack([a, A, h, H]).astype(float)
    pick = RNG.integers(0, len(v), (n, len(v)))
    s = v[pick].sum(1)
    ratio = (s[:, 0] / s[:, 1]) / (s[:, 2] / s[:, 3])
    t = v.sum(0)
    return {"ai": r(t[0] / t[1]), "human": r(t[2] / t[3]), "ratio": r((t[0] / t[1]) / (t[2] / t[3])),
            "ci": r(np.nanpercentile(ratio, [2.5, 97.5]))}


CM = pd.read_parquet(f"{WORK}/commits.parquet")
S = pd.read_parquet(f"{WORK}/satd.parquet")
O = pd.read_parquet(f"{WORK}/pr_order.parquet")
P = pd.read_parquet(f"{RAW}/pull_request.parquet", columns=["id", "agent", "state", "created_at", "closed_at", "merged_at"])

E = CM[CM.atype.isin(["ai", "human"]) & ~CM["merge"] & (CM.added > 0)].copy()
out["n_dropped_bulk"] = int((E.added > MAX_ADDED).sum())
E = E[E.added <= MAX_ADDED]
E["is_ai"] = (E.atype == "ai").astype(int)
E["kloc"] = E.added / 1000
E["log_added"], E["log_files"] = np.log1p(E.added), np.log1p(E.files)
E["log_comments"] = np.log1p(E.comments)
E["log_idx"] = np.log1p(E.idx)
for c in ["strict", "strict_all", "paper", "paper_all", "implicit"]:
    E["has_" + c] = (E["n_" + c] > 0).astype(int)
out["sample"] = {"commits": E.atype.value_counts().to_dict(), "agents": E.agent.value_counts().to_dict(),
                 "repos": int(E.repo_id.nunique()),
                 "repos_with_both": int((E.groupby("repo_id").is_ai.nunique() == 2).sum()),
                 "kloc": {k: r(v) for k, v in E.groupby("atype").kloc.sum().items()},
                 "comments": {k: int(v) for k, v in E.groupby("atype").comments.sum().items()},
                 "satd_blocks_new": {k: int(v) for k, v in E.groupby("atype").n_strict.sum().items()},
                 "satd_blocks_with_moved": {k: int(v) for k, v in E.groupby("atype").n_strict_all.sum().items()},
                 "median_added": {k: r(v) for k, v in E.groupby("atype").added.median().items()}}

# M1 unadjusted odds ratio, M1b stratified within repository
out["M1_odds_ratio"] = {}
both = E[E.groupby("repo_id").is_ai.transform("nunique") == 2]
for k in ["strict", "strict_all", "paper", "paper_all", "implicit"]:
    y = "has_" + k
    t = pd.crosstab(E.is_ai, E[y]).reindex(index=[1, 0], columns=[1, 0], fill_value=0).values
    T = Table2x2(t)
    tabs = [pd.crosstab(g.is_ai, g[y]).reindex(index=[1, 0], columns=[1, 0], fill_value=0).values
            for _, g in both.groupby("repo_id") if g[y].any()]
    mh = StratifiedTable(tabs)
    chi = stats.chi2_contingency(t)
    out["M1_odds_ratio"][k] = {
        "ai_pct": r(100 * t[0, 0] / t[0].sum()), "human_pct": r(100 * t[1, 0] / t[1].sum()),
        "or": r(T.oddsratio), "ci": r(T.oddsratio_confint()), "rr": r(T.riskratio),
        "chi2": r(chi[0]), "p": r(chi[1]), "phi": r(np.sqrt(chi[0] / t.sum())),
        "mh_within_repo_or": r(mh.oddsratio_pooled), "mh_ci": r(mh.oddsratio_pooled_confint()),
        "mh_p": r(mh.test_null_odds().pvalue), "mh_repos": len(tabs)}

# M2 density per 1000 added lines and per comment, repo bootstrap
out["M2_density"] = {k: {"per_kloc": boot_ratio(E, "n_" + k, "kloc"), "per_comment": boot_ratio(E, "n_" + k, "comments")}
                     for k in ["strict", "paper", "implicit"]}
out["M2_comment_density_per_line"] = boot_ratio(E, "comments", "added")

# M3 adjusted logistic models, repository-clustered errors
top = E.lang.value_counts()
E["lang2"] = E.lang.where(E.lang.map(top) >= 300, "Other")
out["M3_logit"] = {}
B = sm.families.Binomial()
for k in ["strict", "paper", "implicit"]:
    y = "has_" + k
    m = {"crude": f"{y} ~ is_ai", "size": f"{y} ~ is_ai + log_added + log_files",
         "size_lang_pos": f"{y} ~ is_ai + log_added + log_files + C(lang2) + log_idx",
         "plus_comments": f"{y} ~ is_ai + log_added + log_files + C(lang2) + log_idx + log_comments"}
    out["M3_logit"][k] = {n: term(clustered(f, E, B), "is_ai") for n, f in m.items()}
fit = clustered("has_strict ~ is_ai + log_added + log_files + C(lang2) + log_idx", E, B)
out["M3_other_terms"] = {n: term(fit, n) for n in ["log_added", "log_files", "log_idx"]}
G = E.copy()
G["who"] = np.where(G.is_ai == 1, G.agent, "Human")
G = G[G.who.map(G.who.value_counts()) >= 200]
fit = clustered("has_strict ~ C(who, Treatment('Human')) + log_added + log_files + C(lang2) + log_idx", G, B)
out["M3_by_agent"] = {n.split("[T.")[1][:-1]: term(fit, n) for n in fit.params.index if n.startswith("C(who")}
out["raw_by_agent"] = {k: {"commits": len(g), "pct_strict": r(100 * g.has_strict.mean()), "pct_implicit": r(100 * g.has_implicit.mean()),
                           "satd_per_kloc": r(g.n_strict.sum() / g.kloc.sum())} for k, g in G.groupby("who")}
q = pd.qcut(E.added, 5, duplicates="drop")
out["rate_by_size"] = [{"bin": str(b), **{("ai" if a else "human"): r(100 * g2.has_strict.mean()) for a, g2 in g.groupby("is_ai")}}
                       for b, g in E.groupby(q)]
# sensitivity: excluding the 5 biggest repositories; first commit in PR only; no size cap
big = E.repo_id.value_counts().index[:5]
F = "has_strict ~ is_ai + log_added + log_files + C(lang2) + log_idx"
out["M3_sensitivity"] = {"without_top5_repos": term(clustered(F, E[~E.repo_id.isin(big)], B), "is_ai"),
                         "repos_with_both_only": term(clustered(F, E[E.repo_id.isin(both.repo_id)], B), "is_ai"),
                         "followup_commits_only": term(clustered(F, E[E.idx > 0], B), "is_ai"),
                         "same_pr_population": term(clustered(F, E[E.pr_agent.isin(["Copilot", "Devin", "Google_Jules"])], B), "is_ai"),
                         "implicit_same_pr_population": term(clustered(F.replace("has_strict", "has_implicit"), E[E.pr_agent.isin(["Copilot", "Devin", "Google_Jules"])], B), "is_ai"),
                         "implicit_followup_only": term(clustered(F.replace("has_strict", "has_implicit"), E[E.idx > 0], B), "is_ai")}
# within the same pull request: PRs holding both AI and human commits
W2 = E[E.groupby("pr_id").is_ai.transform("nunique") == 2]
out["M1c_within_pr"] = {"prs": int(W2.pr_id.nunique())}
for k in ["strict", "implicit"]:
    y = "has_" + k
    tabs = [pd.crosstab(g.is_ai, g[y]).reindex(index=[1, 0], columns=[1, 0], fill_value=0).values for _, g in W2.groupby("pr_id") if g[y].any()]
    mh = StratifiedTable(tabs)
    out["M1c_within_pr"][k] = {"or": r(mh.oddsratio_pooled), "ci": r(mh.oddsratio_pooled_confint()), "p": r(mh.test_null_odds().pvalue), "informative_prs": len(tabs)}

# M4 repayment inside the pull request, time axis = later commits in the PR
O = O[~O["merge"]].sort_values(["pr_id", "idx"])
O["pos"] = O.groupby("pr_id").cumcount()
O["last"] = O.groupby("pr_id").pos.transform("max")
D = pd.read_parquet(f"{WORK}/deleted.parquet").merge(O[["sha", "pr_id", "pos", "atype"]], on="sha")
dels = {}
for k, pid, pos, a in zip(D.key, D.pr_id, D.pos, D.atype):
    dels.setdefault((pid, k), []).append((pos, a))
adds = S[S.strict].merge(O[["sha", "pr_id", "pos"]], on="sha")
readd = {}
for key, pid, pos in zip(adds.key, adds.pr_id, adds.pos):
    for k in key.split("|"):
        readd.setdefault((pid, k), set()).add(pos)
I = S[S.strict & ~S.moved].merge(O[["sha", "pr_id", "pos", "last", "atype", "agent", "repo_id", "pr_agent"]], on="sha")
I = I[I.atype.isin(["ai", "human"]) & I.sha.isin(E.sha)].drop_duplicates(["pr_id", "key"])
rows = []
for key, pid, pos, last in zip(I.key, I.pr_id, I.pos, I["last"]):
    best = None
    for k in key.split("|"):
        for p2, a2 in dels.get((pid, k), ()):
            if p2 > pos and p2 not in readd.get((pid, k), ()) and (best is None or p2 < best[0]):
                best = (p2, a2)
    rows.append((best[0] - pos, 1, best[1], best[0]) if best else (last - pos, 0, None, None))
I[["T", "removed", "remover", "rpos"]] = rows
has_new = set(zip(I.pr_id, I.pos))
I["reworded"] = [rm == 1 and (q, rp) in has_new for rm, q, rp in zip(I.removed, I.pr_id, I.rpos)]
I["log_pos"] = np.log1p(I.pos.astype(float))
I["is_ai"] = (I.atype == "ai").astype(int)
K = I[I["T"] > 0].copy()
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import logrank_test
a, h = K[K.is_ai == 1], K[K.is_ai == 0]
lr = logrank_test(a["T"], h["T"], a.removed, h.removed)
cph = CoxPHFitter().fit(K[["T", "removed", "is_ai", "repo_id"]].astype({"T": float}), "T", "removed", cluster_col="repo_id")
s = cph.summary.loc["is_ai"]
def cox(d, cols=()):
    z = CoxPHFitter().fit(d[["T", "removed", "is_ai", "repo_id", *cols]].astype({"T": float}), "T", "removed", cluster_col="repo_id").summary.loc["is_ai"]
    return {"hr": r(z["exp(coef)"]), "ci": r([z["exp(coef) lower 95%"], z["exp(coef) upper 95%"]]), "p": r(z["p"]), "n": len(d)}
cox_sens = {"adjusted_position": cox(K, ["log_pos"]), "reworded_not_removed": cox(K.assign(removed=np.where(K.reworded, 0, K.removed).astype(int))),
            "same_pr_population": cox(K[K.pr_agent.isin(["Copilot", "Devin", "Google_Jules"])], ["log_pos"])}
km = {}
for n, g in (("ai", a), ("human", h)):
    f = KaplanMeierFitter().fit(g["T"], g.removed)
    km[n] = {str(t): r(f.predict(t)) for t in [1, 2, 3, 5, 10, 15, 20]}
X = pd.crosstab(I.atype[I.removed == 1], I.remover[I.removed == 1])
out["M4_repayment"] = {"introduced": I.atype.value_counts().to_dict(), "with_followup": {"ai": len(a), "human": len(h)},
                       "removed_pct": {"ai": r(100 * a.removed.mean()), "human": r(100 * h.removed.mean())},
                       "logrank_p": r(lr.p_value), "cox_hr_ai": r(s["exp(coef)"]),
                       "cox_ci": r([s["exp(coef) lower 95%"], s["exp(coef) upper 95%"]]), "cox_p": r(s["p"]),
                       "cox_sensitivity": cox_sens, "reworded_share_of_removed": r(I.reworded[I.removed == 1].mean()), "km_survival": km, "who_removes": {i: {c: int(X.loc[i, c]) for c in X} for i in X.index}}

# M5 repository-level correlation
R = E.groupby("repo_id").agg(n=("is_ai", "size"), ai=("is_ai", "mean"), satd=("n_strict", "sum"), kloc=("kloc", "sum"), imp=("n_implicit", "sum"))
R = R[R.n >= 20]
rho = {k: stats.spearmanr(R.ai, R[c] / R.kloc) for k, c in (("strict", "satd"), ("implicit", "imp"))}
out["M5_repo_spearman"] = {"repos": len(R), **{k: {"rho": r(v[0]), "p": r(v[1])} for k, v in rho.items()}}

# M6 pull-request outcome (all agents, closed PRs)
N = CM[~CM["merge"]].groupby("pr_id").agg(satd=("n_strict", "sum"), imp=("n_implicit", "sum"), added=("added", "sum"), commits=("sha", "size"), repo_id=("repo_id", "first"))
Q = P.merge(N, left_on="id", right_index=True)
Q = Q[Q.closed_at.notna() & (Q.added > 0) & (Q.added <= MAX_ADDED)].copy()
Q["merged"], Q["has"], Q["himp"] = Q.merged_at.notna().astype(int), (Q.satd > 0).astype(int), (Q.imp > 0).astype(int)
Q["la"], Q["lc"] = np.log1p(Q.added), np.log1p(Q.commits)
t = pd.crosstab(Q.has, Q.merged)
f2 = clustered("merged ~ has + himp + la + lc + C(agent)", Q, B)
Q["hours"] = (pd.to_datetime(Q.closed_at) - pd.to_datetime(Q.created_at)).dt.total_seconds() / 3600
u = stats.mannwhitneyu(Q.hours[Q.has == 1], Q.hours[Q.has == 0])
n1, n0 = (Q.has == 1).sum(), (Q.has == 0).sum()
out["M6_pr_outcome"] = {"prs": len(Q), "with_satd": int(n1), "merged_pct_satd": r(100 * Q.merged[Q.has == 1].mean()),
                        "merged_pct_none": r(100 * Q.merged[Q.has == 0].mean()), "chi2_p": r(stats.chi2_contingency(t)[1]),
                        "crude": term(clustered("merged ~ has", Q, B), "has"), "adjusted": term(f2, "has"),
                        "adjusted_implicit": term(f2, "himp"),
                        "median_hours": r([Q.hours[Q.has == 1].median(), Q.hours[Q.has == 0].median()]),
                        "cliffs_delta_hours": r(2 * u.statistic / (n1 * n0) - 1), "mwu_p": r(u.pvalue)}

# Data-quality facts
W = S[S.sha.isin(E.sha) & S.strict].merge(E[["sha", "atype"]], on="sha")
out["moved_pct"] = {k: r(100 * v) for k, v in W.groupby("atype").moved.mean().items()}
out["first_commit_is_initial_plan_note"] = "position in PR follows GitHub API order"

# Benjamini-Hochberg over the headline tests
from statsmodels.stats.multitest import multipletests
heads = {"M1b strict within-repo": out["M1_odds_ratio"]["strict"]["mh_p"], "M3 strict adjusted": out["M3_logit"]["strict"]["size_lang_pos"]["p"],
         "M3 implicit adjusted": out["M3_logit"]["implicit"]["size_lang_pos"]["p"], "M4 Cox": out["M4_repayment"]["cox_p"],
         "M5 strict": out["M5_repo_spearman"]["strict"]["p"], "M6 adjusted": out["M6_pr_outcome"]["adjusted"]["p"]}
out["BH_adjusted_p"] = dict(zip(heads, r(multipletests(list(heads.values()), method="fdr_bh")[1])))
json.dump(out, open(f"{WORK}/measures.json", "w"), indent=1)
print(json.dumps(out, separators=(",", ":")))

# Blind sample for manual labelling (authorship kept in a separate column file)
Z = S[~S.moved].merge(E[["sha", "atype"]], on="sha")
Z["kind"] = np.where(Z.strict, "strict", np.where(Z.implicit, "implicit", "paper_only"))
smp = pd.concat([g.sample(min(25, len(g)), random_state=7) for _, g in Z.groupby(["kind", "atype"])]).sample(frac=1, random_state=7)
smp.insert(0, "sid", range(1, len(smp) + 1))
smp.to_csv(f"{WORK}/label_sample.csv", index=False)
