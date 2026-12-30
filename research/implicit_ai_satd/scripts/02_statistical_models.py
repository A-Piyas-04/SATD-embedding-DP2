#!/usr/bin/env python3
"""
02_statistical_models.py
========================
Comprehensive empirical statistical analysis (M1-M6 + production-file sensitivity +
code-diff shortcut co-occurrence + explicit vs implicit in-PR survival + M6 PR
outcomes) for:
  "Hidden in Plain Sight: Implicit Self-Admitted Technical Debt in AI-Agent Code"

Inputs (from 01_mine_aidev_extended.py):
  - data/processed/commits_ext.parquet
  - data/processed/satd_ext.parquet
  - data/processed/deleted_ext.parquet
  - data/processed/pr_order_ext.parquet
  - data/processed/unseeded_sample.csv
  - data/raw/aidev_v4/pull_request.parquet

Output:
  - results/empirical_results.json
"""
from __future__ import annotations

import json
import math
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import logrank_test
from scipy import stats
from statsmodels.stats.contingency_tables import StratifiedTable, Table2x2
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")

RESEARCH_ROOT = Path("/home/antigravity/A-Piyas-04/SATD-embedding-DP2/research/implicit_ai_satd")
PROC = Path(os.environ.get("PROC", str(RESEARCH_ROOT / "data" / "processed")))
RAW = Path(os.environ.get("RAW", str(RESEARCH_ROOT / "data" / "raw" / "aidev_v4")))
RESULTS = Path(os.environ.get("RESULTS", str(RESEARCH_ROOT / "results")))
MAX_ADDED = 10_000
RNG = np.random.default_rng(42)


def r(x, n=4):
    if x is None:
        return None
    if isinstance(x, (list, tuple, np.ndarray)):
        return [r(i, n) for i in x]
    x = float(x)
    if not np.isfinite(x):
        return None
    return float(f"{x:.{n}g}")


def wilson_ci(k: int, n: int, z: float = 1.959963984540054):
    if n == 0:
        return [None, None]
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)
    return [r(max(0.0, 100.0 * (center - half))), r(min(100.0, 100.0 * (center + half)))]


def term_or(fit, name: str):
    if name not in fit.params.index:
        return None
    lo, hi = fit.conf_int().loc[name]
    return {
        "ratio": r(np.exp(fit.params[name])),
        "ci": r([np.exp(lo), np.exp(hi)]),
        "p": r(fit.pvalues[name]),
        "n": int(fit.nobs),
    }


def term_coef(fit, name: str):
    if name not in fit.params.index:
        return None
    lo, hi = fit.conf_int().loc[name]
    return {
        "coef": r(fit.params[name]),
        "ci": r([lo, hi]),
        "pct_change": r(100.0 * (np.exp(fit.params[name]) - 1.0)),
        "p": r(fit.pvalues[name]),
        "n": int(fit.nobs),
    }


def clustered_glm(formula: str, d: pd.DataFrame, family=None):
    if family is None:
        family = sm.families.Binomial()
    return smf.glm(formula, d, family=family).fit(
        cov_type="cluster", cov_kwds={"groups": d["repo_id"].values}
    )


def clustered_ols(formula: str, d: pd.DataFrame):
    return smf.ols(formula, d).fit(
        cov_type="cluster", cov_kwds={"groups": d["repo_id"].values}
    )


def boot_ratio(d: pd.DataFrame, num: str, den: str, n: int = 1000):
    """AI/human ratio of pooled rates, resampling repositories."""
    g = d.groupby(["repo_id", "is_ai"])[[num, den]].sum().unstack(fill_value=0)
    a = g[num].get(1, pd.Series(0.0, index=g.index)).values
    h = g[num].get(0, pd.Series(0.0, index=g.index)).values
    A = g[den].get(1, pd.Series(0.0, index=g.index)).values
    H = g[den].get(0, pd.Series(0.0, index=g.index)).values
    v = np.column_stack([a, A, h, H]).astype(float)
    pick = RNG.integers(0, len(v), (n, len(v)))
    s = v[pick].sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        ai_b = s[:, 0] / s[:, 1]
        hu_b = s[:, 2] / s[:, 3]
        ratio = ai_b / hu_b
    t = v.sum(0)
    ai_rate = t[0] / t[1] if t[1] > 0 else np.nan
    hu_rate = t[2] / t[3] if t[3] > 0 else np.nan
    rr = ai_rate / hu_rate if hu_rate > 0 else np.nan
    finite = ratio[np.isfinite(ratio)]
    ci = np.nanpercentile(finite, [2.5, 97.5]) if len(finite) else [np.nan, np.nan]
    return {"ai": r(ai_rate), "human": r(hu_rate), "ratio": r(rr), "ci": r(ci)}


def mh_tabs_fast(df_sub: pd.DataFrame, group_col: str, y: str):
    if df_sub.empty:
        return []
    g = df_sub.groupby([group_col, "is_ai"], sort=False)[y].agg(["sum", "count"]).unstack(fill_value=0)
    if 1 not in g["sum"].columns or 0 not in g["sum"].columns:
        return []
    a11 = g["sum"][1].values.astype(float)
    a10 = (g["count"][1] - g["sum"][1]).values.astype(float)
    a01 = g["sum"][0].values.astype(float)
    a00 = (g["count"][0] - g["sum"][0]).values.astype(float)
    keep = (a11 + a01) > 0
    return [
        np.array([[a11[i], a10[i]], [a01[i], a00[i]]], dtype=float)
        for i in np.flatnonzero(keep)
    ]


def m1_block(df: pd.DataFrame, outcomes: list[str], prefix: str = "has_"):
    """Compute crude OR, Mantel-Haenszel within-repo OR, and within-PR MH OR."""
    res_m1 = {}
    res_m1c = {}
    both_repo = df[df.groupby("repo_id").is_ai.transform("nunique") == 2]
    both_pr = df[df.groupby("pr_id").is_ai.transform("nunique") == 2]
    res_m1c["prs_with_both"] = int(both_pr["pr_id"].nunique())

    for k in outcomes:
        y = prefix + k
        t = pd.crosstab(df.is_ai, df[y]).reindex(index=[1, 0], columns=[1, 0], fill_value=0).values
        T = Table2x2(t)
        chi = stats.chi2_contingency(t)
        tabs_r = mh_tabs_fast(both_repo, "repo_id", y)
        if tabs_r:
            mh = StratifiedTable(tabs_r)
            mh_or = r(mh.oddsratio_pooled)
            mh_ci = r(mh.oddsratio_pooled_confint())
            mh_p = r(mh.test_null_odds().pvalue)
        else:
            mh_or, mh_ci, mh_p = None, [None, None], None

        res_m1[k] = {
            "ai_pos": int(t[0, 0]),
            "ai_total": int(t[0].sum()),
            "human_pos": int(t[1, 0]),
            "human_total": int(t[1].sum()),
            "ai_pct": r(100.0 * t[0, 0] / t[0].sum()) if t[0].sum() else None,
            "human_pct": r(100.0 * t[1, 0] / t[1].sum()) if t[1].sum() else None,
            "or": r(T.oddsratio),
            "ci": r(T.oddsratio_confint()),
            "rr": r(T.riskratio),
            "chi2": r(chi[0]),
            "p": r(chi[1]),
            "phi": r(np.sqrt(chi[0] / t.sum())) if t.sum() else None,
            "mh_within_repo_or": mh_or,
            "mh_ci": mh_ci,
            "mh_p": mh_p,
            "mh_repos": len(tabs_r),
        }

        tabs_p = mh_tabs_fast(both_pr, "pr_id", y)
        if tabs_p:
            mhp = StratifiedTable(tabs_p)
            res_m1c[k] = {
                "or": r(mhp.oddsratio_pooled),
                "ci": r(mhp.oddsratio_pooled_confint()),
                "p": r(mhp.test_null_odds().pvalue),
                "informative_prs": len(tabs_p),
            }
        else:
            res_m1c[k] = {"or": None, "ci": [None, None], "p": None, "informative_prs": 0}

    return res_m1, res_m1c


def compare_binary_groups(g1_pos: int, g1_tot: int, g2_pos: int, g2_tot: int):
    """2x2 comparison of group 1 vs group 2 (OR, 95% CI, chi2 p, Fisher exact p)."""
    t = np.array([[g1_pos, g1_tot - g1_pos], [g2_pos, g2_tot - g2_pos]], dtype=float)
    T = Table2x2(t)
    chi = stats.chi2_contingency(t)
    fish_or, fish_p = stats.fisher_exact(t.astype(int))
    return {
        "g1_pct": r(100.0 * g1_pos / g1_tot) if g1_tot else None,
        "g2_pct": r(100.0 * g2_pos / g2_tot) if g2_tot else None,
        "g1_n": int(g1_tot),
        "g2_n": int(g2_tot),
        "or": r(T.oddsratio),
        "ci": r(T.oddsratio_confint()),
        "fisher_or": r(fish_or),
        "fisher_p": r(fish_p),
        "chi2": r(chi[0]),
        "chi2_p": r(chi[1]),
    }


def run_m4_survival(S: pd.DataFrame, O: pd.DataFrame, D: pd.DataFrame, valid_shas: set, mask: pd.Series):
    """Run in-PR Kaplan-Meier & CoxPH survival for the SATD subset selected by mask."""
    D_ord = D.merge(O[["sha", "pr_id", "pos", "atype"]], on="sha", how="inner")
    dels: dict[tuple[int, str], list[tuple[int, str]]] = {}
    for k, pid, pos, a in zip(D_ord.key, D_ord.pr_id, D_ord.pos, D_ord.atype):
        dels.setdefault((pid, k), []).append((pos, a))

    adds = S.loc[mask, ["sha", "key"]].merge(O[["sha", "pr_id", "pos"]], on="sha", how="inner")
    readd: dict[tuple[int, str], set[int]] = {}
    for key, pid, pos in zip(adds.key, adds.pr_id, adds.pos):
        for k in key.split("|"):
            readd.setdefault((pid, k), set()).add(pos)

    I = S[mask & ~S["moved"]].drop(columns=[c for c in ["pr_id", "atype", "agent", "repo_id", "pr_agent"] if c in S.columns]).merge(
        O[["sha", "pr_id", "pos", "last", "atype", "agent", "repo_id", "pr_agent"]],
        on="sha",
        how="inner",
    )
    I = I[I.atype.isin(["ai", "human"]) & I.sha.isin(valid_shas)].drop_duplicates(["pr_id", "key"]).copy()

    rows = []
    for key, pid, pos, last in zip(I.key, I.pr_id, I.pos, I["last"]):
        best = None
        for k in key.split("|"):
            for p2, a2 in dels.get((pid, k), ()):
                if p2 > pos and p2 not in readd.get((pid, k), ()) and (best is None or p2 < best[0]):
                    best = (p2, a2)
        rows.append((best[0] - pos, 1, best[1], best[0]) if best else (last - pos, 0, None, None))
    I["T"] = [float(x[0]) for x in rows]
    I["removed"] = [int(x[1]) for x in rows]
    I["remover"] = [x[2] for x in rows]
    I["rpos"] = [x[3] for x in rows]
    has_new = set(zip(I.pr_id, I.pos))
    I["reworded"] = [rm == 1 and (q, rp) in has_new for rm, q, rp in zip(I.removed, I.pr_id, I.rpos)]
    I["log_pos"] = np.log1p(I.pos.astype(float))
    I["is_ai"] = (I.atype == "ai").astype(int)

    K = I[I["T"] > 0].copy()
    a, h = K[K.is_ai == 1], K[K.is_ai == 0]

    def fit_cox(df_c, cov_col="is_ai", extra_cols=()):
        if len(df_c) < 10 or df_c["removed"].sum() < 2 or df_c[cov_col].nunique() < 2:
            return {"hr": None, "ci": [None, None], "p": None, "n": int(len(df_c)), "events": int(df_c["removed"].sum())}
        cols = ["T", "removed", cov_col, "repo_id", *extra_cols]
        sub = df_c[cols].astype({"T": float})
        for pen in (0.0, 1e-4, 1e-2):
            try:
                cph = CoxPHFitter(penalizer=pen).fit(sub, "T", "removed", cluster_col="repo_id")
                z = cph.summary.loc[cov_col]
                return {
                    "hr": r(z["exp(coef)"]),
                    "ci": r([z["exp(coef) lower 95%"], z["exp(coef) upper 95%"]]),
                    "p": r(z["p"]),
                    "n": int(len(sub)),
                    "events": int(sub["removed"].sum()),
                }
            except Exception:
                continue
        return {"hr": None, "ci": [None, None], "p": None, "n": int(len(sub)), "events": int(sub["removed"].sum())}

    lr_p = r(logrank_test(a["T"], h["T"], a.removed, h.removed).p_value) if (len(a) > 0 and len(h) > 0) else None
    cox_main = fit_cox(K)
    cox_sens = {
        "adjusted_position": fit_cox(K, "is_ai", ["log_pos"]),
        "reworded_not_removed": fit_cox(K.assign(removed=np.where(K.reworded, 0, K.removed).astype(int))),
        "same_pr_population": fit_cox(K[K.pr_agent.isin(["Copilot", "Devin", "Google_Jules"])], "is_ai", ["log_pos"]),
    }

    km = {}
    for nm, g in (("ai", a), ("human", h)):
        if len(g) > 0:
            kmf = KaplanMeierFitter().fit(g["T"], g.removed)
            km[nm] = {str(t): r(kmf.predict(t)) for t in [1, 2, 3, 5, 10, 15, 20]}
        else:
            km[nm] = {}

    X = pd.crosstab(I.atype[I.removed == 1], I.remover[I.removed == 1])
    who_removes = {i: {c: int(X.loc[i, c]) for c in X.columns} for i in X.index}

    reword_share = {
        "overall": r(I.reworded[I.removed == 1].mean()) if (I.removed == 1).any() else None,
        "ai": r(I.reworded[(I.removed == 1) & (I.is_ai == 1)].mean()) if ((I.removed == 1) & (I.is_ai == 1)).any() else None,
        "human": r(I.reworded[(I.removed == 1) & (I.is_ai == 0)].mean()) if ((I.removed == 1) & (I.is_ai == 0)).any() else None,
    }

    res = {
        "introduced": {k: int(v) for k, v in I.atype.value_counts().items()},
        "with_followup": {"ai": int(len(a)), "human": int(len(h))},
        "removed_events": {"ai": int(a.removed.sum()), "human": int(h.removed.sum())},
        "removed_pct": {
            "ai": r(100.0 * a.removed.mean()) if len(a) else None,
            "human": r(100.0 * h.removed.mean()) if len(h) else None,
        },
        "logrank_p": lr_p,
        "cox_hr_ai": cox_main["hr"],
        "cox_ci": cox_main["ci"],
        "cox_p": cox_main["p"],
        "cox_sensitivity": cox_sens,
        "reworded_share_of_removed": reword_share,
        "km_survival": km,
        "who_removes": who_removes,
    }
    return res, K


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = {}

    print("[02] Loading processed datasets...", flush=True)
    CM = pd.read_parquet(PROC / "commits_ext.parquet")
    S = pd.read_parquet(PROC / "satd_ext.parquet")
    D = pd.read_parquet(PROC / "deleted_ext.parquet")
    O = pd.read_parquet(PROC / "pr_order_ext.parquet")
    U = pd.read_csv(PROC / "unseeded_sample.csv")
    P = pd.read_parquet(
        RAW / "pull_request.parquet",
        columns=["id", "agent", "state", "created_at", "closed_at", "merged_at", "repo_id"],
    )

    # Clean commit evaluation set E
    E = CM[CM.atype.isin(["ai", "human"]) & ~CM["merge"] & (CM.added > 0)].copy()
    out["n_dropped_bulk"] = int((E.added > MAX_ADDED).sum())
    E = E[E.added <= MAX_ADDED].copy()
    E["is_ai"] = (E.atype == "ai").astype(int)
    E["kloc"] = E.added / 1000.0
    E["log_added"] = np.log1p(E.added)
    E["log_files"] = np.log1p(E.files)
    E["log_comments"] = np.log1p(E.comments)
    E["log_idx"] = np.log1p(E.idx)
    E["n_lint_suppress"] = E["lint_suppress_lines"]

    for c in [
        "strict", "strict_all", "implicit", "paper", "paper_all",
        "explicit_or_implicit", "broad_deferral", "lint_suppress",
    ]:
        E["has_" + c] = (E["n_" + c] > 0).astype(int)

    top_lang = E.lang.value_counts()
    E["lang2"] = E.lang.where(E.lang.map(top_lang) >= 300, "Other")

    out["sample"] = {
        "commits": {k: int(v) for k, v in E.atype.value_counts().items()},
        "agents": {k: int(v) for k, v in E.agent.value_counts().items()},
        "repos": int(E.repo_id.nunique()),
        "repos_with_both": int((E.groupby("repo_id").is_ai.nunique() == 2).sum()),
        "prs": int(E.pr_id.nunique()),
        "kloc": {k: r(v) for k, v in E.groupby("atype").kloc.sum().items()},
        "comments": {k: int(v) for k, v in E.groupby("atype").comments.sum().items()},
        "satd_blocks_strict_new": {k: int(v) for k, v in E.groupby("atype").n_strict.sum().items()},
        "satd_blocks_implicit_new": {k: int(v) for k, v in E.groupby("atype").n_implicit.sum().items()},
        "satd_blocks_paper_new": {k: int(v) for k, v in E.groupby("atype").n_paper.sum().items()},
        "satd_blocks_broad_deferral_new": {k: int(v) for k, v in E.groupby("atype").n_broad_deferral.sum().items()},
        "lint_suppress_lines": {k: int(v) for k, v in E.groupby("atype").lint_suppress_lines.sum().items()},
        "pct_commits_with_test_files": {k: r(100.0 * v) for k, v in E.groupby("atype").has_test_files.mean().items()},
        "median_added": {k: r(v) for k, v in E.groupby("atype").added.median().items()},
    }

    # ---------------------------------------------------------------- M1 & M1c
    print("[02] Computing M1 & M1c...", flush=True)
    m1_outcomes = [
        "strict", "implicit", "paper", "explicit_or_implicit",
        "broad_deferral", "lint_suppress", "strict_all", "paper_all",
    ]
    out["M1_odds_ratio"], out["M1c_within_pr"] = m1_block(E, m1_outcomes)

    # ---------------------------------------------------------------- M2 Density
    print("[02] Computing M2 density (1,000 repo bootstrap)...", flush=True)
    m2_outcomes = ["strict", "implicit", "paper", "explicit_or_implicit", "broad_deferral", "lint_suppress"]
    out["M2_density"] = {
        k: {
            "per_kloc": boot_ratio(E, "n_" + k, "kloc"),
            "per_comment": boot_ratio(E, "n_" + k, "comments"),
        }
        for k in m2_outcomes
    }
    out["M2_comment_density_per_line"] = boot_ratio(E, "comments", "added")

    # ---------------------------------------------------------------- M3 Adjusted Logit (All Files)
    print("[02] Computing M3 adjusted logistic regressions...", flush=True)
    B = sm.families.Binomial()
    out["M3_logit"] = {}
    for k in m2_outcomes:
        y = "has_" + k
        models = {
            "crude": f"{y} ~ is_ai",
            "size": f"{y} ~ is_ai + log_added + log_files",
            "size_lang_pos": f"{y} ~ is_ai + log_added + log_files + C(lang2) + log_idx",
            "size_lang_pos_test": f"{y} ~ is_ai + log_added + log_files + C(lang2) + log_idx + has_test_files",
            "plus_comments": f"{y} ~ is_ai + log_added + log_files + C(lang2) + log_idx + has_test_files + log_comments",
        }
        out["M3_logit"][k] = {nm: term_or(clustered_glm(f, E, B), "is_ai") for nm, f in models.items()}

    # Other covariate terms for strict & implicit
    out["M3_other_terms"] = {}
    for k in ["strict", "implicit"]:
        fit = clustered_glm(f"has_{k} ~ is_ai + log_added + log_files + C(lang2) + log_idx + has_test_files", E, B)
        out["M3_other_terms"][k] = {
            nm: term_or(fit, nm) for nm in ["log_added", "log_files", "log_idx", "has_test_files"]
        }

    # Per-agent adjusted ORs (strict, implicit, broad_deferral, lint_suppress)
    G = E.copy()
    G["who"] = np.where(G.is_ai == 1, G.agent, "Human")
    G = G[G.who.map(G.who.value_counts()) >= 200].copy()

    out["M3_by_agent"] = {}
    for k in ["strict", "implicit", "explicit_or_implicit", "broad_deferral", "lint_suppress"]:
        fit = clustered_glm(
            f"has_{k} ~ C(who, Treatment('Human')) + log_added + log_files + C(lang2) + log_idx + has_test_files",
            G,
            B,
        )
        out["M3_by_agent"][k] = {
            nm.split("[T.")[1][:-1]: term_or(fit, nm)
            for nm in fit.params.index
            if nm.startswith("C(who")
        }

    out["raw_by_agent"] = {
        k: {
            "commits": int(len(g)),
            "pct_strict": r(100.0 * g.has_strict.mean()),
            "pct_implicit": r(100.0 * g.has_implicit.mean()),
            "pct_explicit_or_implicit": r(100.0 * g.has_explicit_or_implicit.mean()),
            "pct_broad_deferral": r(100.0 * g.has_broad_deferral.mean()),
            "pct_lint_suppress": r(100.0 * g.has_lint_suppress.mean()),
            "strict_per_kloc": r(g.n_strict.sum() / g.kloc.sum()),
            "implicit_per_kloc": r(g.n_implicit.sum() / g.kloc.sum()),
        }
        for k, g in G.groupby("who")
    }

    # Sensitivity checks (M3)
    big5 = E.repo_id.value_counts().index[:5]
    both_repo_ids = set(E[E.groupby("repo_id").is_ai.transform("nunique") == 2].repo_id)
    out["M3_sensitivity"] = {}
    for k in ["strict", "implicit"]:
        F_str = f"has_{k} ~ is_ai + log_added + log_files + C(lang2) + log_idx + has_test_files"
        out["M3_sensitivity"][k] = {
            "without_top5_repos": term_or(clustered_glm(F_str, E[~E.repo_id.isin(big5)], B), "is_ai"),
            "repos_with_both_only": term_or(clustered_glm(F_str, E[E.repo_id.isin(both_repo_ids)], B), "is_ai"),
            "followup_commits_only": term_or(clustered_glm(F_str, E[E.idx > 0], B), "is_ai"),
            "same_pr_population": term_or(
                clustered_glm(F_str, E[E.pr_agent.isin(["Copilot", "Devin", "Google_Jules"])], B), "is_ai"
            ),
        }

    # ---------------------------------------------------------------- CRITICAL: Production Source Files Only
    print("[02] Computing Production-Source-Files-Only sensitivity (file_is_test == False)...", flush=True)
    EP = E[(E.prod_added > 0) & (E.prod_added <= MAX_ADDED)].copy()
    EP["prod_kloc"] = EP.prod_added / 1000.0
    EP["prod_log_added"] = np.log1p(EP.prod_added)
    EP["prod_log_files"] = np.log1p(EP.n_prod_files)
    EP["prod_log_comments"] = np.log1p(EP.prod_comments)
    EP["prod_n_lint_suppress"] = EP["prod_lint_suppress_lines"]
    top_plang = EP.prod_lang.value_counts()
    EP["prod_lang2"] = EP.prod_lang.where(EP.prod_lang.map(top_plang) >= 300, "Other")

    prod_outcomes = ["strict", "implicit", "paper", "explicit_or_implicit", "broad_deferral", "lint_suppress"]
    for k in prod_outcomes:
        EP["prod_has_" + k] = (EP["prod_n_" + k] > 0).astype(int)

    prod_m1, prod_m1c = m1_block(EP, prod_outcomes, prefix="prod_has_")
    prod_m3 = {}
    for k in prod_outcomes:
        y = "prod_has_" + k
        prod_m3[k] = {
            "crude": term_or(clustered_glm(f"{y} ~ is_ai", EP, B), "is_ai"),
            "adjusted": term_or(
                clustered_glm(f"{y} ~ is_ai + prod_log_added + prod_log_files + C(prod_lang2) + log_idx", EP, B),
                "is_ai",
            ),
            "plus_comments": term_or(
                clustered_glm(
                    f"{y} ~ is_ai + prod_log_added + prod_log_files + C(prod_lang2) + log_idx + prod_log_comments",
                    EP,
                    B,
                ),
                "is_ai",
            ),
        }

    # Per-agent production-only adjusted ORs for strict & implicit
    GP = EP.copy()
    GP["who"] = np.where(GP.is_ai == 1, GP.agent, "Human")
    GP = GP[GP.who.map(GP.who.value_counts()) >= 200].copy()
    prod_by_agent = {}
    for k in ["strict", "implicit"]:
        fit = clustered_glm(
            f"prod_has_{k} ~ C(who, Treatment('Human')) + prod_log_added + prod_log_files + C(prod_lang2) + log_idx",
            GP,
            B,
        )
        prod_by_agent[k] = {
            nm.split("[T.")[1][:-1]: term_or(fit, nm)
            for nm in fit.params.index
            if nm.startswith("C(who")
        }

    # Share of SATD blocks located in production vs test files
    S_valid = S[S.sha.isin(E.sha) & ~S["moved"]].copy()
    S_valid["kind"] = np.where(S_valid.strict, "explicit", np.where(S_valid.implicit, "implicit", "paper_only"))
    satd_prod_share = {}
    for (at, kd), grp in S_valid.groupby(["atype", "kind"]):
        if kd in ("explicit", "implicit"):
            n_tot = len(grp)
            n_prod = int((~grp["file_is_test"]).sum())
            satd_prod_share[f"{at}_{kd}"] = {
                "total": int(n_tot),
                "prod_n": n_prod,
                "test_n": int(n_tot - n_prod),
                "prod_pct": r(100.0 * n_prod / n_tot) if n_tot else None,
            }

    out["production_files_only"] = {
        "commits": {k: int(v) for k, v in EP.atype.value_counts().items()},
        "repos": int(EP.repo_id.nunique()),
        "satd_block_prod_share": satd_prod_share,
        "M1_odds_ratio": prod_m1,
        "M1c_within_pr": prod_m1c,
        "M2_density_per_kloc": {k: boot_ratio(EP, "prod_n_" + k, "prod_kloc") for k in ["strict", "implicit", "broad_deferral", "lint_suppress"]},
        "M3_logit": prod_m3,
        "M3_by_agent": prod_by_agent,
    }

    # ---------------------------------------------------------------- Code-Diff Shortcut Co-occurrence
    print("[02] Computing Code-Diff Shortcut Co-occurrence...", flush=True)
    ctx_groups = {
        "ai_implicit": S_valid[(S_valid.atype == "ai") & (S_valid.kind == "implicit")],
        "ai_explicit": S_valid[(S_valid.atype == "ai") & (S_valid.kind == "explicit")],
        "human_explicit": S_valid[(S_valid.atype == "human") & (S_valid.kind == "explicit")],
        "human_implicit": S_valid[(S_valid.atype == "human") & (S_valid.kind == "implicit")],
        "unseeded_all": U,
        "unseeded_ai": U[U.author_type == "ai"],
        "unseeded_human": U[U.author_type == "human"],
    }

    def summarize_ctx(df_dict):
        summ = {}
        for nm, g in df_dict.items():
            n = len(g)
            any_s = int(g["ctx_any_shortcut"].astype(bool).sum())
            stub = int(g["ctx_stub_body"].astype(bool).sum())
            dummy = int(g["ctx_dummy_return"].astype(bool).sum())
            mock = int(g["ctx_mock_hardcode"].astype(bool).sum())
            lint = int(g["ctx_lint_suppress"].astype(bool).sum())
            summ[nm] = {
                "n": int(n),
                "ctx_any_shortcut_n": any_s,
                "ctx_any_shortcut_pct": r(100.0 * any_s / n) if n else None,
                "ctx_any_shortcut_ci": wilson_ci(any_s, n),
                "ctx_stub_body_pct": r(100.0 * stub / n) if n else None,
                "ctx_dummy_return_pct": r(100.0 * dummy / n) if n else None,
                "ctx_mock_hardcode_pct": r(100.0 * mock / n) if n else None,
                "ctx_lint_suppress_pct": r(100.0 * lint / n) if n else None,
            }
        pairs = [
            ("ai_implicit_vs_unseeded_ai", "ai_implicit", "unseeded_ai"),
            ("ai_implicit_vs_unseeded_all", "ai_implicit", "unseeded_all"),
            ("ai_explicit_vs_unseeded_ai", "ai_explicit", "unseeded_ai"),
            ("ai_explicit_vs_unseeded_all", "ai_explicit", "unseeded_all"),
            ("ai_implicit_vs_ai_explicit", "ai_implicit", "ai_explicit"),
            ("ai_implicit_vs_human_explicit", "ai_implicit", "human_explicit"),
            ("ai_implicit_vs_human_implicit", "ai_implicit", "human_implicit"),
            ("human_explicit_vs_unseeded_human", "human_explicit", "unseeded_human"),
            ("human_implicit_vs_unseeded_human", "human_implicit", "unseeded_human"),
        ]
        comps = {}
        for pname, k1, k2 in pairs:
            comps[pname] = compare_binary_groups(
                summ[k1]["ctx_any_shortcut_n"], summ[k1]["n"],
                summ[k2]["ctx_any_shortcut_n"], summ[k2]["n"],
            )
        return {"groups": summ, "comparisons": comps}

    ctx_groups_prod = {nm: g[~g["file_is_test"].astype(bool)] for nm, g in ctx_groups.items()}
    out["code_diff_shortcut_cooccurrence"] = {
        "all_files": summarize_ctx(ctx_groups),
        "production_files_only": summarize_ctx(ctx_groups_prod),
    }

    # ---------------------------------------------------------------- M4 In-PR Survival (Explicit & Implicit)
    print("[02] Computing M4 in-PR survival (explicit & implicit)...", flush=True)
    O_nm = O[~O["merge"]].sort_values(["pr_id", "idx"]).copy()
    O_nm["pos"] = O_nm.groupby("pr_id").cumcount()
    O_nm["last"] = O_nm.groupby("pr_id").pos.transform("max")
    valid_shas = set(E.sha)

    m4_exp, K_exp = run_m4_survival(S, O_nm, D, valid_shas, S["strict"])
    m4_imp, K_imp = run_m4_survival(S, O_nm, D, valid_shas, S["implicit"] & ~S["strict"])

    # Direct AI implicit vs AI explicit in-PR survival comparison
    Ka_exp = K_exp[K_exp.is_ai == 1].assign(is_implicit=0)
    Ka_imp = K_imp[K_imp.is_ai == 1].assign(is_implicit=1)
    Ka_both = pd.concat([Ka_exp, Ka_imp], ignore_index=True)
    lr_ai = logrank_test(Ka_imp["T"], Ka_exp["T"], Ka_imp.removed, Ka_exp.removed)
    cph_ai = CoxPHFitter().fit(
        Ka_both[["T", "removed", "is_implicit", "repo_id"]].astype({"T": float}),
        "T", "removed", cluster_col="repo_id",
    )
    z_ai = cph_ai.summary.loc["is_implicit"]
    cph_ai_adj = CoxPHFitter().fit(
        Ka_both[["T", "removed", "is_implicit", "log_pos", "repo_id"]].astype({"T": float}),
        "T", "removed", cluster_col="repo_id",
    )
    z_ai_adj = cph_ai_adj.summary.loc["is_implicit"]

    out["M4_repayment"] = {
        "explicit": m4_exp,
        "implicit": m4_imp,
        "ai_implicit_vs_ai_explicit": {
            "n_ai_explicit_followup": int(len(Ka_exp)),
            "n_ai_implicit_followup": int(len(Ka_imp)),
            "removed_pct_ai_explicit": r(100.0 * Ka_exp.removed.mean()),
            "removed_pct_ai_implicit": r(100.0 * Ka_imp.removed.mean()),
            "logrank_p": r(lr_ai.p_value),
            "cox_hr_implicit_vs_explicit": r(z_ai["exp(coef)"]),
            "cox_ci": r([z_ai["exp(coef) lower 95%"], z_ai["exp(coef) upper 95%"]]),
            "cox_p": r(z_ai["p"]),
            "cox_adj_pos_hr": r(z_ai_adj["exp(coef)"]),
            "cox_adj_pos_ci": r([z_ai_adj["exp(coef) lower 95%"], z_ai_adj["exp(coef) upper 95%"]]),
            "cox_adj_pos_p": r(z_ai_adj["p"]),
        },
    }

    # ---------------------------------------------------------------- M5 Repo-level Spearman
    print("[02] Computing M5 repo-level Spearman...", flush=True)
    R = E.groupby("repo_id").agg(
        n=("is_ai", "size"),
        ai=("is_ai", "mean"),
        strict=("n_strict", "sum"),
        implicit=("n_implicit", "sum"),
        broad=("n_broad_deferral", "sum"),
        lint=("n_lint_suppress", "sum"),
        kloc=("kloc", "sum"),
    )
    R = R[R.n >= 20]
    out["M5_repo_spearman"] = {"repos": int(len(R))}
    for k, c in [("strict", "strict"), ("implicit", "implicit"), ("broad_deferral", "broad"), ("lint_suppress", "lint")]:
        sp = stats.spearmanr(R.ai, R[c] / R.kloc)
        out["M5_repo_spearman"][k] = {"rho": r(sp[0]), "p": r(sp[1])}

    # ---------------------------------------------------------------- M6 PR Outcome (Explicit-only, Implicit-only, Both)
    print("[02] Computing M6 PR merge & time-to-merge outcomes...", flush=True)
    N = (
        CM[~CM["merge"]]
        .groupby("pr_id")
        .agg(
            satd=("n_strict", "sum"),
            imp=("n_implicit", "sum"),
            broad=("n_broad_deferral", "sum"),
            added=("added", "sum"),
            files=("files", "sum"),
            commits=("sha", "size"),
            repo_id=("repo_id", "first"),
        )
    )
    Q = P.drop(columns=["repo_id"]).merge(N, left_on="id", right_index=True, how="inner")
    Q = Q[Q.closed_at.notna() & (Q.added > 0) & (Q.added <= MAX_ADDED)].copy()
    Q["merged"] = Q.merged_at.notna().astype(int)
    Q["has_strict"] = (Q.satd > 0).astype(int)
    Q["has_implicit"] = (Q.imp > 0).astype(int)
    Q["la"] = np.log1p(Q.added)
    Q["lf"] = np.log1p(Q.files)
    Q["lc"] = np.log1p(Q.commits)
    Q["satd_cat"] = np.where(
        (Q.has_strict == 1) & (Q.has_implicit == 1),
        "both",
        np.where(Q.has_strict == 1, "explicit_only", np.where(Q.has_implicit == 1, "implicit_only", "none")),
    )
    Q["hours_close"] = (pd.to_datetime(Q.closed_at) - pd.to_datetime(Q.created_at)).dt.total_seconds() / 3600.0
    Q["hours_close"] = Q["hours_close"].clip(lower=0.0)
    Q["log_hours_close"] = np.log1p(Q["hours_close"])

    fit_add = clustered_glm("merged ~ has_strict + has_implicit + la + lf + lc + C(agent)", Q, B)
    fit_cat = clustered_glm("merged ~ C(satd_cat, Treatment('none')) + la + lf + lc + C(agent)", Q, B)
    fit_cat_vs_exp = clustered_glm("merged ~ C(satd_cat, Treatment('explicit_only')) + la + lf + lc + C(agent)", Q, B)

    # Time to merge among merged PRs
    QM = Q[Q.merged == 1].copy()
    QM["hours_merge"] = (pd.to_datetime(QM.merged_at) - pd.to_datetime(QM.created_at)).dt.total_seconds() / 3600.0
    QM["hours_merge"] = QM["hours_merge"].clip(lower=0.0)
    QM["log_hours_merge"] = np.log1p(QM["hours_merge"])
    fit_ttm = clustered_ols("log_hours_merge ~ C(satd_cat, Treatment('none')) + la + lf + lc + C(agent)", QM)
    fit_ttm_vs_exp = clustered_ols("log_hours_merge ~ C(satd_cat, Treatment('explicit_only')) + la + lf + lc + C(agent)", QM)

    cat_summary = {}
    none_hours = QM.loc[QM.satd_cat == "none", "hours_merge"]
    for cat in ["none", "explicit_only", "implicit_only", "both"]:
        sub = Q[Q.satd_cat == cat]
        sub_m = QM[QM.satd_cat == cat]
        entry = {
            "prs": int(len(sub)),
            "merged_n": int(sub.merged.sum()),
            "merged_pct": r(100.0 * sub.merged.mean()) if len(sub) else None,
            "merged_ci": wilson_ci(int(sub.merged.sum()), len(sub)),
            "median_hours_to_close": r(sub.hours_close.median()) if len(sub) else None,
            "median_hours_to_merge": r(sub_m.hours_merge.median()) if len(sub_m) else None,
            "iqr_hours_to_merge": r([sub_m.hours_merge.quantile(0.25), sub_m.hours_merge.quantile(0.75)]) if len(sub_m) else [None, None],
        }
        if cat != "none" and len(sub_m) and len(none_hours):
            u = stats.mannwhitneyu(sub_m.hours_merge, none_hours)
            entry["cliffs_delta_ttm_vs_none"] = r(2.0 * u.statistic / (len(sub_m) * len(none_hours)) - 1.0)
            entry["mwu_ttm_p_vs_none"] = r(u.pvalue)
        cat_summary[cat] = entry

    out["M6_pr_outcome"] = {
        "prs_total": int(len(Q)),
        "merged_prs_total": int(len(QM)),
        "by_category": cat_summary,
        "merge_logit_additive": {
            "has_strict": term_or(fit_add, "has_strict"),
            "has_implicit": term_or(fit_add, "has_implicit"),
        },
        "merge_logit_by_category_vs_none": {
            cat: term_or(fit_cat, f"C(satd_cat, Treatment('none'))[T.{cat}]")
            for cat in ["explicit_only", "implicit_only", "both"]
        },
        "merge_logit_implicit_only_vs_explicit_only": term_or(
            fit_cat_vs_exp, "C(satd_cat, Treatment('explicit_only'))[T.implicit_only]"
        ),
        "ttm_ols_log_hours_vs_none": {
            cat: term_coef(fit_ttm, f"C(satd_cat, Treatment('none'))[T.{cat}]")
            for cat in ["explicit_only", "implicit_only", "both"]
        },
        "ttm_ols_implicit_only_vs_explicit_only": term_coef(
            fit_ttm_vs_exp, "C(satd_cat, Treatment('explicit_only'))[T.implicit_only]"
        ),
    }

    # ---------------------------------------------------------------- Data quality & BH FDR
    W = S[S.sha.isin(E.sha) & S.strict]
    W_imp = S[S.sha.isin(E.sha) & S.implicit & ~S.strict]
    out["moved_pct"] = {
        "strict": {k: r(100.0 * v) for k, v in W.groupby("atype").moved.mean().items()},
        "implicit": {k: r(100.0 * v) for k, v in W_imp.groupby("atype").moved.mean().items()},
    }

    heads = {
        "M1b strict within-repo": out["M1_odds_ratio"]["strict"]["mh_p"],
        "M1b implicit within-repo": out["M1_odds_ratio"]["implicit"]["mh_p"],
        "M1b broad_deferral within-repo": out["M1_odds_ratio"]["broad_deferral"]["mh_p"],
        "M1b lint_suppress within-repo": out["M1_odds_ratio"]["lint_suppress"]["mh_p"],
        "M3 strict adjusted (all)": out["M3_logit"]["strict"]["size_lang_pos_test"]["p"],
        "M3 implicit adjusted (all)": out["M3_logit"]["implicit"]["size_lang_pos_test"]["p"],
        "M3 broad_deferral adjusted (all)": out["M3_logit"]["broad_deferral"]["size_lang_pos_test"]["p"],
        "M3 lint_suppress adjusted (all)": out["M3_logit"]["lint_suppress"]["size_lang_pos_test"]["p"],
        "M3 strict adjusted (prod only)": out["production_files_only"]["M3_logit"]["strict"]["adjusted"]["p"],
        "M3 implicit adjusted (prod only)": out["production_files_only"]["M3_logit"]["implicit"]["adjusted"]["p"],
        "Shortcut co-occurrence (AI imp vs unseeded AI)": out["code_diff_shortcut_cooccurrence"]["all_files"]["comparisons"]["ai_implicit_vs_unseeded_ai"]["fisher_p"],
        "M4 Cox explicit (AI vs human)": out["M4_repayment"]["explicit"]["cox_p"],
        "M4 Cox implicit (AI vs human)": out["M4_repayment"]["implicit"]["cox_p"],
        "M4 Cox AI implicit vs AI explicit": out["M4_repayment"]["ai_implicit_vs_ai_explicit"]["cox_p"],
        "M5 Spearman strict": out["M5_repo_spearman"]["strict"]["p"],
        "M5 Spearman implicit": out["M5_repo_spearman"]["implicit"]["p"],
        "M6 merge explicit_only vs none": out["M6_pr_outcome"]["merge_logit_by_category_vs_none"]["explicit_only"]["p"],
        "M6 merge implicit_only vs none": out["M6_pr_outcome"]["merge_logit_by_category_vs_none"]["implicit_only"]["p"],
    }
    valid_heads = {k: v for k, v in heads.items() if v is not None}
    adj = multipletests(list(valid_heads.values()), method="fdr_bh")[1]
    out["BH_adjusted_p"] = dict(zip(valid_heads.keys(), r(adj)))

    out_path = RESULTS / "empirical_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[02] Wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
