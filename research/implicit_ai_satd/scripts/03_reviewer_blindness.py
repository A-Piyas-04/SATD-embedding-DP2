#!/usr/bin/env python3
"""
03_reviewer_blindness.py
========================
Human code-reviewer blindness analysis for implicit vs explicit AI SATD:
  (a) PR-level human review, inline comment, CHANGES_REQUESTED, and debt-mention rates
      across AI PRs (none / explicit_only / implicit_only / both), crude + repo-clustered
      adjusted logistic regressions controlling for log_added, log_files, log_commits, agent.
  (b) File-level reviewer blindness among AI PRs with >=1 human review comment:
      comparing explicit AI SATD files vs implicit AI SATD files on:
        - exact file path commented by a human reviewer
        - human review comment on that file mentions debt/deferral/fix keywords
        - human review/PR comment on that file or PR mentions debt/deferral/fix keywords
      with crude ORs, 95% CIs, Fisher/chi2 p-values, and repo-clustered logistic models
      adjusted for file churn (additions+deletions), agent, file_is_test, and PR size.
  (c) Does human review trigger pre-merge removal?
      Comparing in-PR SATD removal rate when a human commented on the SATD file vs not,
      separately for explicit AI SATD vs implicit AI SATD (plus interaction test).

Outputs:
  - results/reviewer_blindness.json
"""
from __future__ import annotations

import json
import math
import os
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.contingency_tables import Table2x2
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")

RESEARCH_ROOT = Path("/home/antigravity/A-Piyas-04/SATD-embedding-DP2/research/implicit_ai_satd")
PROC = Path(os.environ.get("PROC", str(RESEARCH_ROOT / "data" / "processed")))
RAW = Path(os.environ.get("RAW", str(RESEARCH_ROOT / "data" / "raw" / "aidev_v4")))
RESULTS = Path(os.environ.get("RESULTS", str(RESEARCH_ROOT / "results")))
MAX_ADDED = 10_000

# Strict human reviewer filter (excludes GitHub bots, AI review bots, and User-typed service bots)
KNOWN_BOT_LOGINS = {
    "copilot", "copilot-swe-agent", "copilot-swe-agent[bot]",
    "copilot-pull-request-reviewer[bot]", "devin-ai-integration[bot]",
    "cursoragent", "cursor[bot]", "google-labs-jules[bot]",
    "claude", "claude[bot]", "coderabbitai[bot]", "gemini-code-assist[bot]",
    "chatgpt-codex-connector[bot]", "github-advanced-security[bot]",
    "github-actions", "github-actions[bot]", "web-flow", "ghost",
    "claassistant", "coveralls", "codecov-commenter", "autogpt-agent",
    "robobun", "vs-mobiletools-engineering-service2", "vdaas-ci",
    "k8s-ci-robot", "openshift-ci-robot", "pytorchmergebot",
    "metamaskbot", "owidbot", "chrisrackauckas-claude",
    "dependabot", "renovate", "mergify", "bors", "vercel", "netlify",
}
RX_BOT_USER = re.compile(
    r"\[bot\]$|[-_]bot$|[-_]robot$|^bot[-_]|copilot|coderabbit|devin-ai|jules\[bot\]",
    re.I,
)

# Debt/deferral/fix keyword mentions in human review comments
RX_DEBT_MENTION = re.compile(
    r"\b(?:todo|fixme|hack|workaround|placeholder|temporary|for now|stub|mock|"
    r"hardcod\w*|implement\w*|refactor\w*|incomplete|clean ?up|technical debt|tech debt|simplified)\b",
    re.I,
)
# Stricter precision sensitivity regex (excluding generic "implement" which can refer to feature requests)
RX_DEBT_MENTION_STRICT = re.compile(
    r"\b(?:todo|fixme|hack|workaround|placeholder|temporary|for now|stub|mock|"
    r"hardcod\w*|refactor\w*|incomplete|clean ?up|technical debt|tech debt|simplified)\b",
    re.I,
)


def is_human_mask(df: pd.DataFrame) -> pd.Series:
    u = df["user"].fillna("").str.strip().str.lower()
    ut = df["user_type"].fillna("")
    return (
        (ut == "User")
        & (u != "")
        & (~u.isin(KNOWN_BOT_LOGINS))
        & (~u.str.contains(RX_BOT_USER, na=False))
    )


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
    if fit is None or name not in fit.params.index:
        return None
    lo, hi = fit.conf_int().loc[name]
    return {
        "ratio": r(np.exp(fit.params[name])),
        "ci": r([np.exp(lo), np.exp(hi)]),
        "p": r(fit.pvalues[name]),
        "n": int(fit.nobs),
    }


def clustered_logit(formula: str, d: pd.DataFrame):
    try:
        return smf.glm(formula, d, family=sm.families.Binomial()).fit(
            cov_type="cluster", cov_kwds={"groups": d["repo_id"].values}
        )
    except Exception:
        return None


def two_by_two(a_pos: int, a_tot: int, b_pos: int, b_tot: int):
    t = np.array([[a_pos, a_tot - a_pos], [b_pos, b_tot - b_pos]], dtype=float)
    T = Table2x2(t)
    chi = stats.chi2_contingency(t)
    fish_or, fish_p = stats.fisher_exact(t.astype(int))
    return {
        "g1_pos": int(a_pos),
        "g1_tot": int(a_tot),
        "g1_pct": r(100.0 * a_pos / a_tot) if a_tot else None,
        "g1_ci": wilson_ci(a_pos, a_tot),
        "g2_pos": int(b_pos),
        "g2_tot": int(b_tot),
        "g2_pct": r(100.0 * b_pos / b_tot) if b_tot else None,
        "g2_ci": wilson_ci(b_pos, b_tot),
        "or": r(T.oddsratio),
        "ci": r(T.oddsratio_confint()),
        "fisher_or": r(fish_or),
        "fisher_p": r(fish_p),
        "chi2": r(chi[0]),
        "chi2_p": r(chi[1]),
    }


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = {}

    print("[03] Loading commit, SATD, PR, and review tables...", flush=True)
    CM = pd.read_parquet(PROC / "commits_ext.parquet")
    S = pd.read_parquet(PROC / "satd_ext.parquet")
    D = pd.read_parquet(PROC / "deleted_ext.parquet")
    O = pd.read_parquet(PROC / "pr_order_ext.parquet")
    P = pd.read_parquet(
        RAW / "pull_request.parquet",
        columns=["id", "agent", "user", "state", "created_at", "closed_at", "merged_at", "repo_id"],
    )
    REV = pd.read_parquet(RAW / "pr_reviews.parquet")
    RC = pd.read_parquet(RAW / "pr_review_comments.parquet")
    PC = pd.read_parquet(RAW / "pr_comments.parquet")

    # Join pr_id onto pr_review_comments via pull_request_review_id
    RC = RC.merge(
        REV[["id", "pr_id"]].rename(columns={"id": "pull_request_review_id"}),
        on="pull_request_review_id",
        how="left",
    )

    # Filter human vs bot reviewers
    REV["is_human"] = is_human_mask(REV)
    RC["is_human"] = is_human_mask(RC)
    PC["is_human"] = is_human_mask(PC)

    rev_h = REV[REV["is_human"]].copy()
    rc_h = RC[RC["is_human"]].copy()
    pc_h = PC[PC["is_human"]].copy()
    rc_bot = RC[~RC["is_human"]].copy()

    # Also track PR author so we can verify independent human reviewer sensitivity
    pr_author_map = P.set_index("id")["user"].fillna("").str.lower().to_dict()
    rev_h["is_independent_human"] = rev_h.apply(
        lambda x: str(x["user"]).strip().lower() != pr_author_map.get(x["pr_id"], ""), axis=1
    )
    rc_h["is_independent_human"] = rc_h.apply(
        lambda x: str(x["user"]).strip().lower() != pr_author_map.get(x["pr_id"], ""), axis=1
    )

    out["filtering_summary"] = {
        "pr_reviews_total": int(len(REV)),
        "pr_reviews_human": int(len(rev_h)),
        "pr_reviews_bot_excluded": int(len(REV) - len(rev_h)),
        "pr_reviews_independent_human": int(rev_h["is_independent_human"].sum()),
        "pr_review_comments_total": int(len(RC)),
        "pr_review_comments_human": int(len(rc_h)),
        "pr_review_comments_bot_excluded": int(len(RC) - len(rc_h)),
        "pr_comments_total": int(len(PC)),
        "pr_comments_human": int(len(pc_h)),
        "pr_comments_bot_excluded": int(len(PC) - len(pc_h)),
    }

    # =========================================================================
    # (a) PR-LEVEL HUMAN REVIEW & CHANGES_REQUESTED RATES
    # =========================================================================
    print("[03] Part (a): PR-level human review & CHANGES_REQUESTED analysis...", flush=True)
    CM_nm = CM[~CM["merge"]].copy()
    pr_agg = (
        CM_nm.groupby("pr_id")
        .agg(
            n_strict=("n_strict", "sum"),
            n_implicit=("n_implicit", "sum"),
            added=("added", "sum"),
            files=("files", "sum"),
            commits=("sha", "size"),
            has_ai_commit=("atype", lambda s: int((s == "ai").any())),
            repo_id=("repo_id", "first"),
        )
        .reset_index()
    )
    PR = P.drop(columns=["repo_id"]).merge(pr_agg, left_on="id", right_on="pr_id", how="inner")
    PR = PR[(PR.added > 0) & (PR.added <= MAX_ADDED)].copy()
    PR["has_strict"] = (PR.n_strict > 0).astype(int)
    PR["has_implicit"] = (PR.n_implicit > 0).astype(int)
    PR["satd_cat"] = np.where(
        (PR.has_strict == 1) & (PR.has_implicit == 1),
        "both",
        np.where(PR.has_strict == 1, "explicit_only", np.where(PR.has_implicit == 1, "implicit_only", "none")),
    )
    PR["log_added"] = np.log1p(PR.added)
    PR["log_files"] = np.log1p(PR.files)
    PR["log_commits"] = np.log1p(PR.commits)

    # Human review signals per PR
    rev_h_grp = rev_h.groupby("pr_id").agg(
        n_human_reviews=("id", "size"),
        has_changes_requested=("state", lambda s: int((s == "CHANGES_REQUESTED").any())),
        has_indep_review=("is_independent_human", "any"),
        has_indep_cr=("state", lambda s: 0),  # filled cleanly below
    )
    indep_cr_prs = set(rev_h.loc[rev_h["is_independent_human"] & (rev_h["state"] == "CHANGES_REQUESTED"), "pr_id"])
    rc_h_counts = rc_h.groupby("pr_id").size()

    # Debt mention across human review bodies, review comments, and PR comments
    rev_h["debt_mention"] = rev_h["body"].fillna("").str.contains(RX_DEBT_MENTION)
    rc_h["debt_mention"] = rc_h["body"].fillna("").str.contains(RX_DEBT_MENTION)
    pc_h["debt_mention"] = pc_h["body"].fillna("").str.contains(RX_DEBT_MENTION)
    rev_h["debt_mention_strict"] = rev_h["body"].fillna("").str.contains(RX_DEBT_MENTION_STRICT)
    rc_h["debt_mention_strict"] = rc_h["body"].fillna("").str.contains(RX_DEBT_MENTION_STRICT)
    pc_h["debt_mention_strict"] = pc_h["body"].fillna("").str.contains(RX_DEBT_MENTION_STRICT)

    debt_mention_prs = (
        set(rev_h.loc[rev_h["debt_mention"], "pr_id"])
        | set(rc_h.loc[rc_h["debt_mention"], "pr_id"])
        | set(pc_h.loc[pc_h["debt_mention"], "pr_id"])
    )
    debt_mention_strict_prs = (
        set(rev_h.loc[rev_h["debt_mention_strict"], "pr_id"])
        | set(rc_h.loc[rc_h["debt_mention_strict"], "pr_id"])
        | set(pc_h.loc[pc_h["debt_mention_strict"], "pr_id"])
    )

    PR["n_human_reviews"] = PR["pr_id"].map(rev_h_grp["n_human_reviews"]).fillna(0).astype(int)
    PR["has_human_review"] = (PR["n_human_reviews"] > 0).astype(int)
    PR["has_human_changes_requested"] = PR["pr_id"].map(rev_h_grp["has_changes_requested"]).fillna(0).astype(int)
    PR["has_indep_human_cr"] = PR["pr_id"].isin(indep_cr_prs).astype(int)
    PR["n_human_rc"] = PR["pr_id"].map(rc_h_counts).fillna(0).astype(int)
    PR["has_human_rc"] = (PR["n_human_rc"] > 0).astype(int)
    PR["has_human_debt_mention"] = PR["pr_id"].isin(debt_mention_prs).astype(int)
    PR["has_human_debt_mention_strict"] = PR["pr_id"].isin(debt_mention_strict_prs).astype(int)

    def summarize_pr_level(df_pr: pd.DataFrame):
        cats = {}
        for cat in ["none", "explicit_only", "implicit_only", "both"]:
            g = df_pr[df_pr.satd_cat == cat]
            g_rev = g[g.has_human_review == 1]
            n = len(g)
            nr = len(g_rev)
            cats[cat] = {
                "prs": int(n),
                "human_review_n": int(g.has_human_review.sum()),
                "human_review_pct": r(100.0 * g.has_human_review.mean()) if n else None,
                "human_review_ci": wilson_ci(int(g.has_human_review.sum()), n),
                "human_rc_n": int(g.has_human_rc.sum()),
                "human_rc_pct": r(100.0 * g.has_human_rc.mean()) if n else None,
                "human_rc_ci": wilson_ci(int(g.has_human_rc.sum()), n),
                "changes_requested_n": int(g.has_human_changes_requested.sum()),
                "changes_requested_pct": r(100.0 * g.has_human_changes_requested.mean()) if n else None,
                "changes_requested_ci": wilson_ci(int(g.has_human_changes_requested.sum()), n),
                "changes_requested_given_reviewed_n": int(g_rev.has_human_changes_requested.sum()),
                "changes_requested_given_reviewed_pct": r(100.0 * g_rev.has_human_changes_requested.mean()) if nr else None,
                "changes_requested_given_reviewed_ci": wilson_ci(int(g_rev.has_human_changes_requested.sum()), nr),
                "indep_changes_requested_pct": r(100.0 * g.has_indep_human_cr.mean()) if n else None,
                "debt_mention_pct": r(100.0 * g.has_human_debt_mention.mean()) if n else None,
                "debt_mention_strict_pct": r(100.0 * g.has_human_debt_mention_strict.mean()) if n else None,
            }

        models = {}
        df_rev = df_pr[df_pr.has_human_review == 1].copy()
        for label, outcome, sub_df in [
            ("has_human_review", "has_human_review", df_pr),
            ("has_human_rc", "has_human_rc", df_pr),
            ("has_human_changes_requested", "has_human_changes_requested", df_pr),
            ("has_human_changes_requested_given_reviewed", "has_human_changes_requested", df_rev),
            ("has_indep_human_cr", "has_indep_human_cr", df_pr),
            ("has_human_debt_mention", "has_human_debt_mention", df_pr),
            ("has_human_debt_mention_strict", "has_human_debt_mention_strict", df_pr),
        ]:
            f_none = clustered_logit(
                f"{outcome} ~ C(satd_cat, Treatment('none')) + log_added + log_files + log_commits + C(agent)",
                sub_df,
            )
            f_exp = clustered_logit(
                f"{outcome} ~ C(satd_cat, Treatment('explicit_only')) + log_added + log_files + log_commits + C(agent)",
                sub_df,
            )
            models[label] = {
                "vs_none": {
                    cat: term_or(f_none, f"C(satd_cat, Treatment('none'))[T.{cat}]")
                    for cat in ["explicit_only", "implicit_only", "both"]
                },
                "implicit_only_vs_explicit_only": term_or(
                    f_exp, "C(satd_cat, Treatment('explicit_only'))[T.implicit_only]"
                ),
            }
        return {"prs_total": int(len(df_pr)), "by_category": cats, "adjusted_logit": models}

    out["part_a_pr_level"] = {
        "all_ai_agent_prs": summarize_pr_level(PR),
        "verified_ai_commit_prs_only": summarize_pr_level(PR[PR.has_ai_commit == 1].copy()),
    }

    # =========================================================================
    # (b) FILE-LEVEL REVIEWER BLINDNESS
    # =========================================================================
    print("[03] Part (b): File-level reviewer blindness analysis...", flush=True)
    # Read per-file churn from pr_commit_details (columnar read skips 1.3GB patch column!)
    valid_ai_shas = set(CM[(CM.atype == "ai") & ~CM["merge"] & (CM.added > 0) & (CM.added <= MAX_ADDED)].sha)
    S_ai = S[S.sha.isin(valid_ai_shas) & ~S["moved"] & (S.strict | S.implicit)].copy()
    S_ai["is_explicit"] = S_ai["strict"].astype(bool)
    S_ai["is_implicit_only"] = (S_ai["implicit"] & ~S_ai["strict"]).astype(bool)

    print("[03] Reading per-file additions/deletions from pr_commit_details.parquet...", flush=True)
    pcd = pd.read_parquet(
        RAW / "pr_commit_details.parquet",
        columns=["sha", "pr_id", "filename", "additions", "deletions", "changes"],
    )
    pcd_sub = pcd[pcd["sha"].isin(valid_ai_shas)].copy()
    file_churn = (
        pcd_sub.groupby(["pr_id", "filename"], as_index=False)
        .agg(
            file_additions=("additions", "sum"),
            file_deletions=("deletions", "sum"),
            file_changes=("changes", "sum"),
        )
        .rename(columns={"filename": "file"})
    )

    # Aggregate AI SATD to (pr_id, file) level
    file_satd = (
        S_ai.groupby(["pr_id", "file"], as_index=False)
        .agg(
            n_explicit=("is_explicit", "sum"),
            n_implicit=("is_implicit_only", "sum"),
            file_is_test=("file_is_test", "max"),
            lang=("lang", "first"),
            repo_id=("repo_id", "first"),
            agent=("agent", "first"),
            pr_agent=("pr_agent", "first"),
            ctx_any_shortcut=("ctx_any_shortcut", "max"),
        )
    )
    file_satd["file_kind"] = np.where(
        (file_satd.n_explicit > 0) & (file_satd.n_implicit > 0),
        "both",
        np.where(file_satd.n_explicit > 0, "explicit_only", "implicit_only"),
    )
    file_satd = file_satd.merge(file_churn, on=["pr_id", "file"], how="left")
    file_satd["file_changes"] = file_satd["file_changes"].fillna(1.0).clip(lower=1.0)
    file_satd["log_file_churn"] = np.log1p(file_satd["file_changes"])
    file_satd = file_satd.merge(
        PR[["pr_id", "files", "added", "n_human_rc"]].rename(columns={"files": "pr_files", "added": "pr_added"}),
        on="pr_id",
        how="left",
    )
    file_satd["log_pr_files"] = np.log1p(file_satd["pr_files"].fillna(1.0))
    file_satd["log_pr_human_rc"] = np.log1p(file_satd["n_human_rc"].fillna(0.0))
    file_satd["file_is_test_int"] = file_satd["file_is_test"].astype(int)

    # Human review comments aggregated by (pr_id, path)
    rc_h_file = (
        rc_h.dropna(subset=["pr_id", "path"])
        .groupby(["pr_id", "path"], as_index=False)
        .agg(
            n_rc_on_file=("id", "size"),
            debt_mention_on_file=("debt_mention", "any"),
            debt_mention_strict_on_file=("debt_mention_strict", "any"),
            indep_rc_on_file=("is_independent_human", "any"),
        )
        .rename(columns={"path": "file"})
    )
    # Bot review comments on file (bonus comparison)
    rc_bot["debt_mention"] = rc_bot["body"].fillna("").str.contains(RX_DEBT_MENTION)
    rc_bot_file = (
        rc_bot.dropna(subset=["pr_id", "path"])
        .groupby(["pr_id", "path"], as_index=False)
        .agg(n_bot_rc_on_file=("id", "size"), bot_debt_mention_on_file=("debt_mention", "any"))
        .rename(columns={"path": "file"})
    )

    file_satd = file_satd.merge(rc_h_file, on=["pr_id", "file"], how="left")
    file_satd = file_satd.merge(rc_bot_file, on=["pr_id", "file"], how="left")
    file_satd["human_commented_file"] = (file_satd["n_rc_on_file"].fillna(0) > 0).astype(int)
    file_satd["human_debt_on_file"] = file_satd["debt_mention_on_file"].fillna(False).astype(int)
    file_satd["human_debt_strict_on_file"] = file_satd["debt_mention_strict_on_file"].fillna(False).astype(int)
    file_satd["human_debt_on_file_or_pr"] = (
        (file_satd["human_debt_on_file"] == 1) | file_satd["pr_id"].isin(debt_mention_prs)
    ).astype(int)
    file_satd["human_debt_strict_on_file_or_pr"] = (
        (file_satd["human_debt_strict_on_file"] == 1) | file_satd["pr_id"].isin(debt_mention_strict_prs)
    ).astype(int)
    file_satd["indep_human_commented_file"] = file_satd["indep_rc_on_file"].fillna(False).astype(int)
    file_satd["bot_commented_file"] = (file_satd["n_bot_rc_on_file"].fillna(0) > 0).astype(int)
    file_satd["bot_debt_on_file"] = file_satd["bot_debt_mention_on_file"].fillna(False).astype(int)

    # Restrict to AI PRs that received >= 1 human review comment
    prs_with_human_rc = set(rc_h["pr_id"].dropna().astype(int))
    FS = file_satd[file_satd["pr_id"].isin(prs_with_human_rc)].copy()

    def analyze_file_blindness(df_fs: pd.DataFrame):
        # Primary clean comparison: implicit_only vs explicit_only (mutually exclusive files)
        ex = df_fs[df_fs.file_kind == "explicit_only"]
        im = df_fs[df_fs.file_kind == "implicit_only"]
        bo = df_fs[df_fs.file_kind == "both"]

        pair_df = df_fs[df_fs.file_kind.isin(["explicit_only", "implicit_only"])].copy()
        pair_df["is_implicit"] = (pair_df.file_kind == "implicit_only").astype(int)

        metrics = [
            "human_commented_file",
            "human_debt_on_file",
            "human_debt_strict_on_file",
            "human_debt_on_file_or_pr",
            "human_debt_strict_on_file_or_pr",
            "indep_human_commented_file",
        ]
        res = {
            "counts": {
                "total_satd_files_in_reviewed_prs": int(len(df_fs)),
                "unique_prs": int(df_fs["pr_id"].nunique()),
                "explicit_only_files": int(len(ex)),
                "implicit_only_files": int(len(im)),
                "both_files": int(len(bo)),
            },
            "crude_implicit_vs_explicit": {},
            "adjusted_logit_implicit_vs_explicit": {},
            "both_files_rates": {
                m: r(100.0 * bo[m].mean()) if len(bo) else None for m in metrics
            },
        }
        test_term = " + file_is_test_int" if pair_df["file_is_test_int"].nunique() > 1 else ""
        for m in metrics:
            res["crude_implicit_vs_explicit"][m] = two_by_two(
                int(im[m].sum()), len(im), int(ex[m].sum()), len(ex)
            )
            # Adjusted for file churn, agent, (and test file when applicable)
            f1 = clustered_logit(
                f"{m} ~ is_implicit + log_file_churn{test_term} + C(agent)",
                pair_df,
            )
            # Plus PR file count & review comment volume
            f2 = clustered_logit(
                f"{m} ~ is_implicit + log_file_churn{test_term} + log_pr_files + log_pr_human_rc + C(agent)",
                pair_df,
            )
            res["adjusted_logit_implicit_vs_explicit"][m] = {
                "adj_churn_test_agent": term_or(f1, "is_implicit"),
                "adj_full_with_pr_controls": term_or(f2, "is_implicit"),
            }
        return res

    # Also check bot reviewers among PRs with >= 1 bot review comment
    prs_with_bot_rc = set(rc_bot["pr_id"].dropna().astype(int))
    FS_bot = file_satd[file_satd["pr_id"].isin(prs_with_bot_rc)].copy()
    ex_b = FS_bot[FS_bot.file_kind == "explicit_only"]
    im_b = FS_bot[FS_bot.file_kind == "implicit_only"]
    bot_comp = {
        "explicit_only_files": int(len(ex_b)),
        "implicit_only_files": int(len(im_b)),
        "bot_commented_file": two_by_two(
            int(im_b.bot_commented_file.sum()), len(im_b),
            int(ex_b.bot_commented_file.sum()), len(ex_b),
        ) if (len(im_b) and len(ex_b)) else None,
        "bot_debt_on_file": two_by_two(
            int(im_b.bot_debt_on_file.sum()), len(im_b),
            int(ex_b.bot_debt_on_file.sum()), len(ex_b),
        ) if (len(im_b) and len(ex_b)) else None,
    }

    out["part_b_file_level"] = {
        "all_files": analyze_file_blindness(FS),
        "production_files_only": analyze_file_blindness(FS[~FS["file_is_test"]].copy()),
        "bot_reviewers_bonus": bot_comp,
    }

    # =========================================================================
    # (c) DOES HUMAN REVIEW TRIGGER PRE-MERGE REMOVAL?
    # =========================================================================
    print("[03] Part (c): Human review vs pre-merge in-PR SATD removal...", flush=True)
    O_nm = O[~O["merge"]].sort_values(["pr_id", "idx"]).copy()
    O_nm["pos"] = O_nm.groupby("pr_id").cumcount()
    O_nm["last"] = O_nm.groupby("pr_id").pos.transform("max")

    D_ord = D.merge(O_nm[["sha", "pr_id", "pos", "atype"]], on="sha", how="inner")
    dels: dict[tuple[int, str], list[tuple[int, str]]] = {}
    for k, pid, pos, a in zip(D_ord.key, D_ord.pr_id, D_ord.pos, D_ord.atype):
        dels.setdefault((pid, k), []).append((pos, a))

    def track_ai_removal(mask_col: str):
        sub_S = S_ai[S_ai[mask_col]].copy()
        adds = sub_S.drop(columns=["pr_id"]).merge(O_nm[["sha", "pr_id", "pos"]], on="sha", how="inner")
        readd: dict[tuple[int, str], set[int]] = {}
        for key, pid, pos in zip(adds.key, adds.pr_id, adds.pos):
            for k in key.split("|"):
                readd.setdefault((pid, k), set()).add(pos)

        I = sub_S.drop(columns=["pr_id", "atype", "agent", "repo_id", "pr_agent"]).merge(
            O_nm[["sha", "pr_id", "pos", "last", "atype", "agent", "repo_id", "pr_agent"]],
            on="sha",
            how="inner",
        )
        I = I[I.atype == "ai"].drop_duplicates(["pr_id", "key"]).copy()
        rows = []
        for key, pid, pos, last in zip(I.key, I.pr_id, I.pos, I["last"]):
            best = None
            for k in key.split("|"):
                for p2, a2 in dels.get((pid, k), ()):
                    if p2 > pos and p2 not in readd.get((pid, k), ()) and (best is None or p2 < best[0]):
                        best = (p2, a2)
            rows.append((best[0] - pos, 1, best[1]) if best else (last - pos, 0, None))
        I["T"] = [float(x[0]) for x in rows]
        I["removed"] = [int(x[1]) for x in rows]
        I["remover"] = [x[2] for x in rows]
        I["log_pos"] = np.log1p(I.pos.astype(float))
        I["has_followup"] = (I["T"] > 0).astype(int)
        I = I.merge(
            rc_h_file[["pr_id", "file", "n_rc_on_file", "debt_mention_on_file"]],
            on=["pr_id", "file"],
            how="left",
        )
        I["human_commented_file"] = (I["n_rc_on_file"].fillna(0) > 0).astype(int)
        I["human_debt_on_file"] = I["debt_mention_on_file"].fillna(False).astype(int)
        I["pr_had_human_review"] = I["pr_id"].isin(set(rev_h["pr_id"])).astype(int)
        I["file_is_test_int"] = I["file_is_test"].astype(int)
        return I

    I_exp = track_ai_removal("is_explicit")
    I_imp = track_ai_removal("is_implicit_only")

    def summarize_trigger(df_all: pd.DataFrame, label: str):
        df_fu = df_all[df_all.has_followup == 1].copy()
        out_t = {}
        for scope_name, d in [("with_followup_commits", df_fu), ("all_introduced_items", df_all)]:
            rev_yes = d[d.human_commented_file == 1]
            rev_no = d[d.human_commented_file == 0]
            dm_yes = d[d.human_debt_on_file == 1]
            dm_no = d[d.human_debt_on_file == 0]
            fit_adj = clustered_logit(
                "removed ~ human_commented_file + log_pos + file_is_test_int + C(agent)",
                d,
            )
            out_t[scope_name] = {
                "n_total": int(len(d)),
                "commented_on_file_vs_not": two_by_two(
                    int(rev_yes.removed.sum()), len(rev_yes),
                    int(rev_no.removed.sum()), len(rev_no),
                ),
                "debt_mention_on_file_vs_not": two_by_two(
                    int(dm_yes.removed.sum()), len(dm_yes),
                    int(dm_no.removed.sum()), len(dm_no),
                ) if len(dm_yes) > 0 else None,
                "adjusted_logit_commented_on_file": term_or(fit_adj, "human_commented_file"),
                "who_removes_when_commented": {
                    str(k): int(v) for k, v in rev_yes[rev_yes.removed == 1].remover.value_counts(dropna=False).items()
                },
            }
        return out_t

    # Interaction model: does human comment on file boost removal differentially for explicit vs implicit?
    both_fu = pd.concat(
        [I_exp[I_exp.has_followup == 1].assign(is_implicit=0), I_imp[I_imp.has_followup == 1].assign(is_implicit=1)],
        ignore_index=True,
    )
    fit_int = clustered_logit(
        "removed ~ is_implicit * human_commented_file + log_pos + file_is_test_int + C(agent)",
        both_fu,
    )
    # Direct comparison of removal rate among human-commented SATD files: implicit vs explicit
    comm_exp = I_exp[(I_exp.has_followup == 1) & (I_exp.human_commented_file == 1)]
    comm_imp = I_imp[(I_imp.has_followup == 1) & (I_imp.human_commented_file == 1)]

    out["part_c_review_triggers_removal"] = {
        "explicit_ai_satd": summarize_trigger(I_exp, "explicit"),
        "implicit_ai_satd": summarize_trigger(I_imp, "implicit"),
        "among_commented_files_implicit_vs_explicit": two_by_two(
            int(comm_imp.removed.sum()), len(comm_imp),
            int(comm_exp.removed.sum()), len(comm_exp),
        ) if (len(comm_imp) and len(comm_exp)) else None,
        "interaction_model_followup": {
            "is_implicit": term_or(fit_int, "is_implicit"),
            "human_commented_file": term_or(fit_int, "human_commented_file"),
            "interaction_implicit_x_commented": term_or(fit_int, "is_implicit:human_commented_file"),
        },
    }

    # BH FDR over headline reviewer blindness p-values
    heads = {
        "PR CR: explicit_only vs none": out["part_a_pr_level"]["all_ai_agent_prs"]["adjusted_logit"]["has_human_changes_requested"]["vs_none"]["explicit_only"]["p"],
        "PR CR: implicit_only vs none": out["part_a_pr_level"]["all_ai_agent_prs"]["adjusted_logit"]["has_human_changes_requested"]["vs_none"]["implicit_only"]["p"],
        "PR CR: implicit_only vs explicit_only": out["part_a_pr_level"]["all_ai_agent_prs"]["adjusted_logit"]["has_human_changes_requested"]["implicit_only_vs_explicit_only"]["p"],
        "File commented (adj): implicit vs explicit": out["part_b_file_level"]["all_files"]["adjusted_logit_implicit_vs_explicit"]["human_commented_file"]["adj_churn_test_agent"]["p"],
        "File debt mention (adj): implicit vs explicit": out["part_b_file_level"]["all_files"]["adjusted_logit_implicit_vs_explicit"]["human_debt_on_file"]["adj_churn_test_agent"]["p"],
        "File/PR debt mention (adj): implicit vs explicit": out["part_b_file_level"]["all_files"]["adjusted_logit_implicit_vs_explicit"]["human_debt_on_file_or_pr"]["adj_churn_test_agent"]["p"],
        "Trigger removal (explicit, adj)": out["part_c_review_triggers_removal"]["explicit_ai_satd"]["with_followup_commits"]["adjusted_logit_commented_on_file"]["p"],
        "Trigger removal (implicit, adj)": out["part_c_review_triggers_removal"]["implicit_ai_satd"]["with_followup_commits"]["adjusted_logit_commented_on_file"]["p"],
    }
    valid_heads = {k: v for k, v in heads.items() if v is not None}
    adj = multipletests(list(valid_heads.values()), method="fdr_bh")[1]
    out["BH_adjusted_p"] = dict(zip(valid_heads.keys(), r(adj)))

    out_path = RESULTS / "reviewer_blindness.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[03] Wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
