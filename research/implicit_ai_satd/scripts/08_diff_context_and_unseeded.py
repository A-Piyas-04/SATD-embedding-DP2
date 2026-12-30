"""Cross-Stream Experiment:
1. Unseeded Implicit SATD Discovery (eliminates regex confirmation bias for RQ1)
   Runs the zero-shot Sutoyo-trained MIDE detector on 4,000 non-keyword AIDev
   comments (2,000 AI across 5 agents + 2,000 Human) that matched NONE of
   RX_STRICT, RX_IMPLICIT, or RX_PAPER. Tests whether AI comments still show
   elevated marker-free SATD probability & flag rates, and whether flagged
   unseeded comments co-occur with stripped-code diff shortcuts (ctx_any_shortcut)
   and broad deferral prose.

2. MIDE + Stripped-Code Diff-Context Fusion (completes RQ5)
   Evaluates orthogonal fusion of zero-shot MIDE probability channels
   (trained exclusively on Sutoyo human comments — never seeing AIDev regexes)
   with 5 stripped-code diff-context features (`ctx_stub_body`, `ctx_dummy_return`,
   `ctx_mock_hardcode`, `ctx_lint_suppress`, `file_is_test`) under 5-fold
   repo-grouped CV on AIDev (explicit + implicit vs unseeded non-SATD, AND
   implicit-only vs unseeded non-SATD, plus production-files-only).

Outputs:
  - results/diff_context_unseeded.json
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from mide_helper import DEFAULT_MIDE_ARTIFACT, extract_mide_features_for_df, load_mide_artifact
from satd_common import EmbeddingCache

DATA_PROC = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"
OUT_JSON = RESULTS_DIR / "diff_context_unseeded.json"
RNG = np.random.default_rng(42)

CTX_COLS = [
    "ctx_stub_body",
    "ctx_dummy_return",
    "ctx_mock_hardcode",
    "ctx_lint_suppress",
    "file_is_test",
]


def rd(x, n=4):
    if x is None:
        return None
    x = float(x)
    return round(x, n) if np.isfinite(x) else None


def wilson_ci(k: int, n: int, z: float = 1.959964) -> List[float]:
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt((p * (1 - p) + z**2 / (4 * n)) / n) / denom
    return [rd(max(0.0, center - half)), rd(min(1.0, center + half))]


def fisher_or_ci(a: int, b: int, c: int, d: int) -> Dict:
    """2x2 [[a, b], [c, d]] where row0=exposed (pos, neg), row1=unexposed (pos, neg)."""
    table = np.array([[a, b], [c, d]], dtype=float)
    odds, pval = stats.fisher_exact(table)
    # Woolf log-OR CI with 0.5 Haldane correction if any cell is 0
    t_ci = table + (0.5 if np.any(table == 0) else 0.0)
    log_or = np.log((t_ci[0, 0] * t_ci[1, 1]) / (t_ci[0, 1] * t_ci[1, 0]))
    se = np.sqrt(np.sum(1.0 / t_ci))
    lo, hi = np.exp(log_or - 1.96 * se), np.exp(log_or + 1.96 * se)
    return {
        "exposed_rate": rd(a / (a + b)) if (a + b) else 0.0,
        "exposed_ci": wilson_ci(a, a + b),
        "control_rate": rd(c / (c + d)) if (c + d) else 0.0,
        "control_ci": wilson_ci(c, c + d),
        "or": rd(odds),
        "ci": [rd(lo), rd(hi)],
        "p": float(f"{pval:.4g}"),
        "counts": {"a": int(a), "b": int(b), "c": int(c), "d": int(d)},
    }


def cliffs_delta_ci(x: np.ndarray, y: np.ndarray, n_boot: int = 400) -> Dict:
    u_stat, pval = stats.mannwhitneyu(x, y, alternative="two-sided")
    delta = 2.0 * u_stat / (len(x) * len(y)) - 1.0
    boots = []
    for _ in range(n_boot):
        xb = x[RNG.integers(0, len(x), len(x))]
        yb = y[RNG.integers(0, len(y), len(y))]
        ub, _ = stats.mannwhitneyu(xb, yb, alternative="two-sided")
        boots.append(2.0 * ub / (len(xb) * len(yb)) - 1.0)
    return {
        "cliffs_delta": rd(delta),
        "ci": [rd(np.percentile(boots, 2.5)), rd(np.percentile(boots, 97.5))],
        "p": float(f"{pval:.4g}"),
        "median_x": rd(np.median(x)),
        "mean_x": rd(np.mean(x)),
        "median_y": rd(np.median(y)),
        "mean_y": rd(np.mean(y)),
    }


def clustered_logit_or(df: pd.DataFrame, formula: str, term: str, cluster_col: str = "repo") -> Dict:
    d = df.dropna(subset=[cluster_col]).copy()
    groups = pd.factorize(d[cluster_col])[0]
    fit = smf.glm(formula, data=d, family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": groups}
    )
    lo, hi = fit.conf_int().loc[term]
    return {
        "or": rd(np.exp(fit.params[term])),
        "ci": [rd(np.exp(lo)), rd(np.exp(hi))],
        "p": float(f"{fit.pvalues[term]:.4g}"),
        "n": int(fit.nobs),
        "n_clusters": int(d[cluster_col].nunique()),
    }


def eval_binary_scores(y_true: np.ndarray, probs: np.ndarray, groups: np.ndarray, fpr_target: float = 0.05) -> Dict:
    """Evaluate continuous probability predictions on unseen repos with group-bootstrap CIs."""
    y_true = np.asarray(y_true, dtype=int)
    probs = np.asarray(probs, dtype=float)
    pr_auc = float(average_precision_score(y_true, probs))
    roc_auc = float(roc_auc_score(y_true, probs))

    # Threshold calibrated strictly on negative (unseeded) distribution at 5% FPR,
    # plus standard 0.5 threshold
    neg_probs = probs[y_true == 0]
    tau_fpr = float(np.quantile(neg_probs, 1.0 - fpr_target))
    pred_fpr = (probs >= tau_fpr).astype(int)
    pred_05 = (probs >= 0.50).astype(int)

    def _stats(pred):
        tp = int(((pred == 1) & (y_true == 1)).sum())
        fp = int(((pred == 1) & (y_true == 0)).sum())
        tn = int(((pred == 0) & (y_true == 0)).sum())
        fn = int(((pred == 0) & (y_true == 1)).sum())
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        fpr = fp / (fp + tn) if (fp + tn) else 0.0
        return {
            "macro_f1": rd(f1_score(y_true, pred, average="macro")),
            "mcc": rd(matthews_corrcoef(y_true, pred)),
            "satd_f1": rd(f1_score(y_true, pred, pos_label=1)),
            "precision": rd(prec),
            "recall": rd(rec),
            "fpr": rd(fpr),
            "counts": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        }

    # Repo-clustered bootstrap CI for PR-AUC & ROC-AUC
    codes, uniq = pd.factorize(groups)
    n_u = len(uniq)
    pr_boots, roc_boots = [], []
    for _ in range(300):
        w = np.bincount(RNG.integers(0, n_u, n_u), minlength=n_u)[codes]
        mask = w > 0
        if len(np.unique(y_true[mask])) == 2:
            pr_boots.append(average_precision_score(y_true[mask], probs[mask], sample_weight=w[mask]))
            roc_boots.append(roc_auc_score(y_true[mask], probs[mask], sample_weight=w[mask]))

    return {
        "pr_auc": rd(pr_auc),
        "pr_auc_ci": [rd(np.percentile(pr_boots, 2.5)), rd(np.percentile(pr_boots, 97.5))],
        "roc_auc": rd(roc_auc),
        "roc_auc_ci": [rd(np.percentile(roc_boots, 2.5)), rd(np.percentile(roc_boots, 97.5))],
        "at_p05": _stats(pred_05),
        f"at_fpr{int(fpr_target*100):02d}": {**_stats(pred_fpr), "threshold": rd(tau_fpr)},
    }


def paired_repo_bootstrap_diff(
    y_true: np.ndarray, probs_a: np.ndarray, probs_b: np.ndarray, groups: np.ndarray, n_boot: int = 500
) -> Dict:
    """Paired repo-bootstrap difference (A - B) in PR-AUC and ROC-AUC."""
    codes, uniq = pd.factorize(groups)
    n_u = len(uniq)
    d_pr, d_roc = [], []
    obs_pr = average_precision_score(y_true, probs_a) - average_precision_score(y_true, probs_b)
    obs_roc = roc_auc_score(y_true, probs_a) - roc_auc_score(y_true, probs_b)
    for _ in range(n_boot):
        w = np.bincount(RNG.integers(0, n_u, n_u), minlength=n_u)[codes]
        mask = w > 0
        if len(np.unique(y_true[mask])) == 2:
            d_pr.append(
                average_precision_score(y_true[mask], probs_a[mask], sample_weight=w[mask])
                - average_precision_score(y_true[mask], probs_b[mask], sample_weight=w[mask])
            )
            d_roc.append(
                roc_auc_score(y_true[mask], probs_a[mask], sample_weight=w[mask])
                - roc_auc_score(y_true[mask], probs_b[mask], sample_weight=w[mask])
            )
    d_pr, d_roc = np.asarray(d_pr), np.asarray(d_roc)
    # Two-sided bootstrap p-value
    p_pr = 2.0 * min((d_pr <= 0).mean(), (d_pr >= 0).mean())
    p_roc = 2.0 * min((d_roc <= 0).mean(), (d_roc >= 0).mean())
    return {
        "delta_pr_auc": rd(obs_pr),
        "delta_pr_auc_ci": [rd(np.percentile(d_pr, 2.5)), rd(np.percentile(d_pr, 97.5))],
        "p_pr_auc": float(f"{max(p_pr, 1.0/n_boot):.4g}"),
        "delta_roc_auc": rd(obs_roc),
        "delta_roc_auc_ci": [rd(np.percentile(d_roc, 2.5)), rd(np.percentile(d_roc, 97.5))],
        "p_roc_auc": float(f"{max(p_roc, 1.0/n_boot):.4g}"),
    }


def run_repo_grouped_fusion(
    df: pd.DataFrame, y_col: str, feature_sets: Dict[str, List[str]]
) -> Dict:
    """5-fold repo-grouped CV for orthogonal MIDE + Diff-Context fusion."""
    y = df[y_col].values.astype(int)
    groups = df["repo"].fillna("unknown").values
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    splits = list(sgkf.split(df, y, groups))

    oof_probs: Dict[str, np.ndarray] = {}
    metrics: Dict[str, Dict] = {}

    # Also record raw zero-shot MIDE fused probability (no AIDev training at all!)
    oof_probs["mide_zeroshot_raw"] = df["mide_p_fused"].values.astype(float)
    metrics["mide_zeroshot_raw"] = eval_binary_scores(y, oof_probs["mide_zeroshot_raw"], groups)

    for name, cols in feature_sets.items():
        X = df[cols].values.astype(float)
        # Apply logit transform to probability columns for linear calibration
        X_proc = X.copy()
        for j, c in enumerate(cols):
            if c.startswith("mide_p_"):
                p = np.clip(X_proc[:, j], 1e-5, 1.0 - 1e-5)
                X_proc[:, j] = np.log(p / (1.0 - p))

        probs = np.zeros(len(df), dtype=float)
        coefs = []
        for tr, te in splits:
            sc = StandardScaler()
            Xtr = sc.fit_transform(X_proc[tr])
            Xte = sc.transform(X_proc[te])
            clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=42)
            clf.fit(Xtr, y[tr])
            probs[te] = clf.predict_proba(Xte)[:, 1]
            coefs.append(clf.coef_[0])
        oof_probs[name] = probs
        m = eval_binary_scores(y, probs, groups)
        m["mean_std_coefs"] = {c: rd(v) for c, v in zip(cols, np.mean(coefs, axis=0))}
        metrics[name] = m

    # Paired bootstrap comparisons: MIDE+DiffContext vs MIDE-only
    comparisons = {}
    if "mide_plus_diffctx" in oof_probs and "mide_channels_only" in oof_probs:
        comparisons["mide_plus_diffctx_vs_mide_only"] = paired_repo_bootstrap_diff(
            y, oof_probs["mide_plus_diffctx"], oof_probs["mide_channels_only"], groups
        )
    if "mide_plus_diffctx" in oof_probs and "diffctx_only" in oof_probs:
        comparisons["mide_plus_diffctx_vs_diffctx_only"] = paired_repo_bootstrap_diff(
            y, oof_probs["mide_plus_diffctx"], oof_probs["diffctx_only"], groups
        )

    # Subgroup recall at 5% FPR if kind column exists
    subgroup = {}
    if "kind" in df.columns:
        for name in ["mide_zeroshot_raw", "diffctx_only", "mide_channels_only", "mide_plus_diffctx"]:
            if name not in oof_probs:
                continue
            pr = oof_probs[name]
            tau = float(np.quantile(pr[y == 0], 0.95))
            hit = pr >= tau
            sub = {}
            for k in sorted(df["kind"].unique()):
                mask = df["kind"].values == k
                n_k = int(mask.sum())
                h_k = int(hit[mask].sum())
                sub[k] = {"n": n_k, "rate": rd(h_k / n_k) if n_k else 0.0, "ci": wilson_ci(h_k, n_k)}
            subgroup[name] = sub

    return {"metrics": metrics, "paired_comparisons": comparisons, "subgroup_at_fpr05": subgroup}


def main():
    print("[08] Loading persisted zero-shot MIDE artifact...", flush=True)
    cache = EmbeddingCache(threads=4)
    model, meta = load_mide_artifact(DEFAULT_MIDE_ARTIFACT, cache=cache)
    print(f"     Loaded MIDE: encoders={model.encoders}, mode={model.mode}, meta={meta}", flush=True)

    # =========================================================================
    # PART 1: UNSEEDED NON-KEYWORD DISCOVERY (4,000 comments)
    # =========================================================================
    print("\n[08] Part 1: Scoring 4,000 unseeded non-keyword comments...", flush=True)
    uns = pd.read_csv(DATA_PROC / "unseeded_sample.csv")
    for c in CTX_COLS + ["ctx_any_shortcut", "broad_deferral"]:
        uns[c] = uns[c].astype(int)
    uns["is_ai"] = (uns["author_type"] == "ai").astype(int)

    mide_uns = extract_mide_features_for_df(uns, text_col="text", model=model, cache=cache)
    uns = pd.concat([uns, mide_uns], axis=1)

    ai_u = uns[uns["is_ai"] == 1]
    hu_u = uns[uns["is_ai"] == 0]

    part1 = {
        "n_total": int(len(uns)),
        "n_ai": int(len(ai_u)),
        "n_human": int(len(hu_u)),
        "mide_artifact_meta": meta,
        "zero_shot_flag_ai_vs_human": fisher_or_ci(
            int(ai_u["mide_pred"].sum()), int((1 - ai_u["mide_pred"]).sum()),
            int(hu_u["mide_pred"].sum()), int((1 - hu_u["mide_pred"]).sum()),
        ),
        "zero_shot_flag_prod_only": fisher_or_ci(
            int(ai_u[ai_u["file_is_test"] == 0]["mide_pred"].sum()),
            int((1 - ai_u[ai_u["file_is_test"] == 0]["mide_pred"]).sum()),
            int(hu_u[hu_u["file_is_test"] == 0]["mide_pred"].sum()),
            int((1 - hu_u[hu_u["file_is_test"] == 0]["mide_pred"]).sum()),
        ),
        "high_conf_inv_p70_ai_vs_human": fisher_or_ci(
            int((ai_u["mide_p_inv"] >= 0.70).sum()), int((ai_u["mide_p_inv"] < 0.70).sum()),
            int((hu_u["mide_p_inv"] >= 0.70).sum()), int((hu_u["mide_p_inv"] < 0.70).sum()),
        ),
        "continuous_p_inv_ai_vs_human": cliffs_delta_ci(
            ai_u["mide_p_inv"].values, hu_u["mide_p_inv"].values
        ),
        "continuous_p_fused_ai_vs_human": cliffs_delta_ci(
            ai_u["mide_p_fused"].values, hu_u["mide_p_fused"].values
        ),
    }

    # Adjusted repo-clustered logistic regression on unseeded flag
    top_langs = uns["language"].value_counts()
    uns["lang2"] = uns["language"].where(uns["language"].map(top_langs) >= 100, "Other")
    part1["adjusted_logit_mide_pred"] = clustered_logit_or(
        uns, "mide_pred ~ is_ai + file_is_test + C(lang2)", "is_ai"
    )
    part1["adjusted_logit_mide_pred_prod"] = clustered_logit_or(
        uns[uns["file_is_test"] == 0], "mide_pred ~ is_ai + C(lang2)", "is_ai"
    )

    # Per-agent breakdown on unseeded comments
    by_agent = {}
    for ag, g in ai_u.groupby("agent"):
        k = int(g["mide_pred"].sum())
        n = int(len(g))
        by_agent[ag] = {
            "n": n,
            "mide_flagged": k,
            "mide_flag_rate": rd(k / n),
            "ci": wilson_ci(k, n),
            "mean_p_inv": rd(g["mide_p_inv"].mean()),
            "broad_deferral_rate": rd(g["broad_deferral"].mean()),
        }
    by_agent["Human"] = {
        "n": int(len(hu_u)),
        "mide_flagged": int(hu_u["mide_pred"].sum()),
        "mide_flag_rate": rd(hu_u["mide_pred"].mean()),
        "ci": wilson_ci(int(hu_u["mide_pred"].sum()), int(len(hu_u))),
        "mean_p_inv": rd(hu_u["mide_p_inv"].mean()),
        "broad_deferral_rate": rd(hu_u["broad_deferral"].mean()),
    }
    part1["by_agent"] = by_agent

    # External validation of MIDE-flagged unseeded comments via stripped-code shortcuts & broad_deferral
    fl = uns[uns["mide_pred"] == 1]
    nf = uns[uns["mide_pred"] == 0]
    part1["external_validation_of_unseeded_flags"] = {
        "ctx_any_shortcut_all": fisher_or_ci(
            int(fl["ctx_any_shortcut"].sum()), int((1 - fl["ctx_any_shortcut"]).sum()),
            int(nf["ctx_any_shortcut"].sum()), int((1 - nf["ctx_any_shortcut"]).sum()),
        ),
        "ctx_any_shortcut_ai": fisher_or_ci(
            int(ai_u[ai_u["mide_pred"] == 1]["ctx_any_shortcut"].sum()),
            int((1 - ai_u[ai_u["mide_pred"] == 1]["ctx_any_shortcut"]).sum()),
            int(ai_u[ai_u["mide_pred"] == 0]["ctx_any_shortcut"].sum()),
            int((1 - ai_u[ai_u["mide_pred"] == 0]["ctx_any_shortcut"]).sum()),
        ),
        "broad_deferral_all": fisher_or_ci(
            int(fl["broad_deferral"].sum()), int((1 - fl["broad_deferral"]).sum()),
            int(nf["broad_deferral"].sum()), int((1 - nf["broad_deferral"]).sum()),
        ),
        "broad_deferral_ai": fisher_or_ci(
            int(ai_u[ai_u["mide_pred"] == 1]["broad_deferral"].sum()),
            int((1 - ai_u[ai_u["mide_pred"] == 1]["broad_deferral"]).sum()),
            int(ai_u[ai_u["mide_pred"] == 0]["broad_deferral"].sum()),
            int((1 - ai_u[ai_u["mide_pred"] == 0]["broad_deferral"]).sum()),
        ),
    }

    # Top-20 highest-confidence unseeded AI discoveries (deduplicated by repo for diversity)
    top_disc = (
        ai_u.sort_values("mide_p_inv", ascending=False)
        .drop_duplicates("repo")
        .head(20)
    )
    part1["top_unseeded_ai_discoveries"] = [
        {
            "agent": str(r.agent),
            "repo": str(r.repo),
            "file": str(r.file),
            "file_is_test": bool(r.file_is_test),
            "language": str(r.language),
            "mide_p_inv": rd(r.mide_p_inv),
            "mide_p_fused": rd(r.mide_p_fused),
            "broad_deferral": bool(r.broad_deferral),
            "ctx_any_shortcut": bool(r.ctx_any_shortcut),
            "text": str(r.text)[:350],
            "ctx_code_snippet": str(r.ctx_code_snippet)[:200] if pd.notna(r.ctx_code_snippet) else "",
        }
        for r in top_disc.itertuples()
    ]

    print(
        f"     Unseeded MIDE flag rate: AI={part1['zero_shot_flag_ai_vs_human']['exposed_rate']:.3f} "
        f"vs Human={part1['zero_shot_flag_ai_vs_human']['control_rate']:.3f} "
        f"(OR={part1['zero_shot_flag_ai_vs_human']['or']}, p={part1['zero_shot_flag_ai_vs_human']['p']}, "
        f"adj OR={part1['adjusted_logit_mide_pred']['or']})",
        flush=True,
    )
    print(
        f"     Flagged unseeded -> ctx_any_shortcut OR={part1['external_validation_of_unseeded_flags']['ctx_any_shortcut_all']['or']} "
        f"(p={part1['external_validation_of_unseeded_flags']['ctx_any_shortcut_all']['p']}), "
        f"broad_deferral OR={part1['external_validation_of_unseeded_flags']['broad_deferral_all']['or']} "
        f"(p={part1['external_validation_of_unseeded_flags']['broad_deferral_all']['p']})",
        flush=True,
    )

    # =========================================================================
    # PART 2: MIDE + STRIPPED-CODE DIFF-CONTEXT FUSION (REPO-GROUPED CV)
    # =========================================================================
    print("\n[08] Part 2: Running MIDE + Stripped-Code Diff-Context Fusion (5-fold repo-grouped CV)...", flush=True)
    satd = pd.read_parquet(DATA_PROC / "satd_ext.parquet")
    satd = satd[(satd["atype"].isin(["ai", "human"])) & (~satd["moved"])].copy()
    satd = satd[satd["strict"] | satd["implicit"]].copy()
    satd["kind"] = np.where(
        satd["atype"] == "ai",
        np.where(satd["strict"], "ai_explicit", "ai_implicit"),
        np.where(satd["strict"], "human_explicit", "human_implicit"),
    )
    satd = satd.drop_duplicates("key").reset_index(drop=True)
    for c in CTX_COLS + ["ctx_any_shortcut"]:
        satd[c] = satd[c].astype(int)

    mide_satd = extract_mide_features_for_df(satd, text_col="text", model=model, cache=cache)
    satd = pd.concat([satd, mide_satd], axis=1)

    keep_cols = ["text", "repo", "kind", "mide_p_full", "mide_p_inv", "mide_p_fused", "mide_pred"] + CTX_COLS + ["ctx_any_shortcut"]
    pos_df = satd[keep_cols].copy()
    pos_df["y"] = 1

    neg_df = uns.copy()
    neg_df["kind"] = np.where(neg_df["is_ai"] == 1, "unseeded_ai", "unseeded_human")
    neg_df = neg_df[keep_cols].copy()
    neg_df["y"] = 0

    full_df = pd.concat([pos_df, neg_df], ignore_index=True)

    feature_sets = {
        "diffctx_only": CTX_COLS,
        "mide_channels_only": ["mide_p_full", "mide_p_inv"],
        "mide_plus_diffctx": ["mide_p_full", "mide_p_inv"] + CTX_COLS,
    }

    # Benchmark A: All SATD (explicit + implicit) vs Unseeded Non-SATD
    res_all = run_repo_grouped_fusion(full_df, "y", feature_sets)
    # Benchmark B: Implicit-Only AI SATD vs Unseeded Non-SATD
    imp_df = pd.concat([pos_df[pos_df["kind"] == "ai_implicit"], neg_df], ignore_index=True)
    res_imp = run_repo_grouped_fusion(imp_df, "y", feature_sets)
    # Benchmark C: Production-Files-Only Implicit AI SATD vs Production Unseeded Non-SATD
    imp_prod = imp_df[imp_df["file_is_test"] == 0].reset_index(drop=True)
    prod_feature_sets = {
        "diffctx_only": [c for c in CTX_COLS if c != "file_is_test"],
        "mide_channels_only": ["mide_p_full", "mide_p_inv"],
        "mide_plus_diffctx": ["mide_p_full", "mide_p_inv"] + [c for c in CTX_COLS if c != "file_is_test"],
    }
    res_imp_prod = run_repo_grouped_fusion(imp_prod, "y", prod_feature_sets)

    for label, r in [("All SATD", res_all), ("AI Implicit Only", res_imp), ("AI Implicit Prod-Only", res_imp_prod)]:
        m0 = r["metrics"]["mide_channels_only"]
        m1 = r["metrics"]["mide_plus_diffctx"]
        dc = r["metrics"]["diffctx_only"]
        cmp = r["paired_comparisons"]["mide_plus_diffctx_vs_mide_only"]
        print(
            f"     [{label}] DiffCtx-only PR-AUC={dc['pr_auc']:.4f} | "
            f"MIDE-only PR-AUC={m0['pr_auc']:.4f} (Rec@5%FPR={m0['at_fpr05']['recall']:.4f}) -> "
            f"MIDE+DiffCtx PR-AUC={m1['pr_auc']:.4f} (Rec@5%FPR={m1['at_fpr05']['recall']:.4f}) | "
            f"delta_PR={cmp['delta_pr_auc']:+.4f} (p={cmp['p_pr_auc']})",
            flush=True,
        )

    payload = {
        "part1_unseeded_discovery": part1,
        "part2_diff_context_fusion": {
            "counts": {
                "all_satd_n": int(len(pos_df)),
                "ai_implicit_n": int((pos_df["kind"] == "ai_implicit").sum()),
                "ai_explicit_n": int((pos_df["kind"] == "ai_explicit").sum()),
                "human_explicit_n": int((pos_df["kind"] == "human_explicit").sum()),
                "human_implicit_n": int((pos_df["kind"] == "human_implicit").sum()),
                "unseeded_n": int(len(neg_df)),
                "unique_repos_all": int(full_df["repo"].nunique()),
                "unique_repos_imp_prod": int(imp_prod["repo"].nunique()),
            },
            "all_satd_vs_unseeded": res_all,
            "ai_implicit_vs_unseeded": res_imp,
            "ai_implicit_prod_vs_unseeded_prod": res_imp_prod,
        },
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[08] Saved {OUT_JSON} cleanly.", flush=True)


if __name__ == "__main__":
    main()
