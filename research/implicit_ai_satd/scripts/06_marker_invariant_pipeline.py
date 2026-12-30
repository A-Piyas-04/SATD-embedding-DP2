"""Deliverable 2: MIDE (Marker-Invariant Debt Extraction) & Counterfactual Marker-Dropout Pipeline.

Evaluates:
  1. Counterfactual Marker-Dropout Ablation (p in [0.0, 0.25, 0.50, 0.75, 1.0]) on
     leakage-free Sutoyo code_comments (originals vs with_aug), across TF-IDF+SVM,
     BGE-small+LR, BGE-small+XGB, and MiniLM+XGB.
  2. MIDE Component Ablations (Dual-View Training, Marker-Free Lexical-Intent Features,
     and Dual-Branch Calibrated Fusion: weighted / max / noisy-OR across LR, XGB, and
     LR+XGB Hybrid, single-encoder BGE-small and multi-encoder BGE-small+MiniLM).
  3. Simultaneous Evaluation across 4 Benchmarks:
       (1) In-distribution leakage-free Sutoyo code_comments originals (5-fold family-grouped CV):
           Macro-F1 (95% CI), MCC, PR-AUC, SATD F1, Precision, Recall, FPR, markerless & stripped recall.
       (2) External Brahmi MSR 2026 Transfer (AI n=567, Human n=1,664):
           recall overall, with marker, without marker, counterfactual marker-stripped.
       (3) AIDev AI-Agent Explicit & Implicit SATD Benchmark (n=5,715):
           zero-shot recall per group, per AI agent, per implicit archetype, per language.
       (4) Brahmi 4-class Categorization Transfer (n=367 mapped AI comments):
           Macro-F1, MCC, per-class F1 comparing comments-only vs all-4-artifacts across
           TF-IDF+SVM, BGE-small+LR/XGB, MiniLM+XGB, and MIDE variants + within-AI repo-CV upper bound.
  4. Paired McNemar's exact & chi2 tests comparing MIDE vs p=0.0 baselines on:
       (a) Brahmi markerless AI SATD (n=60) & marker-stripped AI SATD (n=567),
       (b) AIDev AI implicit SATD (n=2,427) & human implicit SATD (n=120),
       (c) Sutoyo grouped human originals (n=45,227 overall accuracy, SATD recall, markerless human recall).
  5. Exports fitted best MIDE artifact (`data/processed/emb_cache/mide_best_model.joblib`)
     and AIDev MIDE features (`data/processed/aidev_mide_features.parquet`) for downstream
     Diff-Context Fusion scripts.

Outputs:
  - results/pipeline_results.json (incrementally checkpointed per variant)
  - results/ablation_table.csv
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedGroupKFold

warnings.filterwarnings("ignore")

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from mide_helper import (
    DEFAULT_MIDE_ARTIFACT,
    MIDEModel,
    extract_mide_features_for_df,
    save_mide_artifact,
)
from satd_common import (
    ARTIFACTS,
    EMB_CACHE_DIR,
    IMPLICIT_ARCHETYPES,
    INTENT_FEATURE_NAMES,
    MARK_RX,
    RESULTS_DIR,
    ROOT,
    EmbeddingCache,
    evaluate_predictions,
    fit_dense_clf,
    fit_tfidf_svm,
    group_bootstrap_recall,
    load_aidev_satd,
    load_brahmi,
    load_sutoyo,
    mcnemar_test,
    predict_dense_clf,
    predict_tfidf_svm,
    rd,
    strip_markers,
)

BGE_MODEL = "BAAI/bge-small-en-v1.5"
MINILM_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
JINA_SMALL_MODEL = "jinaai/jina-embeddings-v2-small-en"
PREDS_CKPT_PATH = EMB_CACHE_DIR / "pipeline_preds_ckpt.npz"


def apply_dropout_texts(texts: Sequence[str], p: float, seed: int) -> List[str]:
    if p <= 0.0:
        return list(texts)
    if p >= 1.0:
        return [strip_markers(t) for t in texts]
    rng = np.random.default_rng(seed)
    flags = rng.random(len(texts)) < p
    return [strip_markers(t) if d else t for t, d in zip(texts, flags)]


def eval_brahmi_split(df: pd.DataFrame, pred_orig: np.ndarray, pred_strip: np.ndarray) -> Dict:
    hit_orig = (pred_orig == "SATD")
    hit_strip = (pred_strip == "SATD")
    has_m = df["has_marker"].values
    repos = df["repo"].values

    overall = group_bootstrap_recall(hit_orig, repos, seed=42)
    with_m = group_bootstrap_recall(hit_orig[has_m], repos[has_m], seed=43)
    without_m = group_bootstrap_recall(hit_orig[~has_m], repos[~has_m], seed=44)
    stripped = group_bootstrap_recall(hit_strip, repos, seed=45)
    return {
        "n": int(len(df)),
        "has_marker_n": int(has_m.sum()),
        "without_marker_n": int((~has_m).sum()),
        "has_marker_pct": rd(100.0 * has_m.mean()),
        "recall_overall": overall["recall"],
        "recall_overall_ci": overall["ci"],
        "recall_with_marker": with_m["recall"],
        "recall_with_marker_ci": with_m["ci"],
        "recall_without_marker": without_m["recall"],
        "recall_without_marker_ci": without_m["ci"],
        "recall_marker_stripped": stripped["recall"],
        "recall_marker_stripped_ci": stripped["ci"],
        "marker_dependence_drop": rd((overall["recall"] or 0.0) - (stripped["recall"] or 0.0)),
    }


def eval_aidev_predictions(df: pd.DataFrame, pred_orig: np.ndarray, pred_strip: np.ndarray) -> Dict:
    hit = (pred_orig == "SATD")
    hit_strip = (pred_strip == "SATD")
    repos = df["repo"].values
    ai_m = df["author_type"].values == "ai"
    hu_m = df["author_type"].values == "human"
    exp_m = df["kind"].values == "explicit"
    imp_m = df["kind"].values == "implicit"

    groups_out = {}
    for gname, mask in [
        ("ai_explicit", ai_m & exp_m),
        ("ai_implicit", ai_m & imp_m),
        ("human_explicit", hu_m & exp_m),
        ("human_implicit", hu_m & imp_m),
        ("ai_overall", ai_m),
        ("human_overall", hu_m),
    ]:
        groups_out[gname] = group_bootstrap_recall(hit[mask], repos[mask], seed=42)
    groups_out["ai_explicit_counterfactual_stripped"] = group_bootstrap_recall(
        hit_strip[ai_m & exp_m], repos[ai_m & exp_m], seed=42
    )
    groups_out["human_explicit_counterfactual_stripped"] = group_bootstrap_recall(
        hit_strip[hu_m & exp_m], repos[hu_m & exp_m], seed=42
    )

    by_agent = {}
    for agent in ["Copilot", "Claude", "Cursor", "Devin", "Jules"]:
        am = ai_m & (df["agent"].values == agent)
        by_agent[agent] = {
            "overall": group_bootstrap_recall(hit[am], repos[am], seed=42),
            "explicit": group_bootstrap_recall(hit[am & exp_m], repos[am & exp_m], seed=42),
            "implicit": group_bootstrap_recall(hit[am & imp_m], repos[am & imp_m], seed=42),
        }

    by_archetype_ai = {}
    by_archetype_all = {}
    for arch in IMPLICIT_ARCHETYPES:
        col = f"arch_{arch}"
        by_archetype_ai[arch] = group_bootstrap_recall(hit[ai_m & imp_m & df[col].values], repos[ai_m & imp_m & df[col].values], seed=42)
        by_archetype_all[arch] = group_bootstrap_recall(hit[imp_m & df[col].values], repos[imp_m & df[col].values], seed=42)

    by_language_ai_imp = {}
    for lang in sorted(df["language"].dropna().unique().tolist()):
        lm = ai_m & imp_m & (df["language"].values == lang)
        if lm.sum() > 0:
            by_language_ai_imp[lang] = group_bootstrap_recall(hit[lm], repos[lm], seed=42)

    return {
        "by_group": groups_out,
        "by_agent": by_agent,
        "by_archetype_ai_implicit": by_archetype_ai,
        "by_archetype_all_implicit": by_archetype_all,
        "by_language_ai_implicit": by_language_ai_imp,
    }


def _tfidf_fold_eval(tr_texts, tr_y, te_orig, te_strip, p_drop, seed):
    tr_drop = apply_dropout_texts(tr_texts, p_drop, seed=seed)
    m = fit_tfidf_svm(tr_drop, tr_y)
    p_o, s_o = predict_tfidf_svm(m, te_orig, binary_pos="SATD")
    p_s, _ = predict_tfidf_svm(m, te_strip, binary_pos="SATD")
    return p_o, s_o, p_s


def evaluate_variant(
    spec: Dict,
    df_sut: pd.DataFrame,
    y_sut: np.ndarray,
    grp_splits: List[Tuple[np.ndarray, np.ndarray]],
    brahmi_ai: pd.DataFrame,
    brahmi_hu: pd.DataFrame,
    aidev_df: pd.DataFrame,
    cache: EmbeddingCache,
) -> Tuple[Dict, Dict[str, np.ndarray], Optional[MIDEModel]]:
    t0 = time.time()
    name = spec["name"]
    train_regime = spec["train_regime"]
    ori_mask = df_sut["ori"].values
    fams = df_sut["fam"].values
    texts_orig = df_sut["t"].values
    texts_strip = df_sut["t_stripped"].values
    has_m_sut = df_sut["has_marker"].values

    oof_pred = np.empty(len(df_sut), dtype=object)
    oof_score = np.zeros(len(df_sut), dtype=np.float64)
    oof_pred_strip = np.empty(len(df_sut), dtype=object)
    fold_thresholds: List[float] = []

    is_tfidf = spec["family"] == "tfidf_svm"

    if is_tfidf:
        jobs = []
        for fi, (tr, te) in enumerate(grp_splits):
            tr_use = tr[ori_mask[tr]] if train_regime == "originals" else tr
            jobs.append((tr_use, te, 42 + fi))
        fold_outs = Parallel(n_jobs=4, prefer="processes")(
            delayed(_tfidf_fold_eval)(texts_orig[tr_u], y_sut[tr_u], texts_orig[te], texts_strip[te], spec["p_dropout"], seed)
            for tr_u, te, seed in jobs
        )
        for (_, te, _), (p_o, s_o, p_s) in zip(jobs, fold_outs):
            oof_pred[te] = p_o
            oof_score[te] = s_o
            oof_pred_strip[te] = p_s
            fold_thresholds.append(0.0)
    else:
        for fi, (tr, te) in enumerate(grp_splits):
            tr_use = tr[ori_mask[tr]] if train_regime == "originals" else tr
            m = MIDEModel(
                cache=cache,
                encoders=spec["encoders"],
                clf_kind=spec["clf_kind"],
                mode=spec["mode"],
                p_dropout=spec["p_dropout"],
                use_intent_features=spec.get("use_intent_features", False),
                intent_scale=spec.get("intent_scale", 0.50),
                fusion=spec.get("fusion", "noisy_or"),
                inv_weight=spec.get("inv_weight", 0.60),
                calibrate=spec.get("calibrate", False),
                tune_threshold=spec.get("tune_threshold", False),
                calibration_mode=spec.get("calibration_mode", "macro_f1"),
                target_fpr_full=spec.get("target_fpr_full", 0.015),
                target_fpr_inv=spec.get("target_fpr_inv", 0.045),
                max_fpr=spec.get("max_fpr", 0.04),
                threshold=spec.get("threshold", 0.50),
                xgb_scale_pos_weight=spec.get("xgb_scale_pos_weight", 1.0),
                n_jobs=4,
                seed=42 + fi,
            )
            m.fit(texts_orig[tr_use], y_sut[tr_use], groups=fams[tr_use], ori_mask=ori_mask[tr_use], binary_pos="SATD")
            p_o, s_o = m.predict(texts_orig[te], binary_pos="SATD")
            p_s, _ = m.predict(texts_strip[te], binary_pos="SATD")
            oof_pred[te] = p_o
            oof_score[te] = s_o
            oof_pred_strip[te] = p_s
            fold_thresholds.append(m.calibrated_threshold_)

    sut_res = evaluate_predictions(
        y_sut[ori_mask], oof_pred[ori_mask], fams[ori_mask], y_score=oof_score[ori_mask], binary_pos="SATD"
    )
    ori_satd = ori_mask & (y_sut == "SATD")
    ori_satd_wm = ori_satd & has_m_sut
    ori_satd_nm = ori_satd & (~has_m_sut)
    sut_res["ori_satd_with_marker_recall"] = rd((oof_pred[ori_satd_wm] == "SATD").mean())
    sut_res["ori_satd_without_marker_recall"] = rd((oof_pred[ori_satd_nm] == "SATD").mean())
    sut_res["ori_satd_without_marker_n"] = int(ori_satd_nm.sum())
    sut_res["ori_satd_counterfactual_stripped_recall"] = rd((oof_pred_strip[ori_satd] == "SATD").mean())
    sut_res["mean_threshold"] = rd(float(np.mean(fold_thresholds)))

    full_idx = np.where(ori_mask)[0] if train_regime == "originals" else np.arange(len(df_sut))
    full_model_obj: Optional[MIDEModel] = None
    if is_tfidf:
        tr_drop = apply_dropout_texts(texts_orig[full_idx], spec["p_dropout"], seed=42)
        fm = fit_tfidf_svm(tr_drop, y_sut[full_idx])
        b_ai_o, _ = predict_tfidf_svm(fm, brahmi_ai["t"].values, binary_pos="SATD")
        b_ai_s, _ = predict_tfidf_svm(fm, brahmi_ai["t_stripped"].values, binary_pos="SATD")
        b_hu_o, _ = predict_tfidf_svm(fm, brahmi_hu["t"].values, binary_pos="SATD")
        b_hu_s, _ = predict_tfidf_svm(fm, brahmi_hu["t_stripped"].values, binary_pos="SATD")
        ad_o, _ = predict_tfidf_svm(fm, aidev_df["t"].values, binary_pos="SATD")
        ad_s, _ = predict_tfidf_svm(fm, aidev_df["t_stripped"].values, binary_pos="SATD")
        full_tau = 0.0
    else:
        full_model_obj = MIDEModel(
            cache=cache,
            encoders=spec["encoders"],
            clf_kind=spec["clf_kind"],
            mode=spec["mode"],
            p_dropout=spec["p_dropout"],
            use_intent_features=spec.get("use_intent_features", False),
            intent_scale=spec.get("intent_scale", 0.50),
            fusion=spec.get("fusion", "noisy_or"),
            inv_weight=spec.get("inv_weight", 0.60),
            calibrate=spec.get("calibrate", False),
            tune_threshold=spec.get("tune_threshold", False),
            calibration_mode=spec.get("calibration_mode", "macro_f1"),
            target_fpr_full=spec.get("target_fpr_full", 0.015),
            target_fpr_inv=spec.get("target_fpr_inv", 0.045),
            max_fpr=spec.get("max_fpr", 0.04),
            threshold=spec.get("threshold", 0.50),
            xgb_scale_pos_weight=spec.get("xgb_scale_pos_weight", 1.0),
            n_jobs=4,
            seed=42,
        )
        full_model_obj.fit(
            texts_orig[full_idx], y_sut[full_idx], groups=fams[full_idx], ori_mask=ori_mask[full_idx], binary_pos="SATD"
        )
        b_ai_o, _ = full_model_obj.predict(brahmi_ai["t"].values, binary_pos="SATD")
        b_ai_s, _ = full_model_obj.predict(brahmi_ai["t_stripped"].values, binary_pos="SATD")
        b_hu_o, _ = full_model_obj.predict(brahmi_hu["t"].values, binary_pos="SATD")
        b_hu_s, _ = full_model_obj.predict(brahmi_hu["t_stripped"].values, binary_pos="SATD")
        ad_o, _ = full_model_obj.predict(aidev_df["t"].values, binary_pos="SATD")
        ad_s, _ = full_model_obj.predict(aidev_df["t_stripped"].values, binary_pos="SATD")
        full_tau = full_model_obj.calibrated_threshold_

    brahmi_res = {
        "ai": eval_brahmi_split(brahmi_ai, b_ai_o, b_ai_s),
        "human": eval_brahmi_split(brahmi_hu, b_hu_o, b_hu_s),
    }
    aidev_res = eval_aidev_predictions(aidev_df, ad_o, ad_s)
    elapsed = rd(time.time() - t0, 2)

    out = {
        "name": name,
        "config": {
            "family": spec["family"],
            "encoders": list(spec.get("encoders", [])),
            "clf_kind": spec.get("clf_kind", "svm"),
            "mode": spec.get("mode", "dropout"),
            "train_regime": train_regime,
            "p_dropout": spec["p_dropout"],
            "use_intent_features": spec.get("use_intent_features", False),
            "fusion": spec.get("fusion", None),
            "calibrate": spec.get("calibrate", False),
            "tune_threshold": spec.get("tune_threshold", False),
            "max_fpr": spec.get("max_fpr", None),
            "full_fit_threshold": rd(full_tau),
        },
        "sutoyo_grouped_originals": sut_res,
        "brahmi_transfer": brahmi_res,
        "aidev_transfer": aidev_res,
        "runtime_sec": elapsed,
    }

    preds_store = {
        "sut_ori_correct": (oof_pred[ori_mask] == y_sut[ori_mask]),
        "sut_ori_satd_hit": (oof_pred[ori_satd] == "SATD"),
        "sut_ori_satd_nomark_hit": (oof_pred[ori_satd_nm] == "SATD"),
        "brahmi_ai_hit": (b_ai_o == "SATD"),
        "brahmi_ai_nomark_hit": (b_ai_o[~brahmi_ai["has_marker"].values] == "SATD"),
        "brahmi_ai_strip_hit": (b_ai_s == "SATD"),
        "aidev_ai_imp_hit": (ad_o[(aidev_df["author_type"].values == "ai") & (aidev_df["kind"].values == "implicit")] == "SATD"),
        "aidev_hu_imp_hit": (ad_o[(aidev_df["author_type"].values == "human") & (aidev_df["kind"].values == "implicit")] == "SATD"),
        "aidev_ai_exp_hit": (ad_o[(aidev_df["author_type"].values == "ai") & (aidev_df["kind"].values == "explicit")] == "SATD"),
    }

    print(
        f"  {name:36s} | Sut F1={sut_res['macro_f1']:.4f} MCC={sut_res['mcc']:.4f} "
        f"PR={sut_res['pr_auc']:.4f} FPR={sut_res['fpr']:.4f} | "
        f"BrAI(all={brahmi_res['ai']['recall_overall']:.3f}, noM={brahmi_res['ai']['recall_without_marker']:.3f}, "
        f"str={brahmi_res['ai']['recall_marker_stripped']:.3f}) | "
        f"AIDev(AI_exp={aidev_res['by_group']['ai_explicit']['recall']:.3f}, "
        f"AI_imp={aidev_res['by_group']['ai_implicit']['recall']:.3f}, "
        f"Hu_imp={aidev_res['by_group']['human_implicit']['recall']:.3f}) [{elapsed:.1f}s]",
        flush=True,
    )
    return out, preds_store, full_model_obj


def run_brahmi_4class_transfer(df_comments: pd.DataFrame, brahmi_ty: pd.DataFrame, cache: EmbeddingCache) -> Dict:
    print(f"\n{'=' * 72}\n[06] Benchmark 4: Brahmi 4-Class Categorization Transfer\n{'=' * 72}", flush=True)
    mapped_mask = brahmi_ty["topic_4class"].notna().values
    ty_mapped = brahmi_ty.loc[mapped_mask].reset_index(drop=True)
    yt, tt, rp = ty_mapped["topic_4class"].values, ty_mapped["t"].values, ty_mapped["repo"].values

    other_dfs = [load_sutoyo(a)[0] for a in ARTIFACTS if a != "code_comments"]
    all4 = pd.concat(
        [df_comments[["t", "t_stripped", "y", "ori", "fam"]]] + [d[["t", "t_stripped", "y", "ori", "fam"]] for d in other_dfs],
        ignore_index=True,
    )
    all4_satd = all4[all4["y"] != "Not"].reset_index(drop=True)
    need_texts = list(set(all4_satd["t"].tolist() + all4_satd["t_stripped"].tolist() + ty_mapped["t"].tolist() + ty_mapped["t_stripped"].tolist()))
    cache.get(need_texts, BGE_MODEL, batch_size=256, verbose=True)
    cache.get(need_texts, MINILM_MODEL, batch_size=64, verbose=True)

    maj_cls = pd.Series(yt).value_counts().index[0]
    res: Dict = {
        "n_total_brahmi_classified": int(len(brahmi_ty)),
        "n_mapped_4class": int(len(ty_mapped)),
        "outside_4class_pct": rd(100.0 * (~mapped_mask).mean()),
        "mapped_class_counts": {str(k): int(v) for k, v in pd.Series(yt).value_counts().items()},
        "outside_topics": {
            str(k): int(v)
            for k, v in brahmi_ty.loc[~mapped_mask, "Topic"].astype(str).str.strip().value_counts().items()
        },
        "majority_baseline": evaluate_predictions(yt, np.array([maj_cls] * len(yt)), rp),
        "transfer_models": {},
        "within_ai_repo_cv_upper_bound": {},
    }

    datasets = {
        "comments_only_with_aug": df_comments[df_comments["y"] != "Not"].reset_index(drop=True),
        "comments_only_originals": df_comments[(df_comments["y"] != "Not") & df_comments["ori"]].reset_index(drop=True),
        "all4_with_aug": all4_satd,
        "all4_originals": all4_satd[all4_satd["ori"]].reset_index(drop=True),
    }

    for ds_name, tr_df in datasets.items():
        tr_t, tr_y = tr_df["t"].values, tr_df["y"].values
        ds_out: Dict = {}

        p_svm, _ = predict_tfidf_svm(fit_tfidf_svm(tr_t, tr_y), tt)
        ds_out["tfidf_svm"] = {**evaluate_predictions(yt, p_svm, rp), "accuracy": rd((p_svm == yt).mean())}

        X_tr_bge, X_te_bge = cache.get(tr_t, BGE_MODEL, verbose=False), cache.get(tt, BGE_MODEL, verbose=False)
        for ck in ["lr", "xgb"]:
            p, _ = predict_dense_clf(fit_dense_clf(X_tr_bge, tr_y, kind=ck, n_jobs=4, seed=42), X_te_bge)
            ds_out[f"bge_small_{ck}"] = {**evaluate_predictions(yt, p, rp), "accuracy": rd((p == yt).mean())}

        X_tr_mini, X_te_mini = cache.get(tr_t, MINILM_MODEL, verbose=False), cache.get(tt, MINILM_MODEL, verbose=False)
        p_m, _ = predict_dense_clf(fit_dense_clf(X_tr_mini, tr_y, kind="xgb", n_jobs=4, seed=42), X_te_mini)
        ds_out["minilm_xgb"] = {**evaluate_predictions(yt, p_m, rp), "accuracy": rd((p_m == yt).mean())}

        for mname, encs, ck in [
            ("mide_dual_bge_lr", (BGE_MODEL,), "lr"),
            ("mide_dual_multi_lr", (BGE_MODEL, MINILM_MODEL), "lr"),
        ]:
            mm = MIDEModel(
                cache=cache, encoders=encs, clf_kind=ck, mode="mide_dual", p_dropout=0.50,
                use_intent_features=True, inv_weight=0.50, calibrate=False, tune_threshold=False, n_jobs=4, seed=42,
            ).fit(tr_t, tr_y)
            pm, _ = mm.predict(tt, binary_pos=None)
            ds_out[mname] = {**evaluate_predictions(yt, pm, rp), "accuracy": rd((pm == yt).mean())}

        res["transfer_models"][ds_name] = ds_out
        print(f"  [{ds_name}] (train n={len(tr_df):,}):", flush=True)
        for k, v in ds_out.items():
            print(
                f"    {k:24s}: Macro-F1={v['macro_f1']:.4f} {v['macro_f1_ci']} "
                f"MCC={v['mcc']:.4f} Acc={v['accuracy']:.4f} per_cls={v['per_class_f1']}",
                flush=True,
            )

    repo_splits = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(tt, yt, rp))
    for ub_name in ["tfidf_svm", "bge_small_lr", "mide_dual_multi_lr"]:
        preds_ub = np.empty(len(yt), dtype=object)
        for fi, (tr, te) in enumerate(repo_splits):
            if ub_name == "tfidf_svm":
                p, _ = predict_tfidf_svm(fit_tfidf_svm(tt[tr], yt[tr]), tt[te])
            elif ub_name == "bge_small_lr":
                p, _ = predict_dense_clf(
                    fit_dense_clf(cache.get(tt[tr], BGE_MODEL, verbose=False), yt[tr], kind="lr", seed=42 + fi),
                    cache.get(tt[te], BGE_MODEL, verbose=False),
                )
            else:
                mm = MIDEModel(
                    cache=cache, encoders=(BGE_MODEL, MINILM_MODEL), clf_kind="lr", mode="mide_dual",
                    p_dropout=0.50, use_intent_features=True, inv_weight=0.50, calibrate=False, tune_threshold=False, n_jobs=4, seed=42 + fi,
                ).fit(tt[tr], yt[tr])
                p, _ = mm.predict(tt[te], binary_pos=None)
            preds_ub[te] = p
        ev = {**evaluate_predictions(yt, preds_ub, rp), "accuracy": rd((preds_ub == yt).mean())}
        res["within_ai_repo_cv_upper_bound"][ub_name] = ev
        print(f"  [within_ai_repo_cv] {ub_name:20s}: Macro-F1={ev['macro_f1']:.4f} {ev['macro_f1_ci']} MCC={ev['mcc']:.4f}", flush=True)
    return res


def build_ablation_dataframe(variants_dict: Dict[str, Dict], order: Sequence[str]) -> pd.DataFrame:
    rows = []
    for key in order:
        if key not in variants_dict:
            continue
        v = variants_dict[key]
        cfg = v["config"]
        s = v["sutoyo_grouped_originals"]
        ba = v["brahmi_transfer"]["ai"]
        bh = v["brahmi_transfer"]["human"]
        ad = v["aidev_transfer"]["by_group"]
        rows.append(
            {
                "variant": v["name"],
                "family": cfg["family"],
                "encoders": "+".join(cfg["encoders"]) if cfg["encoders"] else "tfidf",
                "clf_kind": cfg["clf_kind"],
                "mode": cfg["mode"],
                "train_regime": cfg["train_regime"],
                "p_dropout": cfg["p_dropout"],
                "use_intent": cfg["use_intent_features"],
                "fusion": cfg["fusion"] or "none",
                "calibrated": cfg["calibrate"],
                "threshold": cfg["full_fit_threshold"],
                "sut_macro_f1": s["macro_f1"],
                "sut_macro_f1_lo": s["macro_f1_ci"][0],
                "sut_macro_f1_hi": s["macro_f1_ci"][1],
                "sut_mcc": s["mcc"],
                "sut_pr_auc": s["pr_auc"],
                "sut_satd_f1": s["satd_f1"],
                "sut_satd_prec": s["satd_precision"],
                "sut_satd_rec": s["satd_recall"],
                "sut_fpr": s["fpr"],
                "sut_ori_nomark_rec": s["ori_satd_without_marker_recall"],
                "sut_ori_stripped_rec": s["ori_satd_counterfactual_stripped_recall"],
                "brahmi_ai_rec": ba["recall_overall"],
                "brahmi_ai_with_mark_rec": ba["recall_with_marker"],
                "brahmi_ai_no_mark_rec": ba["recall_without_marker"],
                "brahmi_ai_stripped_rec": ba["recall_marker_stripped"],
                "brahmi_ai_mark_drop": ba["marker_dependence_drop"],
                "brahmi_hu_rec": bh["recall_overall"],
                "brahmi_hu_no_mark_rec": bh["recall_without_marker"],
                "brahmi_hu_stripped_rec": bh["recall_marker_stripped"],
                "aidev_ai_exp_rec": ad["ai_explicit"]["recall"],
                "aidev_ai_imp_rec": ad["ai_implicit"]["recall"],
                "aidev_hu_exp_rec": ad["human_explicit"]["recall"],
                "aidev_hu_imp_rec": ad["human_implicit"]["recall"],
                "aidev_ai_overall_rec": ad["ai_overall"]["recall"],
                "aidev_ai_exp_stripped_rec": ad["ai_explicit_counterfactual_stripped"]["recall"],
            }
        )
    return pd.DataFrame(rows)


def build_specs() -> List[Dict]:
    specs: List[Dict] = []
    for reg in ["originals", "with_aug"]:
        for p in [0.0, 1.0]:
            specs.append({
                "name": f"tfidf_svm_{reg[:3]}_p{p:.2f}",
                "family": "tfidf_svm", "encoders": (), "clf_kind": "svm", "mode": "dropout",
                "train_regime": reg, "p_dropout": p,
            })
    for reg in ["originals", "with_aug"]:
        for p in [0.0, 0.25, 0.50, 0.75, 1.0]:
            specs.append({
                "name": f"bge_lr_{reg[:3]}_p{p:.2f}",
                "family": "bge_dropout_lr", "encoders": (BGE_MODEL,), "clf_kind": "lr", "mode": "dropout",
                "train_regime": reg, "p_dropout": p, "use_intent_features": False, "calibrate": False, "tune_threshold": False,
            })
            specs.append({
                "name": f"bge_xgb_{reg[:3]}_p{p:.2f}",
                "family": "bge_dropout_xgb", "encoders": (BGE_MODEL,), "clf_kind": "xgb", "mode": "dropout",
                "train_regime": reg, "p_dropout": p, "use_intent_features": False, "calibrate": False, "tune_threshold": False,
            })
    for reg in ["originals", "with_aug"]:
        for p in [0.0, 0.50, 1.0]:
            specs.append({
                "name": f"minilm_xgb_{reg[:3]}_p{p:.2f}",
                "family": "minilm_dropout_xgb", "encoders": (MINILM_MODEL,), "clf_kind": "xgb", "mode": "dropout",
                "train_regime": reg, "p_dropout": p, "use_intent_features": False, "calibrate": False, "tune_threshold": False,
            })
    specs.extend([
        {
            "name": "mide_dualview_bge_lr", "family": "mide_ablation", "encoders": (BGE_MODEL,),
            "clf_kind": "lr", "mode": "dual_view_train", "train_regime": "originals", "p_dropout": 0.50,
            "use_intent_features": False, "calibrate": False, "tune_threshold": False,
        },
        {
            "name": "mide_dualview_intent_bge_lr", "family": "mide_ablation", "encoders": (BGE_MODEL,),
            "clf_kind": "lr", "mode": "dual_view_train", "train_regime": "originals", "p_dropout": 0.50,
            "use_intent_features": True, "calibrate": False, "tune_threshold": False,
        },
        {
            "name": "mide_dual_weighted_bge_lr", "family": "mide_dual", "encoders": (BGE_MODEL,),
            "clf_kind": "lr", "mode": "mide_dual", "train_regime": "originals", "p_dropout": 0.50,
            "use_intent_features": True, "fusion": "weighted", "inv_weight": 0.60,
            "calibrate": True, "tune_threshold": True, "max_fpr": 0.04,
        },
        {
            "name": "mide_dual_max_bge_lr", "family": "mide_dual", "encoders": (BGE_MODEL,),
            "clf_kind": "lr", "mode": "mide_dual", "train_regime": "originals", "p_dropout": 0.50,
            "use_intent_features": True, "fusion": "max",
            "calibrate": True, "tune_threshold": True, "max_fpr": 0.04,
        },
        {
            "name": "mide_dual_noisyor_bge_lr", "family": "mide_dual", "encoders": (BGE_MODEL,),
            "clf_kind": "lr", "mode": "mide_dual", "train_regime": "originals", "p_dropout": 0.50,
            "use_intent_features": True, "fusion": "noisy_or",
            "calibrate": True, "tune_threshold": True, "max_fpr": 0.04,
        },
        {
            "name": "mide_dual_noisyor_bge_xgb", "family": "mide_dual", "encoders": (BGE_MODEL,),
            "clf_kind": "xgb", "mode": "mide_dual", "train_regime": "originals", "p_dropout": 0.50,
            "use_intent_features": True, "fusion": "noisy_or",
            "calibrate": True, "tune_threshold": True, "max_fpr": 0.04,
        },
        {
            "name": "mide_dual_noisyor_multi_lr", "family": "mide_dual", "encoders": (BGE_MODEL, MINILM_MODEL),
            "clf_kind": "lr", "mode": "mide_dual", "train_regime": "originals", "p_dropout": 0.50,
            "use_intent_features": True, "fusion": "noisy_or",
            "calibrate": True, "tune_threshold": True, "max_fpr": 0.04,
        },
        {
            "name": "mide_dual_noisyor_multi_xgb", "family": "mide_dual", "encoders": (BGE_MODEL, MINILM_MODEL),
            "clf_kind": "xgb", "mode": "mide_dual", "train_regime": "originals", "p_dropout": 0.50,
            "use_intent_features": True, "fusion": "noisy_or",
            "calibrate": True, "tune_threshold": True, "max_fpr": 0.04,
        },
        {
            "name": "mide_dual_noisyor_multi_hybrid", "family": "mide_dual", "encoders": (BGE_MODEL, MINILM_MODEL),
            "clf_kind": "hybrid", "mode": "mide_dual", "train_regime": "originals", "p_dropout": 0.50,
            "use_intent_features": True, "fusion": "noisy_or",
            "calibrate": True, "tune_threshold": True, "max_fpr": 0.04,
        },
        {
            "name": "mide_dual_noisyor_multi_hybrid_aug", "family": "mide_dual", "encoders": (BGE_MODEL, MINILM_MODEL),
            "clf_kind": "hybrid", "mode": "mide_dual", "train_regime": "with_aug", "p_dropout": 0.50,
            "use_intent_features": True, "fusion": "noisy_or",
            "calibrate": True, "tune_threshold": True, "max_fpr": 0.04,
        },
        {
            "name": "mide_dual_balanced_bge_lr", "family": "mide_dual_balanced", "encoders": (BGE_MODEL,),
            "clf_kind": "lr", "mode": "mide_dual", "train_regime": "originals", "p_dropout": 0.50,
            "use_intent_features": True, "fusion": "noisy_or",
            "calibrate": False, "tune_threshold": False, "threshold": 0.50,
        },
        {
            "name": "mide_dual_balanced_multi_lr", "family": "mide_dual_balanced", "encoders": (BGE_MODEL, MINILM_MODEL),
            "clf_kind": "lr", "mode": "mide_dual", "train_regime": "originals", "p_dropout": 0.50,
            "use_intent_features": True, "fusion": "noisy_or",
            "calibrate": False, "tune_threshold": False, "threshold": 0.50,
        },
        # (g) Neyman-Pearson FPR-Calibrated Pure-Neural MIDE-Dual (f_full p=0.0 OR f_inv p=1.0 + 16 intent)
        {
            "name": "mide_np_dense_bge_fpr05", "family": "mide_np_dense", "encoders": (BGE_MODEL,),
            "clf_kind": "lr", "mode": "mide_dual", "train_regime": "originals", "p_dropout": 0.0,
            "use_intent_features": True, "intent_scale": 0.50, "fusion": "noisy_or",
            "calibrate": True, "tune_threshold": True, "calibration_mode": "fpr_budget",
            "target_fpr_full": 0.020, "target_fpr_inv": 0.045,
        },
        {
            "name": "mide_np_dense_tri_fpr03", "family": "mide_np_dense", "encoders": (BGE_MODEL, MINILM_MODEL, JINA_SMALL_MODEL),
            "clf_kind": "lr", "mode": "mide_dual", "train_regime": "originals", "p_dropout": 0.0,
            "use_intent_features": True, "intent_scale": 0.50, "fusion": "noisy_or",
            "calibrate": True, "tune_threshold": True, "calibration_mode": "fpr_budget",
            "target_fpr_full": 0.015, "target_fpr_inv": 0.025,
        },
        {
            "name": "mide_np_dense_tri_fpr05", "family": "mide_np_dense", "encoders": (BGE_MODEL, MINILM_MODEL, JINA_SMALL_MODEL),
            "clf_kind": "lr", "mode": "mide_dual", "train_regime": "originals", "p_dropout": 0.0,
            "use_intent_features": True, "intent_scale": 0.50, "fusion": "noisy_or",
            "calibrate": True, "tune_threshold": True, "calibration_mode": "fpr_budget",
            "target_fpr_full": 0.020, "target_fpr_inv": 0.045,
        },
        {
            "name": "mide_np_dense_tri_fpr08", "family": "mide_np_dense", "encoders": (BGE_MODEL, MINILM_MODEL, JINA_SMALL_MODEL),
            "clf_kind": "lr", "mode": "mide_dual", "train_regime": "originals", "p_dropout": 0.0,
            "use_intent_features": True, "intent_scale": 0.50, "fusion": "noisy_or",
            "calibrate": True, "tune_threshold": True, "calibration_mode": "fpr_budget",
            "target_fpr_full": 0.025, "target_fpr_inv": 0.075,
        },
        # (h) Neyman-Pearson FPR-Calibrated Lexical-Neural MIDE-Dual (TF-IDF SVM explicit OR strictly marker-blind Neural+Intent)
        {
            "name": "mide_lex_bge_strict", "family": "mide_np_lex", "encoders": (BGE_MODEL,),
            "clf_kind": "lr", "mode": "mide_lex_dual", "train_regime": "originals", "p_dropout": 0.0,
            "use_intent_features": True, "intent_scale": 0.50, "fusion": "noisy_or",
            "calibrate": True, "tune_threshold": True, "calibration_mode": "fpr_budget",
            "target_fpr_full": 0.015, "target_fpr_inv": 0.025,
        },
        {
            "name": "mide_lex_bge_balanced", "family": "mide_np_lex", "encoders": (BGE_MODEL,),
            "clf_kind": "lr", "mode": "mide_lex_dual", "train_regime": "originals", "p_dropout": 0.0,
            "use_intent_features": True, "intent_scale": 0.50, "fusion": "noisy_or",
            "calibrate": True, "tune_threshold": True, "calibration_mode": "fpr_budget",
            "target_fpr_full": 0.015, "target_fpr_inv": 0.045,
        },
        {
            "name": "mide_lex_bge_recall", "family": "mide_np_lex", "encoders": (BGE_MODEL,),
            "clf_kind": "lr", "mode": "mide_lex_dual", "train_regime": "originals", "p_dropout": 0.0,
            "use_intent_features": True, "intent_scale": 0.50, "fusion": "noisy_or",
            "calibrate": True, "tune_threshold": True, "calibration_mode": "fpr_budget",
            "target_fpr_full": 0.015, "target_fpr_inv": 0.085,
        },
        {
            "name": "mide_lex_tri_strict", "family": "mide_np_lex", "encoders": (BGE_MODEL, MINILM_MODEL, JINA_SMALL_MODEL),
            "clf_kind": "lr", "mode": "mide_lex_dual", "train_regime": "originals", "p_dropout": 0.0,
            "use_intent_features": True, "intent_scale": 0.50, "fusion": "noisy_or",
            "calibrate": True, "tune_threshold": True, "calibration_mode": "fpr_budget",
            "target_fpr_full": 0.015, "target_fpr_inv": 0.025,
        },
        {
            "name": "mide_lex_tri_balanced", "family": "mide_np_lex", "encoders": (BGE_MODEL, MINILM_MODEL, JINA_SMALL_MODEL),
            "clf_kind": "lr", "mode": "mide_lex_dual", "train_regime": "originals", "p_dropout": 0.0,
            "use_intent_features": True, "intent_scale": 0.50, "fusion": "noisy_or",
            "calibrate": True, "tune_threshold": True, "calibration_mode": "fpr_budget",
            "target_fpr_full": 0.015, "target_fpr_inv": 0.045,
        },
        {
            "name": "mide_lex_tri_recall", "family": "mide_np_lex", "encoders": (BGE_MODEL, MINILM_MODEL, JINA_SMALL_MODEL),
            "clf_kind": "lr", "mode": "mide_lex_dual", "train_regime": "originals", "p_dropout": 0.0,
            "use_intent_features": True, "intent_scale": 0.50, "fusion": "noisy_or",
            "calibrate": True, "tune_threshold": True, "calibration_mode": "fpr_budget",
            "target_fpr_full": 0.015, "target_fpr_inv": 0.085,
        },
        {
            "name": "mide_lex_tri_balanced_aug", "family": "mide_np_lex", "encoders": (BGE_MODEL, MINILM_MODEL, JINA_SMALL_MODEL),
            "clf_kind": "lr", "mode": "mide_lex_dual", "train_regime": "with_aug", "p_dropout": 0.0,
            "use_intent_features": True, "intent_scale": 0.50, "fusion": "noisy_or",
            "calibrate": True, "tune_threshold": True, "calibration_mode": "fpr_budget",
            "target_fpr_full": 0.015, "target_fpr_inv": 0.045,
        },
    ])
    return specs


def save_json(payload: Dict, path: Path) -> None:
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    tmp.replace(path)


def save_preds_ckpt(preds_map: Dict[str, Dict[str, np.ndarray]]) -> None:
    flat = {}
    for vname, d in preds_map.items():
        for k, arr in d.items():
            flat[f"{vname}__{k}"] = np.asarray(arr, dtype=bool)
    tmp = PREDS_CKPT_PATH.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **flat)
    tmp.replace(PREDS_CKPT_PATH)


def load_preds_ckpt() -> Dict[str, Dict[str, np.ndarray]]:
    out: Dict[str, Dict[str, np.ndarray]] = {}
    if not PREDS_CKPT_PATH.exists():
        return out
    data = np.load(PREDS_CKPT_PATH)
    for flat_k in data.files:
        vname, k = flat_k.split("__", 1)
        out.setdefault(vname, {})[k] = data[flat_k]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="MIDE & Counterfactual Marker-Dropout Pipeline")
    parser.add_argument("--stage", choices=["embed", "ablation", "finalize", "all"], default="all")
    parser.add_argument("--families", nargs="*", default=None, help="Optional filter of spec families for ablation stage")
    parser.add_argument("--variants", nargs="*", default=None, help="Optional filter of specific variant names")
    parser.add_argument("--force", action="store_true", help="Recompute already-checkpointed variants")
    args = parser.parse_args()

    t_start = time.time()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path = RESULTS_DIR / "pipeline_results.json"
    csv_path = RESULTS_DIR / "ablation_table.csv"

    cache = EmbeddingCache(threads=4, max_chars=750)
    print("[06] Loading Sutoyo code_comments, Brahmi MSR 2026, and AIDev SATD...", flush=True)
    df_sut, meta_sut = load_sutoyo("code_comments")
    y_sut = np.where(df_sut["y"].values == "Not", "Not", "SATD")
    grp_splits = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(df_sut["t"], y_sut, df_sut["fam"]))

    brahmi_ai_raw, brahmi_hu_raw, brahmi_ty = load_brahmi()
    brahmi_ai = brahmi_ai_raw.drop_duplicates("t").reset_index(drop=True)
    brahmi_hu = brahmi_hu_raw.drop_duplicates("t").reset_index(drop=True)
    aidev_df = load_aidev_satd()

    all_unique = list(
        set(
            df_sut["t"].tolist()
            + df_sut["t_stripped"].tolist()
            + brahmi_ai["t"].tolist()
            + brahmi_ai["t_stripped"].tolist()
            + brahmi_hu["t"].tolist()
            + brahmi_hu["t_stripped"].tolist()
            + brahmi_ty["t"].tolist()
            + brahmi_ty["t_stripped"].tolist()
            + aidev_df["t"].tolist()
            + aidev_df["t_stripped"].tolist()
        )
    )
    if args.stage in ("embed", "all"):
        print(f"[06] Ensuring embeddings cached for {len(all_unique):,} unique original+stripped texts...", flush=True)
        cache.get(all_unique, BGE_MODEL, batch_size=256, verbose=True)
        cache.get(all_unique, MINILM_MODEL, batch_size=64, verbose=True)
        cache.get(all_unique, JINA_SMALL_MODEL, batch_size=128, verbose=True)
        if args.stage == "embed":
            print(f"[06] Embedding stage complete in {time.time() - t_start:.1f}s.", flush=True)
            return

    if json_path.exists():
        with open(json_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
    else:
        payload = {
            "metadata": {
                "script": "scripts/06_marker_invariant_pipeline.py",
                "mark_regex": MARK_RX.pattern,
                "intent_feature_names": INTENT_FEATURE_NAMES,
                "implicit_archetypes": {k: v.pattern for k, v in IMPLICIT_ARCHETYPES.items()},
                "encoders": {"bge_small": BGE_MODEL, "minilm": MINILM_MODEL, "jina_small": JINA_SMALL_MODEL},
            },
            "dataset_summary": {
                "sutoyo_code_comments": meta_sut,
                "brahmi_ai_dedup_n": int(len(brahmi_ai)),
                "brahmi_ai_without_marker_n": int((~brahmi_ai["has_marker"]).sum()),
                "brahmi_human_dedup_n": int(len(brahmi_hu)),
                "brahmi_human_without_marker_n": int((~brahmi_hu["has_marker"]).sum()),
                "aidev_counts": {
                    "total": int(len(aidev_df)),
                    "ai_explicit": int(((aidev_df["author_type"] == "ai") & (aidev_df["kind"] == "explicit")).sum()),
                    "ai_implicit": int(((aidev_df["author_type"] == "ai") & (aidev_df["kind"] == "implicit")).sum()),
                    "human_explicit": int(((aidev_df["author_type"] == "human") & (aidev_df["kind"] == "explicit")).sum()),
                    "human_implicit": int(((aidev_df["author_type"] == "human") & (aidev_df["kind"] == "implicit")).sum()),
                },
            },
            "identification_ablation": {},
            "mcnemar_tests": {},
            "brahmi_4class_categorization_transfer": {},
        }
    payload["metadata"]["encoders"] = {"bge_small": BGE_MODEL, "minilm": MINILM_MODEL, "jina_small": JINA_SMALL_MODEL}

    specs = build_specs()
    spec_order = [s["name"] for s in specs]
    preds_map = load_preds_ckpt()

    if args.stage in ("ablation", "all"):
        run_specs = [
            s for s in specs
            if (args.families is None or s["family"] in args.families)
            and (args.variants is None or s["name"] in args.variants)
        ]
        print(f"\n{'=' * 72}\n[06] Running {len(run_specs)} Identification & MIDE Ablation Variants\n{'=' * 72}", flush=True)
        for spec in run_specs:
            sname = spec["name"]
            if not args.force and sname in payload["identification_ablation"] and sname in preds_map:
                v = payload["identification_ablation"][sname]
                print(
                    f"  {sname:36s} | [CACHED] Sut F1={v['sutoyo_grouped_originals']['macro_f1']:.4f} "
                    f"BrAI_noM={v['brahmi_transfer']['ai']['recall_without_marker']:.3f} "
                    f"AIDev_AI_imp={v['aidev_transfer']['by_group']['ai_implicit']['recall']:.3f}",
                    flush=True,
                )
                continue
            v_res, p_store, _ = evaluate_variant(spec, df_sut, y_sut, grp_splits, brahmi_ai, brahmi_hu, aidev_df, cache)
            payload["identification_ablation"][sname] = v_res
            preds_map[sname] = p_store
            save_json(payload, json_path)
            save_preds_ckpt(preds_map)
        ab_df = build_ablation_dataframe(payload["identification_ablation"], spec_order)
        ab_df.to_csv(csv_path, index=False)
        if args.stage == "ablation":
            print(f"[06] Ablation stage checkpointed ({len(ab_df)} rows) in {time.time() - t_start:.1f}s.", flush=True)
            return

    if args.stage in ("finalize", "all"):
        # Select best precision-calibrated MIDE model (strictly controlled human FPR <= 0.07)
        cal_cands = [
            v for v in payload["identification_ablation"].values()
            if v["config"]["family"] in ("mide_dual", "mide_np_dense", "mide_np_lex")
            and v["sutoyo_grouped_originals"]["fpr"] <= 0.07
        ]
        best_mide_res = max(
            cal_cands,
            key=lambda v: (
                0.45 * v["sutoyo_grouped_originals"]["macro_f1"]
                + 0.35 * v["aidev_transfer"]["by_group"]["ai_implicit"]["recall"]
                + 0.20 * v["brahmi_transfer"]["ai"]["recall_without_marker"]
            ),
        )
        best_mide_name = best_mide_res["name"]
        print(f"\n[06] Selected Best Precision-Calibrated MIDE Model: {best_mide_name}", flush=True)

        # McNemar's tests
        print(f"\n{'=' * 72}\n[06] Running Paired McNemar's Tests\n{'=' * 72}", flush=True)
        mcnemar_results: Dict = {}
        mide_to_test = list(
            dict.fromkeys([
                best_mide_name,
                "mide_lex_bge_strict",
                "mide_lex_bge_balanced",
                "mide_lex_bge_recall",
                "mide_lex_tri_strict",
                "mide_lex_tri_balanced",
                "mide_lex_tri_recall",
                "mide_np_dense_bge_fpr05",
                "mide_np_dense_tri_fpr05",
                "mide_dual_noisyor_bge_lr",
                "mide_dualview_intent_bge_lr",
            ])
        )
        baselines = ["tfidf_svm_ori_p0.00", "bge_lr_ori_p0.00", "bge_xgb_ori_p0.00", "minilm_xgb_ori_p0.00"]
        bench_keys = [
            "brahmi_ai_nomark_hit", "brahmi_ai_strip_hit", "aidev_ai_imp_hit",
            "aidev_hu_imp_hit", "sut_ori_correct", "sut_ori_satd_hit", "sut_ori_satd_nomark_hit",
        ]
        for m_name in mide_to_test:
            if m_name not in preds_map:
                continue
            mcnemar_results[m_name] = {}
            for b_name in baselines:
                if b_name not in preds_map:
                    continue
                ck = f"vs_{b_name}"
                mcnemar_results[m_name][ck] = {bk: mcnemar_test(preds_map[b_name][bk], preds_map[m_name][bk]) for bk in bench_keys}
                print(
                    f"  {m_name:32s} vs {b_name:20s}: "
                    f"BrAI_noM {mcnemar_results[m_name][ck]['brahmi_ai_nomark_hit']['delta']:+.4f} (p={mcnemar_results[m_name][ck]['brahmi_ai_nomark_hit']['exact_p']}), "
                    f"AIDev_AI_imp {mcnemar_results[m_name][ck]['aidev_ai_imp_hit']['delta']:+.4f} (p={mcnemar_results[m_name][ck]['aidev_ai_imp_hit']['exact_p']}), "
                    f"Sut_acc {mcnemar_results[m_name][ck]['sut_ori_correct']['delta']:+.4f} (p={mcnemar_results[m_name][ck]['sut_ori_correct']['exact_p']})",
                    flush=True,
                )
        payload["mcnemar_tests"] = mcnemar_results

        # Benchmark 4: Brahmi 4-class categorization transfer
        payload["brahmi_4class_categorization_transfer"] = run_brahmi_4class_transfer(df_sut, brahmi_ty, cache)

        # Fit & export best MIDE artifact + AIDev feature parquet for Diff-Context Fusion
        best_spec = next(s for s in specs if s["name"] == best_mide_name)
        ori_mask = df_sut["ori"].values
        full_idx = np.where(ori_mask)[0] if best_spec["train_regime"] == "originals" else np.arange(len(df_sut))
        best_model = MIDEModel(
            cache=cache,
            encoders=best_spec["encoders"],
            clf_kind=best_spec["clf_kind"],
            mode=best_spec["mode"],
            p_dropout=best_spec["p_dropout"],
            use_intent_features=best_spec.get("use_intent_features", True),
            intent_scale=best_spec.get("intent_scale", 0.50),
            fusion=best_spec.get("fusion", "noisy_or"),
            inv_weight=best_spec.get("inv_weight", 0.60),
            calibrate=best_spec.get("calibrate", True),
            tune_threshold=best_spec.get("tune_threshold", True),
            calibration_mode=best_spec.get("calibration_mode", "macro_f1"),
            target_fpr_full=best_spec.get("target_fpr_full", 0.015),
            target_fpr_inv=best_spec.get("target_fpr_inv", 0.045),
            max_fpr=best_spec.get("max_fpr", 0.04),
            threshold=best_spec.get("threshold", 0.50),
            n_jobs=4,
            seed=42,
        ).fit(df_sut["t"].values[full_idx], y_sut[full_idx], groups=df_sut["fam"].values[full_idx], ori_mask=ori_mask[full_idx], binary_pos="SATD")

        saved_art = save_mide_artifact(
            best_model,
            path=DEFAULT_MIDE_ARTIFACT,
            metadata={
                "variant_name": best_mide_name,
                "sutoyo_macro_f1": best_mide_res["sutoyo_grouped_originals"]["macro_f1"],
                "sutoyo_fpr": best_mide_res["sutoyo_grouped_originals"]["fpr"],
                "brahmi_ai_no_mark_recall": best_mide_res["brahmi_transfer"]["ai"]["recall_without_marker"],
                "aidev_ai_implicit_recall": best_mide_res["aidev_transfer"]["by_group"]["ai_implicit"]["recall"],
            },
        )
        aidev_feats = extract_mide_features_for_df(aidev_df, text_col="text", model=best_model, cache=cache)
        aidev_export = pd.concat(
            [aidev_df[["author_type", "agent", "kind", "repo", "language", "pr_merged", "commit_url", "pr_url"]], aidev_feats],
            axis=1,
        )
        aidev_feat_path = ROOT / "data" / "processed" / "aidev_mide_features.parquet"
        aidev_export.to_parquet(aidev_feat_path, index=False)

        payload["metadata"]["best_mide_variant"] = best_mide_name
        payload["metadata"]["saved_mide_artifact"] = str(saved_art)
        payload["metadata"]["saved_aidev_features_parquet"] = str(aidev_feat_path)
        payload["metadata"]["finalize_runtime_sec"] = rd(time.time() - t_start, 2)

        ab_df = build_ablation_dataframe(payload["identification_ablation"], spec_order)
        ab_df.to_csv(csv_path, index=False)
        save_json(payload, json_path)
        print(f"\n[06] Saved {csv_path} ({len(ab_df)} rows), {json_path}, {saved_art}, and {aidev_feat_path}!", flush=True)


if __name__ == "__main__":
    main()
