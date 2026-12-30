"""Deliverable 1: Paraphrase-Family Leakage Audit across all 4 Sutoyo SATD artifacts.

Reconstructs paraphrase families cleanly for:
  - code_comments
  - issues
  - commit-messages
  - pull-requests

Evaluates Identification (SATD vs Not-SATD) and Categorization (C/D, DOC, REQ, TES)
across 5-fold CV under four split regimes:
  (a) random_all                (standard leaked paper split)
  (b) random_originals          (random split, evaluated on originals only)
  (c) grouped_originals         (StratifiedGroupKFold by family, trained with AugGPT)
  (d) grouped_originals_no_aug  (StratifiedGroupKFold by family, trained on originals ONLY)
Plus cross-project Leave-One-Project-Out (GroupKFold(10) by projectname) on code_comments.

Models across all 4 artifacts:
  - tfidf_svm      (word 1-2 + char_wb 3-5 TF-IDF + LinearSVC(C=0.5, balanced))
  - bge_small_lr   (BAAI/bge-small-en-v1.5 + LogisticRegression(C=1.0, balanced))
  - bge_small_xgb  (BAAI/bge-small-en-v1.5 + XGBClassifier(hist, 200 trees, depth 6))
  - minilm_xgb     (sentence-transformers/all-MiniLM-L6-v2 + XGBClassifier)
Plus on code_comments:
  - jina_small_xgb (jinaai/jina-embeddings-v2-small-en + XGBClassifier)

Outputs: results/leakage_audit.json (incrementally checkpointed per artifact/task/model)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold, StratifiedKFold

warnings.filterwarnings("ignore")

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from satd_common import (
    ARTIFACTS,
    RESULTS_DIR,
    EmbeddingCache,
    evaluate_predictions,
    fit_dense_clf,
    fit_tfidf_svm,
    load_sutoyo,
    predict_dense_clf,
    predict_tfidf_svm,
    rd,
)

ENCODER_CONFIG = {
    "bge_small": ("BAAI/bge-small-en-v1.5", 256),
    "minilm": ("sentence-transformers/all-MiniLM-L6-v2", 64),
    "jina_small": ("jinaai/jina-embeddings-v2-small-en", 128),
}


def compute_leakage_stats(
    df: pd.DataFrame,
    y: np.ndarray,
    rand_splits: List[Tuple[np.ndarray, np.ndarray]],
    grp_splits: List[Tuple[np.ndarray, np.ndarray]],
) -> Dict:
    """Measure % of test rows whose paraphrase family appears in the train fold."""
    fams = df["fam"].values
    ori = df["ori"].values
    is_satd = y != "Not"

    all_pcts, satd_pcts, ori_satd_pcts = [], [], []
    for tr, te in rand_splits:
        tr_fams = set(fams[tr].tolist())
        leaked = np.array([f in tr_fams for f in fams[te]], dtype=bool)
        all_pcts.append(100.0 * leaked.mean())
        if is_satd[te].any():
            satd_pcts.append(100.0 * leaked[is_satd[te]].mean())
        ori_satd_mask = is_satd[te] & ori[te]
        if ori_satd_mask.any():
            ori_satd_pcts.append(100.0 * leaked[ori_satd_mask].mean())

    grp_leak_max = 0
    for tr, te in grp_splits:
        grp_leak_max = max(grp_leak_max, len(set(fams[tr].tolist()) & set(fams[te].tolist())))
    assert grp_leak_max == 0, f"Grouped split leaked {grp_leak_max} families!"

    return {
        "random_test_rows_with_sibling_in_train_pct": rd(float(np.mean(all_pcts))),
        "random_test_satd_rows_with_sibling_in_train_pct": rd(float(np.mean(satd_pcts))),
        "random_test_ori_satd_rows_with_sibling_in_train_pct": rd(float(np.mean(ori_satd_pcts))),
        "random_fold0_test_rows_with_sibling_pct": rd(all_pcts[0]),
        "random_fold0_satd_rows_with_sibling_pct": rd(satd_pcts[0]),
        "grouped_family_overlap_count": 0,
    }


def _tfidf_fold_worker(tr_texts, tr_y, te_texts, binary_pos):
    model = fit_tfidf_svm(tr_texts, tr_y)
    return predict_tfidf_svm(model, te_texts, binary_pos=binary_pos)


def run_oof_tfidf(
    texts: np.ndarray,
    y: np.ndarray,
    splits: List[Tuple[np.ndarray, np.ndarray]],
    binary_pos: Optional[str],
    train_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    jobs = []
    for tr, te in splits:
        tr_use = tr[train_mask[tr]] if train_mask is not None else tr
        jobs.append((tr_use, te))

    fold_outputs = Parallel(n_jobs=4, prefer="processes")(
        delayed(_tfidf_fold_worker)(texts[tr_use], y[tr_use], texts[te], binary_pos)
        for tr_use, te in jobs
    )

    preds = np.empty(len(y), dtype=object)
    scores = np.zeros(len(y), dtype=np.float64) if binary_pos is not None else None
    for (_, te), (p, s) in zip(jobs, fold_outputs):
        preds[te] = p
        if scores is not None and s is not None:
            scores[te] = s
    return preds, scores


def _dense_fold_worker(X_tr, y_tr, X_te, clf_kind, binary_pos, seed):
    model = fit_dense_clf(X_tr, y_tr, kind=clf_kind, n_jobs=1, seed=seed)
    return predict_dense_clf(model, X_te, binary_pos=binary_pos)


def run_oof_dense(
    X: np.ndarray,
    y: np.ndarray,
    splits: List[Tuple[np.ndarray, np.ndarray]],
    clf_kind: str,
    binary_pos: Optional[str],
    train_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    jobs = []
    for fold_idx, (tr, te) in enumerate(splits):
        tr_use = tr[train_mask[tr]] if train_mask is not None else tr
        jobs.append((tr_use, te, 42 + fold_idx))

    fold_outputs = Parallel(n_jobs=4, prefer="threads" if clf_kind == "xgb" else "processes")(
        delayed(_dense_fold_worker)(X[tr_use], y[tr_use], X[te], clf_kind, binary_pos, seed)
        for tr_use, te, seed in jobs
    )

    preds = np.empty(len(y), dtype=object)
    scores = np.zeros(len(y), dtype=np.float64) if binary_pos is not None else None
    for (_, te, _), (p, s) in zip(jobs, fold_outputs):
        preds[te] = p
        if scores is not None and s is not None:
            scores[te] = s
    return preds, scores


def evaluate_model_across_regimes(
    df: pd.DataFrame,
    y: np.ndarray,
    rand_splits: List[Tuple[np.ndarray, np.ndarray]],
    grp_splits: List[Tuple[np.ndarray, np.ndarray]],
    proj_splits: Optional[List[Tuple[np.ndarray, np.ndarray]]],
    model_name: str,
    X_dense: Optional[np.ndarray],
    clf_kind: Optional[str],
    binary_pos: Optional[str],
) -> Dict:
    t0 = time.time()
    texts = df["t"].values
    ori = df["ori"].values
    fams = df["fam"].values

    def _oof(splits, train_mask=None):
        if model_name == "tfidf_svm":
            return run_oof_tfidf(texts, y, splits, binary_pos=binary_pos, train_mask=train_mask)
        assert X_dense is not None and clf_kind is not None
        return run_oof_dense(X_dense, y, splits, clf_kind=clf_kind, binary_pos=binary_pos, train_mask=train_mask)

    pr, sr = _oof(rand_splits)
    pg, sg = _oof(grp_splits)
    pn, sn = _oof(grp_splits, train_mask=ori)

    res = {
        "random_all": evaluate_predictions(y, pr, fams, y_score=sr, binary_pos=binary_pos),
        "random_originals": evaluate_predictions(
            y[ori], pr[ori], fams[ori], y_score=(sr[ori] if sr is not None else None), binary_pos=binary_pos
        ),
        "grouped_originals": evaluate_predictions(
            y[ori], pg[ori], fams[ori], y_score=(sg[ori] if sg is not None else None), binary_pos=binary_pos
        ),
        "grouped_originals_no_aug": evaluate_predictions(
            y[ori], pn[ori], fams[ori], y_score=(sn[ori] if sn is not None else None), binary_pos=binary_pos
        ),
    }

    if proj_splits is not None:
        pp, sp = _oof(proj_splits)
        res["cross_project_originals"] = evaluate_predictions(
            y[ori], pp[ori], fams[ori], y_score=(sp[ori] if sp is not None else None), binary_pos=binary_pos
        )

    res["deltas"] = {
        "leakage_inflation_macro_f1": rd(res["random_all"]["macro_f1"] - res["grouped_originals"]["macro_f1"]),
        "leakage_inflation_mcc": rd(res["random_all"]["mcc"] - res["grouped_originals"]["mcc"]),
        "leakage_inflation_ori_macro_f1": rd(
            res["random_originals"]["macro_f1"] - res["grouped_originals"]["macro_f1"]
        ),
        "auggpt_true_delta_macro_f1": rd(
            res["grouped_originals"]["macro_f1"] - res["grouped_originals_no_aug"]["macro_f1"]
        ),
        "auggpt_true_delta_mcc": rd(
            res["grouped_originals"]["mcc"] - res["grouped_originals_no_aug"]["mcc"]
        ),
    }
    res["runtime_sec"] = rd(time.time() - t0, 2)
    return res


def save_json(results: Dict, out_path: Path) -> None:
    tmp = out_path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    tmp.replace(out_path)


def audit_artifact(
    artifact: str,
    cache: EmbeddingCache,
    results: Dict,
    out_path: Path,
    tasks_to_run: List[str],
    models_filter: Optional[List[str]] = None,
    force: bool = False,
) -> None:
    print(f"\n{'=' * 72}\n[05_leakage_audit] Artifact: {artifact}\n{'=' * 72}", flush=True)
    df, meta = load_sutoyo(artifact)
    print(
        f"  rows={meta['rows']:,} | ori={meta['originals_count']:,} | aug={meta['augmented_count']:,} "
        f"({meta['augmented_pct']:.1f}%) | fams={meta['family_count']:,} | exact_dup={meta['exact_dup_pct']:.1f}%",
        flush=True,
    )

    art_entry = results["artifacts"].setdefault(artifact, {"dataset_stats": meta, "tasks": {}})
    art_entry["dataset_stats"] = meta

    model_specs: List[Tuple[str, Optional[str], Optional[str]]] = [
        ("tfidf_svm", None, None),
        ("bge_small_lr", "bge_small", "lr"),
        ("bge_small_xgb", "bge_small", "xgb"),
        ("minilm_xgb", "minilm", "xgb"),
    ]
    if artifact == "code_comments":
        model_specs.append(("jina_small_xgb", "jina_small", "xgb"))
    if models_filter:
        model_specs = [m for m in model_specs if m[0] in models_filter]

    # Pre-load only needed encoders for models not yet cached in results
    needed_encs = set()
    for task in tasks_to_run:
        existing_models = art_entry["tasks"].get(task, {}).get("models", {})
        for mlabel, ek, _ in model_specs:
            if ek is not None and (force or mlabel not in existing_models):
                needed_encs.add(ek)

    embs: Dict[str, np.ndarray] = {}
    texts_list = df["t"].tolist()
    for ek in sorted(needed_encs):
        mname, bs = ENCODER_CONFIG[ek]
        embs[ek] = cache.get(texts_list, mname, batch_size=bs, verbose=True)

    for task in tasks_to_run:
        if task == "identification":
            sub_idx = np.arange(len(df))
            sub = df
            y = np.where(sub["y"].values == "Not", "Not", "SATD")
            binary_pos = "SATD"
        else:
            satd_mask = (df["y"].values != "Not")
            sub_idx = np.where(satd_mask)[0]
            sub = df.iloc[sub_idx].reset_index(drop=True)
            y = sub["y"].values
            binary_pos = None

        rand_splits = list(StratifiedKFold(5, shuffle=True, random_state=42).split(sub["t"], y))
        grp_splits = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(sub["t"], y, sub["fam"]))
        proj_splits = None
        if artifact == "code_comments" and "projectname" in sub.columns:
            proj_splits = list(GroupKFold(int(sub["projectname"].nunique())).split(sub["t"], y, sub["projectname"]))

        leak_stats = compute_leakage_stats(sub, y, rand_splits, grp_splits)
        task_entry = art_entry["tasks"].setdefault(
            task,
            {
                "n_rows": int(len(sub)),
                "n_originals": int(sub["ori"].sum()),
                "n_families": int(sub["fam"].nunique()),
                "leakage_stats": leak_stats,
                "models": {},
            },
        )
        task_entry["leakage_stats"] = leak_stats

        print(
            f"\n  --- Task: {task} (n={len(sub):,}, ori={int(sub['ori'].sum()):,}) | "
            f"Random SATD sibling leak: {leak_stats['random_test_satd_rows_with_sibling_in_train_pct']:.1f}% ---",
            flush=True,
        )

        for mlabel, ek, clf_kind in model_specs:
            if not force and mlabel in task_entry["models"]:
                mres = task_entry["models"][mlabel]
                print(
                    f"    {mlabel:15s}: [CACHED] rand_all={mres['random_all']['macro_f1']:.4f} "
                    f"grp_ori={mres['grouped_originals']['macro_f1']:.4f}",
                    flush=True,
                )
                continue

            X_dense = embs[ek][sub_idx] if ek is not None else None
            mres = evaluate_model_across_regimes(
                df=sub,
                y=y,
                rand_splits=rand_splits,
                grp_splits=grp_splits,
                proj_splits=proj_splits,
                model_name=mlabel,
                X_dense=X_dense,
                clf_kind=clf_kind,
                binary_pos=binary_pos,
            )
            task_entry["models"][mlabel] = mres
            save_json(results, out_path)

            cp_str = (
                f" | cross_proj={mres['cross_project_originals']['macro_f1']:.4f}"
                if "cross_project_originals" in mres
                else ""
            )
            pr_str = (
                f" | PR-AUC(grp)={mres['grouped_originals']['pr_auc']:.4f}"
                if binary_pos is not None
                else ""
            )
            print(
                f"    {mlabel:15s}: rand_all={mres['random_all']['macro_f1']:.4f} "
                f"rand_ori={mres['random_originals']['macro_f1']:.4f} "
                f"grp_ori={mres['grouped_originals']['macro_f1']:.4f} "
                f"grp_no_aug={mres['grouped_originals_no_aug']['macro_f1']:.4f} "
                f"(infl={mres['deltas']['leakage_inflation_macro_f1']:+.4f}, "
                f"aug_d={mres['deltas']['auggpt_true_delta_macro_f1']:+.4f})"
                f"{cp_str}{pr_str} [{mres['runtime_sec']:.1f}s]",
                flush=True,
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Paraphrase-Family Leakage Audit across 4 Sutoyo artifacts")
    parser.add_argument("--artifacts", nargs="*", default=ARTIFACTS, help="Subset of Sutoyo artifacts to run")
    parser.add_argument("--tasks", nargs="*", default=["identification", "categorization"], help="Tasks to run")
    parser.add_argument("--models", nargs="*", default=None, help="Optional subset of model names")
    parser.add_argument("--force", action="store_true", help="Re-run even if already present in leakage_audit.json")
    parser.add_argument("--only-embed", action="store_true", help="Only populate embedding cache for selected artifacts")
    parser.add_argument("--encoders", nargs="*", default=None, help="Encoders for --only-embed")
    parser.add_argument("--max-chars", type=int, default=750, help="Max chars fed to ONNX tokenizer")
    args = parser.parse_args()

    t_start = time.time()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "leakage_audit.json"

    cache = EmbeddingCache(threads=4, max_chars=args.max_chars)
    if out_path.exists():
        with open(out_path, "r", encoding="utf-8") as f:
            results = json.load(f)
    else:
        results = {
            "metadata": {
                "script": "scripts/05_leakage_audit.py",
                "cv_folds": 5,
                "seed": 42,
                "bootstrap_resamples": 500,
                "encoders": {k: v[0] for k, v in ENCODER_CONFIG.items()},
                "cpu_encoder_benchmark_notes": {
                    "nomic-ai/nomic-embed-text-v1.5-Q": "Measured 44.6s per 500 sorted comments (~55 min for 37.4k code_comments on 4 CPU cores) — delegated to Kaggle T4 GPU notebook.",
                    "jinaai/jina-embeddings-v2-base-code": "Measured 20.1s per 500 sorted comments (~25 min for 37.4k code_comments on 4 CPU cores) — delegated to Kaggle T4 GPU notebook.",
                    "jinaai/jina-embeddings-v2-small-en": "Measured 7.3s per 1k sorted comments (~2.5 min for 37.4k code_comments) — evaluated as 3rd CPU transformer encoder on code_comments.",
                },
            },
            "artifacts": {},
        }

    for artifact in args.artifacts:
        if args.only_embed:
            df, _ = load_sutoyo(artifact)
            enc_keys = args.encoders or (["bge_small", "minilm"] + (["jina_small"] if artifact == "code_comments" else []))
            for ek in enc_keys:
                mname, bs = ENCODER_CONFIG[ek]
                cache.get(df["t"].tolist(), mname, batch_size=bs, verbose=True)
            continue
        audit_artifact(
            artifact=artifact,
            cache=cache,
            results=results,
            out_path=out_path,
            tasks_to_run=args.tasks,
            models_filter=args.models,
            force=args.force,
        )

    if not args.only_embed:
        results["metadata"]["last_run_sec"] = rd(time.time() - t_start, 2)
        save_json(results, out_path)
    print(f"\n[05_leakage_audit] DONE in {time.time() - t_start:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
