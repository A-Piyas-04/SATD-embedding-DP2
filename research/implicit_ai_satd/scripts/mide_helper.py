"""Reusable MIDE (Marker-Invariant Debt Extraction) Model & Diff-Context Fusion Helper.

Provides:
  - MIDEModel: supports:
      * "dropout": single-branch counterfactual marker-dropout (p in [0, 1]).
      * "dual_view_train": single-branch trained on original + marker-stripped views.
      * "mide_dual": pure-neural Dual-Branch Disjunction (f_full on unstripped or dropout text +
        f_inv strictly marker-blind on [emb(strip(x)), intent(strip(x))]).
      * "mide_lex_dual": Hybrid Lexical-Neural Dual-Branch Disjunction (TF-IDF LinearSVC f_full
        for ultra-precise explicit SATD + strictly marker-blind neural+intent f_inv for implicit SATD).
      * Supports both Macro-F1 Platt-calibrated fusion AND leak-free Neyman-Pearson group-OOF
        FPR-budget calibration (`calibration_mode="fpr_budget"`), guaranteeing controlled human
        Not-SATD false positive rates while maximizing zero-shot implicit AI SATD recall.
  - save_mide_artifact / load_mide_artifact: persist/reload the trained MIDE pipeline cleanly.
  - extract_mide_features_for_df: plug-and-play feature extractor for downstream
    Diff-Context Fusion scripts (combining MIDE comment channels + 16 marker-free intent features
    with AIDev PR/diff code-context features).
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from satd_common import (
    EMB_CACHE_DIR,
    INTENT_FEATURE_NAMES,
    EmbeddingCache,
    clean_text,
    compute_sample_weights,
    extract_lexical_intent_features,
    fit_tfidf_svm,
    has_explicit_marker,
    make_xgb,
    predict_tfidf_svm,
    strip_markers,
)

DEFAULT_MIDE_ARTIFACT = EMB_CACHE_DIR / "mide_best_model.joblib"


def _logit(p: np.ndarray) -> np.ndarray:
    p_clip = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(p_clip / (1.0 - p_clip))


class _PlattCalibrator:
    """1D sigmoid (Platt) probability calibrator fitted on out-of-fold scores/logits."""

    def __init__(self, input_is_prob: bool = True):
        self.input_is_prob = input_is_prob
        self.lr = LogisticRegression(C=1e4, max_iter=500)

    def fit(self, raw_vals: np.ndarray, y_bin: np.ndarray) -> "_PlattCalibrator":
        z = (_logit(raw_vals) if self.input_is_prob else np.asarray(raw_vals, dtype=np.float64)).reshape(-1, 1)
        self.lr.fit(z, y_bin)
        return self

    def transform(self, raw_vals: np.ndarray) -> np.ndarray:
        z = (_logit(raw_vals) if self.input_is_prob else np.asarray(raw_vals, dtype=np.float64)).reshape(-1, 1)
        return self.lr.predict_proba(z)[:, 1]


class MIDEModel:
    """Marker-Invariant Debt Extraction (MIDE) classifier."""

    def __init__(
        self,
        cache: Optional[EmbeddingCache] = None,
        encoders: Sequence[str] = ("BAAI/bge-small-en-v1.5",),
        clf_kind: str = "lr",
        mode: str = "mide_dual",
        p_dropout: float = 0.0,
        use_intent_features: bool = True,
        intent_scale: float = 0.50,
        fusion: str = "noisy_or",
        inv_weight: float = 0.60,
        calibrate: bool = True,
        tune_threshold: bool = True,
        calibration_mode: str = "fpr_budget",  # "macro_f1" or "fpr_budget"
        target_fpr_full: float = 0.015,
        target_fpr_inv: float = 0.045,
        max_fpr: Optional[float] = 0.04,
        threshold: float = 0.50,
        xgb_scale_pos_weight: Optional[float] = 1.0,
        n_jobs: int = 4,
        seed: int = 42,
    ):
        self.cache = cache
        self.encoders = tuple(encoders)
        self.clf_kind = clf_kind
        self.mode = mode
        self.p_dropout = float(p_dropout)
        self.use_intent_features = bool(use_intent_features)
        self.intent_scale = float(intent_scale)
        self.fusion = fusion
        self.inv_weight = float(inv_weight)
        self.calibrate = bool(calibrate)
        self.tune_threshold = bool(tune_threshold)
        self.calibration_mode = calibration_mode
        self.target_fpr_full = float(target_fpr_full)
        self.target_fpr_inv = float(target_fpr_inv)
        self.max_fpr = max_fpr
        self.threshold = float(threshold)
        self.xgb_scale_pos_weight = xgb_scale_pos_weight
        self.n_jobs = int(n_jobs)
        self.seed = int(seed)

        self.classes_: Optional[np.ndarray] = None
        self.pos_idx_: int = 1
        self.scaler_full_: Optional[StandardScaler] = None
        self.scaler_inv_: Optional[StandardScaler] = None
        self.branch_full_ = None
        self.branch_inv_: Optional[List] = None
        self.platt_full_: Optional[_PlattCalibrator] = None
        self.platt_inv_: Optional[_PlattCalibrator] = None
        self.calibrated_threshold_: float = float(threshold)
        self.tau_full_: float = 0.50
        self.tau_inv_: float = 0.50

    def _ensure_cache(self) -> EmbeddingCache:
        if self.cache is None:
            self.cache = EmbeddingCache(threads=self.n_jobs)
        return self.cache

    def _embed_concat(self, texts: Sequence[str]) -> np.ndarray:
        cache = self._ensure_cache()
        parts = [cache.get(texts, m, verbose=False) for m in self.encoders]
        return np.hstack(parts).astype(np.float32, copy=False)

    def _build_X(
        self,
        texts: Sequence[str],
        scaler: Optional[StandardScaler] = None,
        fit_scaler: bool = False,
    ) -> Tuple[np.ndarray, Optional[StandardScaler]]:
        X_emb = self._embed_concat(texts)
        if not self.use_intent_features:
            return X_emb, None
        X_int = extract_lexical_intent_features(texts)
        if fit_scaler:
            scaler = StandardScaler()
            X_int_s = (self.intent_scale * scaler.fit_transform(X_int)).astype(np.float32)
        else:
            assert scaler is not None
            X_int_s = (self.intent_scale * scaler.transform(X_int)).astype(np.float32)
        return np.hstack([X_emb, X_int_s]).astype(np.float32, copy=False), scaler

    def _apply_dropout(self, texts: Sequence[str], p: float, rng: np.random.Generator) -> List[str]:
        if p <= 0.0:
            return list(texts)
        if p >= 1.0:
            return [strip_markers(t) for t in texts]
        flags = rng.random(len(texts)) < p
        return [strip_markers(t) if d else t for t, d in zip(texts, flags)]

    def _make_estimators(self, n_classes: int, y_int: np.ndarray, seed: int) -> List:
        if self.clf_kind == "lr":
            return [LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=seed)]
        if self.clf_kind == "xgb":
            return [
                make_xgb(
                    n_classes,
                    y_int,
                    n_jobs=self.n_jobs,
                    seed=seed,
                    scale_pos_weight=self.xgb_scale_pos_weight,
                )
            ]
        if self.clf_kind == "hybrid":
            return [
                LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=seed),
                make_xgb(
                    n_classes,
                    y_int,
                    n_jobs=self.n_jobs,
                    seed=seed + 17,
                    scale_pos_weight=self.xgb_scale_pos_weight,
                ),
            ]
        raise ValueError(f"Unsupported clf_kind: {self.clf_kind}")

    def _fit_raw_branch(self, X: np.ndarray, y_int: np.ndarray, n_classes: int, seed: int) -> List:
        ests = self._make_estimators(n_classes, y_int, seed)
        for est in ests:
            is_xgb = est.__class__.__name__ == "XGBClassifier"
            if is_xgb and n_classes > 2:
                est.fit(X, y_int, sample_weight=compute_sample_weights(y_int))
            else:
                est.fit(X, y_int)
        return ests

    @staticmethod
    def _predict_raw_branch(branch: List, X: np.ndarray) -> np.ndarray:
        probs = [m.predict_proba(X) for m in branch]
        return np.mean(probs, axis=0)

    def _fuse_binary(self, p_full: np.ndarray, p_inv: np.ndarray) -> np.ndarray:
        if self.fusion == "noisy_or":
            return 1.0 - (1.0 - p_full) * (1.0 - p_inv)
        if self.fusion == "weighted":
            return (1.0 - self.inv_weight) * p_full + self.inv_weight * p_inv
        if self.fusion == "max":
            return np.maximum(p_full, p_inv)
        raise ValueError(f"Unknown fusion: {self.fusion}")

    def _fit_core_branches(self, texts_list: List[str], y_str: np.ndarray, yi: np.ndarray, n_cls: int, seed: int):
        rng = np.random.default_rng(seed)
        if self.mode == "dropout":
            tr_texts = self._apply_dropout(texts_list, self.p_dropout, rng)
            X, sc_full = self._build_X(tr_texts, fit_scaler=True)
            b_full = self._fit_raw_branch(X, yi, n_cls, seed)
            return b_full, sc_full, None, None
        if self.mode == "dual_view_train":
            aug_texts, aug_y = list(texts_list), list(yi)
            for t, lbl in zip(texts_list, yi):
                ts = strip_markers(t)
                if ts != t:
                    aug_texts.append(ts)
                    aug_y.append(lbl)
            X, sc_full = self._build_X(aug_texts, fit_scaler=True)
            b_full = self._fit_raw_branch(X, np.asarray(aug_y, dtype=np.int64), n_cls, seed)
            return b_full, sc_full, None, None
        if self.mode == "mide_dual":
            tr_full = self._apply_dropout(texts_list, self.p_dropout, rng)
            X_full, sc_full = self._build_X(tr_full, fit_scaler=True)
            b_full = self._fit_raw_branch(X_full, yi, n_cls, seed)
            tr_strip = [strip_markers(t) for t in texts_list]
            X_inv, sc_inv = self._build_X(tr_strip, fit_scaler=True)
            b_inv = self._fit_raw_branch(X_inv, yi, n_cls, seed + 101)
            return b_full, sc_full, b_inv, sc_inv
        if self.mode == "mide_lex_dual":
            # Full-text branch: TF-IDF word(1,2)+char_wb(3,5) LinearSVC (high precision explicit SATD)
            tr_full = self._apply_dropout(texts_list, self.p_dropout, rng)
            b_full = fit_tfidf_svm(tr_full, y_str)
            # Marker-invariant branch: strictly marker-blind neural embeddings + 16 marker-free intent features
            tr_strip = [strip_markers(t) for t in texts_list]
            X_inv, sc_inv = self._build_X(tr_strip, fit_scaler=True)
            b_inv = self._fit_raw_branch(X_inv, yi, n_cls, seed + 101)
            return b_full, None, b_inv, sc_inv
        raise ValueError(f"Unknown mode: {self.mode}")

    def _raw_full_score(self, b_full, sc_full, texts_list: List[str], binary_pos: str) -> np.ndarray:
        if self.mode == "mide_lex_dual":
            _, scores = predict_tfidf_svm(b_full, texts_list, binary_pos=binary_pos)
            assert scores is not None
            return scores
        Xf, _ = self._build_X(texts_list, scaler=sc_full, fit_scaler=False)
        return self._predict_raw_branch(b_full, Xf)[:, self.pos_idx_]

    def fit(
        self,
        texts: Sequence[str],
        y: Sequence,
        groups: Optional[Sequence] = None,
        ori_mask: Optional[Sequence[bool]] = None,
        binary_pos: Optional[str] = "SATD",
    ) -> "MIDEModel":
        texts_list = list(texts)
        y_arr = np.asarray(y)
        self.classes_, yi = np.unique(y_arr, return_inverse=True)
        n_cls = len(self.classes_)
        if n_cls == 2 and binary_pos is not None and binary_pos in self.classes_:
            self.pos_idx_ = int(np.where(self.classes_ == binary_pos)[0][0])
            bpos_str = str(binary_pos)
        else:
            self.pos_idx_ = 1
            bpos_str = str(self.classes_[self.pos_idx_]) if n_cls == 2 else ""

        g_arr = np.asarray(groups) if groups is not None else None
        o_arr = np.asarray(ori_mask, dtype=bool) if ori_mask is not None else np.ones(len(texts_list), dtype=bool)

        self.platt_full_ = None
        self.platt_inv_ = None
        self.calibrated_threshold_ = float(self.threshold)
        self.tau_full_ = 0.0 if self.mode == "mide_lex_dual" else float(self.threshold)
        self.tau_inv_ = float(self.threshold)

        is_dual = self.mode in ("mide_dual", "mide_lex_dual")
        if n_cls == 2 and (self.calibrate or self.tune_threshold):
            n = len(texts_list)
            if g_arr is not None and len(np.unique(g_arr)) >= 3:
                inner_splits = list(
                    StratifiedGroupKFold(3, shuffle=True, random_state=self.seed + 7).split(np.zeros(n), yi, g_arr)
                )
            else:
                inner_splits = list(
                    StratifiedKFold(3, shuffle=True, random_state=self.seed + 7).split(np.zeros(n), yi)
                )

            oof_full = np.zeros(n, dtype=np.float64)
            oof_inv = np.zeros(n, dtype=np.float64) if is_dual else None

            def _inner_worker(fi_idx: int, itr_idx: np.ndarray, ite_idx: np.ndarray):
                tr_t = [texts_list[i] for i in itr_idx]
                te_t = [texts_list[i] for i in ite_idx]
                bf, scf, bi, sci = self._fit_core_branches(tr_t, y_arr[itr_idx], yi[itr_idx], n_cls, self.seed + 200 + fi_idx)
                f_sc = self._raw_full_score(bf, scf, te_t, bpos_str)
                i_sc = None
                if bi is not None:
                    te_strip = [strip_markers(t) for t in te_t]
                    X_te_i, _ = self._build_X(te_strip, scaler=sci, fit_scaler=False)
                    i_sc = self._predict_raw_branch(bi, X_te_i)[:, self.pos_idx_]
                return ite_idx, f_sc, i_sc

            # Pre-warm cache in main thread before parallel workers access it read-only
            if self.mode != "mide_lex_dual":
                self._embed_concat(texts_list)
            if is_dual:
                self._embed_concat([strip_markers(t) for t in texts_list])
            if self.use_intent_features:
                extract_lexical_intent_features(texts_list)
                if is_dual:
                    extract_lexical_intent_features([strip_markers(t) for t in texts_list])

            inner_res = joblib.Parallel(n_jobs=3, prefer="threads")(
                joblib.delayed(_inner_worker)(fi, itr, ite) for fi, (itr, ite) in enumerate(inner_splits)
            )
            for ite_idx, f_sc, i_sc in inner_res:
                oof_full[ite_idx] = f_sc
                if i_sc is not None and oof_inv is not None:
                    oof_inv[ite_idx] = i_sc

            yt_ori = (yi[o_arr] == self.pos_idx_).astype(int)
            pf_ori = oof_full[o_arr]
            if self.calibrate:
                self.platt_full_ = _PlattCalibrator(input_is_prob=(self.mode != "mide_lex_dual")).fit(pf_ori, yt_ori)
                pf_cal = self.platt_full_.transform(pf_ori)
            else:
                pf_cal = pf_ori

            if oof_inv is not None:
                pi_ori = oof_inv[o_arr]
                if self.calibrate:
                    self.platt_inv_ = _PlattCalibrator(input_is_prob=True).fit(pi_ori, yt_ori)
                    pi_cal = self.platt_inv_.transform(pi_ori)
                else:
                    pi_cal = pi_ori
                fused_ori = self._fuse_binary(pf_cal, pi_cal)
            else:
                pi_ori = None
                pi_cal = None
                fused_ori = pf_cal

            if self.tune_threshold:
                if self.calibration_mode == "fpr_budget" and is_dual and pi_cal is not None:
                    # Leak-free Neyman-Pearson FPR-controlled per-branch quantiles on OOF negative originals
                    neg_mask = (yt_ori == 0)
                    if self.mode == "mide_lex_dual":
                        # Standard SVM margin >= 0 already achieves ~1.5% FPR on human Not-SATD
                        self.tau_full_ = float(self.platt_full_.transform(np.array([0.0]))[0]) if self.platt_full_ is not None else 0.0
                    else:
                        self.tau_full_ = float(np.quantile(pf_cal[neg_mask], 1.0 - self.target_fpr_full))
                    self.tau_inv_ = float(np.quantile(pi_cal[neg_mask], 1.0 - self.target_fpr_inv))
                    self.calibrated_threshold_ = self.tau_inv_
                else:
                    best_tau = float(self.threshold)
                    best_f1 = -1.0
                    neg_total = max(int((yt_ori == 0).sum()), 1)
                    for tau in np.linspace(0.08, 0.88, 81):
                        pred = (fused_ori >= tau).astype(int)
                        fpr = float(((yt_ori == 0) & (pred == 1)).sum() / neg_total)
                        if self.max_fpr is not None and fpr > self.max_fpr:
                            continue
                        mf1 = float(f1_score(yt_ori, pred, average="macro", zero_division=0))
                        if mf1 > best_f1:
                            best_f1 = mf1
                            best_tau = float(tau)
                    self.calibrated_threshold_ = best_tau

        # Final fit on full training set
        self.branch_full_, self.scaler_full_, self.branch_inv_, self.scaler_inv_ = self._fit_core_branches(
            texts_list, y_arr, yi, n_cls, self.seed
        )
        return self

    def predict_branch_proba(self, texts: Sequence[str]) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        texts_list = list(texts)
        n_cls = len(self.classes_)
        if self.mode == "mide_lex_dual":
            bpos_str = str(self.classes_[self.pos_idx_]) if n_cls == 2 else ""
            raw_s = self._raw_full_score(self.branch_full_, None, texts_list, bpos_str)
            if self.platt_full_ is not None:
                p1 = self.platt_full_.transform(raw_s)
            else:
                p1 = 1.0 / (1.0 + np.exp(-np.clip(raw_s, -20, 20)))
            p_full = np.column_stack([1.0 - p1, p1]) if self.pos_idx_ == 1 else np.column_stack([p1, 1.0 - p1])
        else:
            X_full, _ = self._build_X(texts_list, scaler=self.scaler_full_, fit_scaler=False)
            p_full = self._predict_raw_branch(self.branch_full_, X_full)
            if self.platt_full_ is not None and n_cls == 2:
                pf_pos = self.platt_full_.transform(p_full[:, self.pos_idx_])
                p_full = np.column_stack([1.0 - pf_pos, pf_pos]) if self.pos_idx_ == 1 else np.column_stack([pf_pos, 1.0 - pf_pos])

        if self.branch_inv_ is None:
            return p_full, None

        stripped = [strip_markers(t) for t in texts_list]
        X_inv, _ = self._build_X(stripped, scaler=self.scaler_inv_, fit_scaler=False)
        p_inv = self._predict_raw_branch(self.branch_inv_, X_inv)
        if self.platt_inv_ is not None and n_cls == 2:
            pi_pos = self.platt_inv_.transform(p_inv[:, self.pos_idx_])
            p_inv = np.column_stack([1.0 - pi_pos, pi_pos]) if self.pos_idx_ == 1 else np.column_stack([pi_pos, 1.0 - pi_pos])
        return p_full, p_inv

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        p_full, p_inv = self.predict_branch_proba(texts)
        if p_inv is None:
            return p_full
        if len(self.classes_) == 2:
            pos_fused = self._fuse_binary(p_full[:, self.pos_idx_], p_inv[:, self.pos_idx_])
            if self.pos_idx_ == 1:
                return np.column_stack([1.0 - pos_fused, pos_fused])
            return np.column_stack([pos_fused, 1.0 - pos_fused])
        return (1.0 - self.inv_weight) * p_full + self.inv_weight * p_inv

    def predict(
        self,
        texts: Sequence[str],
        binary_pos: Optional[str] = "SATD",
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        p_full, p_inv = self.predict_branch_proba(texts)
        if binary_pos is not None and len(self.classes_) == 2 and binary_pos in self.classes_:
            pos_idx = int(np.where(self.classes_ == binary_pos)[0][0])
            neg_idx = 1 - pos_idx
            pf = p_full[:, pos_idx]
            if p_inv is not None:
                pi = p_inv[:, pos_idx]
                scores = self._fuse_binary(pf, pi)
                if self.tune_threshold and self.calibration_mode == "fpr_budget":
                    hit = (pf >= self.tau_full_) | (pi >= self.tau_inv_)
                    preds = np.where(hit, self.classes_[pos_idx], self.classes_[neg_idx])
                    return preds, scores
            else:
                scores = pf
            preds = np.where(scores >= self.calibrated_threshold_, self.classes_[pos_idx], self.classes_[neg_idx])
            return preds, scores
        proba = p_full if p_inv is None else (1.0 - self.inv_weight) * p_full + self.inv_weight * p_inv
        return self.classes_[proba.argmax(axis=1)], None


def save_mide_artifact(model: MIDEModel, path: Path = DEFAULT_MIDE_ARTIFACT, metadata: Optional[Dict] = None) -> Path:
    """Persist fitted MIDEModel cleanly (detaching in-memory EmbeddingCache)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    saved_cache = model.cache
    model.cache = None
    try:
        payload = {
            "model": model,
            "encoders": model.encoders,
            "intent_feature_names": INTENT_FEATURE_NAMES,
            "calibrated_threshold": model.calibrated_threshold_,
            "tau_full": model.tau_full_,
            "tau_inv": model.tau_inv_,
            "metadata": metadata or {},
        }
        joblib.dump(payload, path, compress=3)
    finally:
        model.cache = saved_cache
    return path


def load_mide_artifact(path: Path = DEFAULT_MIDE_ARTIFACT, cache: Optional[EmbeddingCache] = None) -> Tuple[MIDEModel, Dict]:
    """Reload persisted MIDEModel and attach an EmbeddingCache."""
    payload = joblib.load(path)
    model: MIDEModel = payload["model"]
    model.cache = cache if cache is not None else EmbeddingCache(threads=4)
    return model, payload.get("metadata", {})


def extract_mide_features_for_df(
    df: pd.DataFrame,
    text_col: str = "text",
    model: Optional[MIDEModel] = None,
    cache: Optional[EmbeddingCache] = None,
    artifact_path: Path = DEFAULT_MIDE_ARTIFACT,
    binary_pos: str = "SATD",
) -> pd.DataFrame:
    """Extract MIDE probability channels + 16 marker-free intent features for any DataFrame.
    Designed as a drop-in feature generator for downstream Diff-Context Fusion pipelines.
    """
    if model is None:
        model, _ = load_mide_artifact(artifact_path, cache=cache)
    elif cache is not None:
        model.cache = cache

    cleaned = df[text_col].fillna("").map(clean_text).tolist()
    p_full, p_inv = model.predict_branch_proba(cleaned)
    pos_idx = int(np.where(model.classes_ == binary_pos)[0][0])
    pf = p_full[:, pos_idx].astype(np.float32)
    pi = p_inv[:, pos_idx].astype(np.float32) if p_inv is not None else pf.copy()
    pfused = model._fuse_binary(pf, pi).astype(np.float32) if p_inv is not None else pf.copy()
    preds_str, _ = model.predict(cleaned, binary_pos=binary_pos)
    preds = (preds_str == binary_pos).astype(np.int8)
    has_mark = np.array([has_explicit_marker(t) for t in cleaned], dtype=np.int8)
    intent = extract_lexical_intent_features(cleaned)

    out = pd.DataFrame(
        {
            "mide_p_full": pf,
            "mide_p_inv": pi,
            "mide_p_fused": pfused,
            "mide_pred": preds,
            "has_explicit_marker": has_mark,
        },
        index=df.index,
    )
    for j, name in enumerate(INTENT_FEATURE_NAMES):
        out[f"intent_{name}"] = intent[:, j]
    return out
