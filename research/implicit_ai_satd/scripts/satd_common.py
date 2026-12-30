"""Shared data loaders, paraphrase family reconstruction, ONNX embedding cache,
metrics/bootstrap/McNemar utilities, and the MIDE (Marker-Invariant Debt Extraction)
model class for the Implicit AI-Agent SATD study.

Workspace: research/implicit_ai_satd/
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import sparse, stats
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from statsmodels.stats.contingency_tables import mcnemar as sm_mcnemar
from xgboost import XGBClassifier

# --------------------------------------------------------------------------- paths
ROOT = Path("/home/antigravity/A-Piyas-04/SATD-embedding-DP2/research/implicit_ai_satd")
DATA_EXT = ROOT / "data" / "external"
SUTOYO_DIR = DATA_EXT / "sutoyo"
BRAHMI_DIR = DATA_EXT / "brahmi"
EMB_CACHE_DIR = ROOT / "data" / "processed" / "emb_cache"
RESULTS_DIR = ROOT / "results"
AIDEV_SATD_CSV = Path(
    "/home/antigravity/A-Piyas-04/SATD-embedding-DP2/"
    "experiments/05_ai_agent_satd/data/processed/satd_ai_vs_human.csv"
)

ARTIFACTS = ["code_comments", "issues", "commit-messages", "pull-requests"]
SUTOYO_MAP = {
    "code/design_debt": "C/D",
    "code_debt": "C/D",
    "design_debt": "C/D",
    "documentation_debt": "DOC",
    "requirement_debt": "REQ",
    "test_debt": "TES",
    "non_debt": "Not",
}
BRAHMI_TOPIC_MAP = {
    "requirement": "REQ",
    "code": "C/D",
    "design": "C/D",
    "test": "TES",
    "documentation": "DOC",
}
SATD_CLASSES = ["C/D", "DOC", "REQ", "TES"]

# --------------------------------------------------------------------------- regexes
# Explicit lexical SATD markers (used for marker detection & counterfactual stripping)
MARK_RX = re.compile(
    r"\b(?:todo|fixme|xxx|hack|hacky|workarounds?|work-around|kludge|technical\s+debt|tech\s+debt)\b",
    re.I,
)
# Stripping regex also removes optional immediate owner/ticket tag & punctuation right after marker
MARK_STRIP_RX = re.compile(
    r"\b(?:todo|fixme|xxx|hack|hacky|workarounds?|work-around|kludge|technical\s+debt|tech\s+debt)\b"
    r"(?:\s*[\(\[@][^)\]\n]{1,24}[\)\]]?)?\s*[:\-–—]*",
    re.I,
)

# Six implicit SATD archetypes from AIDev study (01_mine_aidev.py)
IMPLICIT_ARCHETYPES: Dict[str, re.Pattern] = {
    "for_now": re.compile(r"\bfor now\b", re.I),
    "placeholder": re.compile(r"\bplaceholder (?:implementation|for|until|value|logic)\b", re.I),
    "in_production": re.compile(
        r"\bin a (?:real|production|full)[ -](?:implementation|app|application|world|scenario|system|environment)\b"
        r"|\bin production,? (?:this|you|we|use)\b",
        re.I,
    ),
    "simplified": re.compile(r"\bsimplified (?:version|implementation|approach|logic)\b", re.I),
    "not_yet_impl": re.compile(r"\bnot (?:yet )?(?:implemented|supported yet)\b", re.I),
    "stub_mock_naive": re.compile(r"\b(?:mock|stub|dummy|basic|naive) implementation\b", re.I),
}

# Marker-free lexical debt-intent regexes (STRICTLY excluding all MARK_RX terms)
INTENT_PATTERNS: List[Tuple[str, re.Pattern]] = [
    (
        "deontic_obligation",
        re.compile(r"\b(?:should|must|needs?\s+to|ought\s+to|have\s+to|has\s+to|supposed\s+to)\b", re.I),
    ),
    (
        "temporal_deferral",
        re.compile(
            r"\b(?:for\s+now|temporar(?:y|ily)|later|eventually|in\s+the\s+future|currently|"
            r"at\s+the\s+moment|for\s+the\s+time\s+being|until\s+we|sooner\s+or\s+later|provisional)\b",
            re.I,
        ),
    ),
    (
        "incompleteness_stub",
        re.compile(
            r"\b(?:not\s+(?:yet\s+)?implemented|unimplemented|not\s+(?:yet\s+)?supported|"
            r"missing|incomplete|placeholder|stub|dummy|mock|hardcod(?:e|ed|ing)|"
            r"fallback|simplified|naive|basic\s+version|skeleton|wip)\b",
            re.I,
        ),
    ),
    (
        "defect_suboptimal",
        re.compile(
            r"\b(?:bug|bugs|broken|wrong|ugly|messy|dirty|slow|inefficient|fragile|brittle|"
            r"flaky|limitation|caveat|suboptimal|issue|problem|error[- ]prone|race\s+condition|"
            r"memory\s+leak|edge\s+case|doesn'?t\s+work|does\s+not\s+work)\b",
            re.I,
        ),
    ),
    (
        "remediation_verb",
        re.compile(
            r"\b(?:fix|refactor|clean\s?up|remove|replace|rewrite|improve|optimize|"
            r"revisit|reconsider|rethink|deprecate|migrate|extract|simplify|split\s+this|"
            r"move\s+this|change\s+this|handle\s+this)\b",
            re.I,
        ),
    ),
    (
        "production_contrast",
        re.compile(
            r"\b(?:in\s+production|real[- ]world|real\s+implementation|production\s+(?:code|app|system|env)|"
            r"proper(?:ly)?|actual(?:ly)?|ideally|better\s+way)\b",
            re.I,
        ),
    ),
    (
        "negation_cue",
        re.compile(r"\b(?:not|never|don'?t|doesn'?t|didn'?t|can'?t|cannot|won'?t|isn'?t|aren'?t|without)\b", re.I),
    ),
    (
        "hedge_uncertainty",
        re.compile(r"\b(?:maybe|might|probably|possibly|seems|perhaps|assume|assuming|unsure|unclear|weird|strange)\b", re.I),
    ),
    (
        "future_action_phrase",
        re.compile(r"\b(?:need\s+to\s+be|should\s+be|could\s+be|will\s+be|can\s+be\s+(?:removed|replaced|improved|fixed|refactored))\b", re.I),
    ),
    (
        "quick_short_cut",
        re.compile(r"\b(?:quick|dirty|shortcut|band[- ]?aid|cheap|rough|crude|adhoc|ad[- ]hoc|bodge|stopgap)\b", re.I),
    ),
]
INTENT_FEATURE_NAMES: List[str] = (
    [name for name, _ in INTENT_PATTERNS]
    + [
        "intent_cat_count",
        "intent_total_hits",
        "log_word_count",
        "log_char_count",
        "question_marks",
        "exclamation_marks",
    ]
)


def rd(x: float, digits: int = 4) -> float:
    return round(float(x), digits)


def clean_text(s: object) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[/*#]+", " ", str(s))).strip()


def has_explicit_marker(s: str) -> bool:
    return bool(MARK_RX.search(s))


def strip_markers(s: str) -> str:
    out = re.sub(r"\s+", " ", MARK_STRIP_RX.sub(" ", s)).strip()
    return out if out else " "


_INTENT_CACHE: Dict[str, np.ndarray] = {}


def _intent_vec_one(raw: str) -> np.ndarray:
    cached = _INTENT_CACHE.get(raw)
    if cached is not None:
        return cached
    s = strip_markers(raw)
    n_pat = len(INTENT_PATTERNS)
    vec = np.zeros(len(INTENT_FEATURE_NAMES), dtype=np.float32)
    cat_hits = 0
    total_hits = 0
    for j, (_, rx) in enumerate(INTENT_PATTERNS):
        c = len(rx.findall(s))
        if c > 0:
            vec[j] = np.log1p(c)
            cat_hits += 1
            total_hits += c
    vec[n_pat] = float(cat_hits)
    vec[n_pat + 1] = np.log1p(total_hits)
    vec[n_pat + 2] = np.log1p(len(s.split()))
    vec[n_pat + 3] = np.log1p(len(s))
    vec[n_pat + 4] = float(min(s.count("?"), 5))
    vec[n_pat + 5] = float(min(s.count("!"), 5))
    _INTENT_CACHE[raw] = vec
    return vec


def extract_lexical_intent_features(texts: Sequence[str]) -> np.ndarray:
    """Extract 16 marker-free lexical-intent & discourse features per text (memoized).
    Explicit markers are stripped first so this feature block is guaranteed 100%
    invariant to TODO/FIXME/HACK/WORKAROUND tokens.
    """
    n = len(texts)
    feats = np.empty((n, len(INTENT_FEATURE_NAMES)), dtype=np.float32)
    for i, raw in enumerate(texts):
        feats[i] = _intent_vec_one(raw)
    return feats


# --------------------------------------------------------------------------- data loaders
def _union_find_merge_keys(fam_ids: np.ndarray, keys: np.ndarray) -> np.ndarray:
    """Ensure identical normalized keys NEVER sit in two different families (transitive)."""
    n = len(fam_ids)
    parent = np.arange(n, dtype=np.int64)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    # Link rows sharing initial fam_id
    first_by_fam: Dict[int, int] = {}
    for i, f in enumerate(fam_ids):
        fi = int(f)
        if fi in first_by_fam:
            union(first_by_fam[fi], i)
        else:
            first_by_fam[fi] = i

    # Link rows sharing identical normalized key
    first_by_key: Dict[str, int] = {}
    for i, k in enumerate(keys):
        if k in first_by_key:
            union(first_by_key[k], i)
        else:
            first_by_key[k] = i

    roots = np.array([find(i) for i in range(n)], dtype=np.int64)
    merged, _ = pd.factorize(roots)
    return merged.astype(np.int64)


def load_sutoyo(name: str) -> Tuple[pd.DataFrame, Dict]:
    """Load one of the 4 Sutoyo artifacts locally and reconstruct paraphrase families."""
    path = SUTOYO_DIR / f"data-augmentation-{name}.csv"
    d = pd.read_csv(path, sep=";", on_bad_lines="skip").dropna(subset=["text", "classification"])
    d["y"] = d["classification"].map(SUTOYO_MAP)
    d["ori"] = d["status"].eq("ori")
    d["t"] = d["text"].map(clean_text)
    d = d[d["t"].str.split().str.len() > 2].dropna(subset=["y"]).reset_index(drop=True)
    d["key"] = d["t"].str.lower().str.replace(r"\W+", " ", regex=True).str.strip()
    d["has_marker"] = d["t"].map(has_explicit_marker)
    d["t_stripped"] = d["t"].map(strip_markers)

    # Reconstruct paraphrase families: map each augmented row to nearest original of same class
    fam = pd.Series(d["key"].values, index=d.index)
    sims: List[float] = []
    for y_cls, g in d.groupby("y"):
        aug = g[~g["ori"]]
        o = g[g["ori"]]
        if len(aug) == 0 or len(o) == 0:
            continue
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), sublinear_tf=True).fit(g["t"])
        X_aug = vec.transform(aug["t"])
        X_ori = vec.transform(o["t"])
        # Compute in chunks if large to stay well under memory limits
        ori_keys = o["key"].values
        best_keys = np.empty(len(aug), dtype=object)
        best_sims = np.empty(len(aug), dtype=np.float32)
        chunk = 1000
        for start in range(0, len(aug), chunk):
            end = min(start + chunk, len(aug))
            S = (X_aug[start:end] @ X_ori.T).toarray()
            idx = S.argmax(axis=1)
            best_keys[start:end] = ori_keys[idx]
            best_sims[start:end] = S[np.arange(end - start), idx]
        fam.loc[aug.index] = best_keys
        sims.extend(best_sims.tolist())

    init_fam, _ = pd.factorize(fam)
    d["fam"] = _union_find_merge_keys(init_fam, d["key"].values)

    # Sanity verification: zero normalized keys may span >1 family
    max_fam_per_key = int(d.groupby("key")["fam"].nunique().max())
    assert max_fam_per_key == 1, f"Key spans multiple families in {name}: {max_fam_per_key}"

    satd_mask = d["y"] != "Not"
    meta = {
        "artifact": name,
        "rows": int(len(d)),
        "originals_count": int(d["ori"].sum()),
        "augmented_count": int((~d["ori"]).sum()),
        "augmented_pct": rd(100.0 * (~d["ori"]).mean()),
        "unique_texts": int(d["t"].nunique()),
        "unique_keys": int(d["key"].nunique()),
        "exact_dup_pct": rd(100.0 * d["key"].duplicated().mean()),
        "family_count": int(d["fam"].nunique()),
        "satd_family_count": int(d.loc[satd_mask, "fam"].nunique()),
        "non_satd_family_count": int(d.loc[~satd_mask, "fam"].nunique()),
        "mean_sim_aug_to_source": rd(float(np.mean(sims))) if sims else None,
        "median_sim_aug_to_source": rd(float(np.median(sims))) if sims else None,
        "originals_by_class": {str(k): int(v) for k, v in d[d["ori"]]["y"].value_counts().items()},
        "unique_originals_by_class": {
            str(k): int(v) for k, v in d[d["ori"]].groupby("y")["key"].nunique().items()
        },
        "augmented_by_class": {str(k): int(v) for k, v in d[~d["ori"]]["y"].value_counts().items()},
        "marker_rate_ori_satd_pct": rd(100.0 * d.loc[d["ori"] & satd_mask, "has_marker"].mean()),
        "marker_rate_ori_not_pct": rd(100.0 * d.loc[d["ori"] & (~satd_mask), "has_marker"].mean()),
        "marker_rate_aug_satd_pct": (
            rd(100.0 * d.loc[(~d["ori"]) & satd_mask, "has_marker"].mean())
            if ((~d["ori"]) & satd_mask).any()
            else None
        ),
    }
    return d, meta


def load_brahmi() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load local Brahmi MSR 2026 Excel datasets (AI SATD, Human SATD, AI 4-class classification)."""
    ai = pd.read_excel(BRAHMI_DIR / "Final_Agent_SATDs_2025-12-05.xlsx", sheet_name="SATD")
    hu = pd.read_excel(BRAHMI_DIR / "SATD_Human.xlsx")
    ty = pd.read_excel(BRAHMI_DIR / "Final_Agent_SATDs_Classification_12-28-2025.xlsx")

    for df in (ai, hu, ty):
        df["t"] = df["comment"].map(clean_text)
        df["t_stripped"] = df["t"].map(strip_markers)
        df["has_marker"] = df["t"].map(has_explicit_marker)
        df["repo"] = df["url"].astype(str).str.extract(r"github\.com/([^/]+/[^/]+)/")[0].fillna("unknown")
        df["path"] = df["url"].astype(str).str.replace("%2F", "/").str.extract(r"/blob/[0-9a-f]+/([^#]+)")[0]
        df["vendored"] = df["path"].fillna("").str.contains(
            r"(?:^|/)(?:vendor|node_modules|dist|build|third_party|bundle)/"
        )
    ty["topic_4class"] = ty["Topic"].astype(str).str.strip().str.lower().map(BRAHMI_TOPIC_MAP)
    return ai, hu, ty


def load_aidev_satd() -> pd.DataFrame:
    """Load local AIDev SATD dataset (5,715 AI + human explicit & implicit comments)."""
    df = pd.read_csv(AIDEV_SATD_CSV)
    df["t"] = df["text"].fillna("").map(clean_text)
    df["t_stripped"] = df["t"].map(strip_markers)
    df["has_marker"] = df["t"].map(has_explicit_marker)
    df["repo"] = df["repo"].fillna("unknown")
    df["agent"] = df["agent"].fillna("Human")
    for arch_name, rx in IMPLICIT_ARCHETYPES.items():
        df[f"arch_{arch_name}"] = df["text"].fillna("").str.contains(rx)
    return df


# --------------------------------------------------------------------------- embedding cache
class EmbeddingCache:
    """Persistent float32 ONNX embedding cache keyed by exact text string.
    Embeds unique missing texts ONCE in length-sorted batches (4 CPU threads).
    """

    def __init__(self, cache_dir: Path = EMB_CACHE_DIR, threads: int = 4, max_chars: int = 1200):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.threads = threads
        self.max_chars = max_chars
        self._mem_index: Dict[str, Dict[str, int]] = {}
        self._mem_vecs: Dict[str, np.ndarray] = {}
        self._models: Dict[str, object] = {}

    @staticmethod
    def _slug(model_name: str) -> str:
        return re.sub(r"[^a-zA-Z0-9._-]+", "_", model_name)

    def _paths(self, model_name: str) -> Tuple[Path, Path]:
        slug = self._slug(model_name)
        return self.cache_dir / f"{slug}_keys.json", self.cache_dir / f"{slug}_vecs.npy"

    def _load_cache(self, model_name: str) -> None:
        if model_name in self._mem_index:
            return
        kpath, vpath = self._paths(model_name)
        if kpath.exists() and vpath.exists():
            with open(kpath, "r", encoding="utf-8") as f:
                keys = json.load(f)
            vecs = np.load(vpath)
            if len(keys) == len(vecs):
                self._mem_index[model_name] = {k: i for i, k in enumerate(keys)}
                self._mem_vecs[model_name] = np.asarray(vecs, dtype=np.float32)
                return
        self._mem_index[model_name] = {}
        self._mem_vecs[model_name] = np.empty((0, 0), dtype=np.float32)

    def _save_cache(self, model_name: str) -> None:
        kpath, vpath = self._paths(model_name)
        idx = self._mem_index[model_name]
        keys = [None] * len(idx)
        for k, i in idx.items():
            keys[i] = k
        vecs = self._mem_vecs[model_name]
        tmp_k = kpath.with_suffix(".json.tmp")
        tmp_v = vpath.with_suffix(".tmp.npy")
        with open(tmp_k, "w", encoding="utf-8") as f:
            json.dump(keys, f)
        np.save(tmp_v, vecs.astype(np.float32, copy=False))
        os.replace(tmp_k, kpath)
        os.replace(tmp_v, vpath)

    def _get_encoder(self, model_name: str):
        if model_name not in self._models:
            from fastembed import TextEmbedding

            self._models[model_name] = TextEmbedding(model_name=model_name, threads=self.threads)
        return self._models[model_name]

    def get(
        self,
        texts: Sequence[str],
        model_name: str,
        batch_size: int = 128,
        verbose: bool = True,
        chunk_save: int = 8000,
    ) -> np.ndarray:
        self._load_cache(model_name)
        idx = self._mem_index[model_name]
        missing = [t for t in set(texts) if t not in idx]
        if missing:
            # Sort by length so ONNX batch padding overhead is minimized
            missing.sort(key=len)
            t0 = time.time()
            total_m = len(missing)
            if verbose:
                print(
                    f"[emb_cache] {model_name}: embedding {total_m:,} new unique texts "
                    f"(cached={len(idx):,})...",
                    flush=True,
                )
            enc = self._get_encoder(model_name)
            done = 0
            for start in range(0, total_m, chunk_save):
                sub = missing[start : start + chunk_save]
                trunc = [t[: self.max_chars] if len(t) > self.max_chars else t for t in sub]
                new_vecs = np.vstack(list(enc.embed(trunc, batch_size=batch_size))).astype(np.float32)
                norms = np.linalg.norm(new_vecs, axis=1, keepdims=True)
                new_vecs = new_vecs / np.maximum(norms, 1e-12)
                base_n = len(idx)
                for offset, t in enumerate(sub):
                    idx[t] = base_n + offset
                if self._mem_vecs[model_name].size == 0:
                    self._mem_vecs[model_name] = new_vecs
                else:
                    self._mem_vecs[model_name] = np.vstack([self._mem_vecs[model_name], new_vecs])
                self._save_cache(model_name)
                done += len(sub)
                if verbose:
                    print(
                        f"[emb_cache] {model_name}: {done:,}/{total_m:,} embedded "
                        f"({time.time() - t0:.1f}s elapsed, total cached={len(idx):,}, dim={new_vecs.shape[1]})",
                        flush=True,
                    )

        vecs = self._mem_vecs[model_name]
        row_ids = np.fromiter((idx[t] for t in texts), dtype=np.int64, count=len(texts))
        return vecs[row_ids]


# --------------------------------------------------------------------------- metrics & tests
def group_bootstrap_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    groups: np.ndarray,
    n_boot: int = 500,
    seed: int = 42,
) -> Dict:
    """Compute Macro-F1 and MCC with 95% group-bootstrap CIs (resampling whole groups)."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    groups = np.asarray(groups)
    labs = np.unique(y_true)
    k = len(labs)
    lab2i = {l: i for i, l in enumerate(labs)}
    yi = np.array([lab2i[x] for x in y_true], dtype=np.int64)
    pi = np.array([lab2i.get(x, k) for x in y_pred], dtype=np.int64)
    codes, uniq_g = pd.factorize(groups)
    n_g = len(uniq_g)

    # Pre-aggregate confusion cells per group: shape (n_g, k * (k + 1))
    cell = np.zeros((n_g, k * (k + 1)), dtype=np.float64)
    np.add.at(cell, (codes, yi * (k + 1) + pi), 1.0)

    def _macro_f1_from_cm(M: np.ndarray) -> float:
        tp = np.diag(M[:, :k])
        denom = M.sum(axis=1) + M[:, :k].sum(axis=0)
        return float(np.mean(np.where(denom > 0, 2.0 * tp / np.maximum(denom, 1.0), 0.0)))

    def _mcc_from_cm(M: np.ndarray) -> float:
        # Gorodkin multiclass MCC (identical to Matthews CC for binary k=2)
        C = M[:, :k]
        t_sum = C.sum(axis=1)
        p_sum = C.sum(axis=0)
        c = np.trace(C)
        s = C.sum()
        num = c * s - float(np.dot(t_sum, p_sum))
        den_l = s * s - float(np.dot(p_sum, p_sum))
        den_r = s * s - float(np.dot(t_sum, t_sum))
        den = np.sqrt(max(den_l * den_r, 0.0))
        return float(num / den) if den > 0 else 0.0

    full_M = cell.sum(axis=0).reshape(k, k + 1)
    pt_f1 = _macro_f1_from_cm(full_M)
    pt_mcc = float(matthews_corrcoef(y_true, y_pred))

    rng = np.random.default_rng(seed)
    boot_f1 = np.empty(n_boot, dtype=np.float64)
    boot_mcc = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        pick = rng.integers(0, n_g, size=n_g)
        M = cell[pick].sum(axis=0).reshape(k, k + 1)
        boot_f1[b] = _macro_f1_from_cm(M)
        boot_mcc[b] = _mcc_from_cm(M)

    return {
        "macro_f1": rd(pt_f1),
        "macro_f1_ci": [rd(np.percentile(boot_f1, 2.5)), rd(np.percentile(boot_f1, 97.5))],
        "mcc": rd(pt_mcc),
        "mcc_ci": [rd(np.percentile(boot_mcc, 2.5)), rd(np.percentile(boot_mcc, 97.5))],
    }


def evaluate_predictions(
    y_true: Sequence,
    y_pred: Sequence,
    groups: Sequence,
    y_score: Optional[Sequence[float]] = None,
    binary_pos: Optional[str] = None,
    n_boot: int = 500,
    seed: int = 42,
) -> Dict:
    """Comprehensive evaluation with Macro-F1 (95% group CI), MCC, PR-AUC, per-class F1, FPR."""
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    gr = np.asarray(groups)
    labs = np.unique(yt)
    res = group_bootstrap_metrics(yt, yp, gr, n_boot=n_boot, seed=seed)
    per_f1 = f1_score(yt, yp, labels=labs, average=None, zero_division=0)
    res["per_class_f1"] = {str(l): rd(v) for l, v in zip(labs, per_f1)}
    res["n"] = int(len(yt))
    res["n_groups"] = int(pd.Series(gr).nunique())

    if binary_pos is not None:
        yt_b = (yt == binary_pos).astype(int)
        yp_b = (yp == binary_pos).astype(int)
        tp = int(((yt_b == 1) & (yp_b == 1)).sum())
        fp = int(((yt_b == 0) & (yp_b == 1)).sum())
        tn = int(((yt_b == 0) & (yp_b == 0)).sum())
        fn = int(((yt_b == 1) & (yp_b == 0)).sum())
        res["satd_f1"] = rd(f1_score(yt_b, yp_b, zero_division=0))
        res["satd_precision"] = rd(precision_score(yt_b, yp_b, zero_division=0))
        res["satd_recall"] = rd(recall_score(yt_b, yp_b, zero_division=0))
        res["fpr"] = rd(fp / max(fp + tn, 1))
        res["confusion"] = {"tp": tp, "fp": fp, "tn": tn, "fn": fn}
        if y_score is not None:
            ys = np.asarray(y_score, dtype=np.float64)
            res["pr_auc"] = rd(average_precision_score(yt_b, ys))
            res["roc_auc"] = rd(roc_auc_score(yt_b, ys))
    return res


def group_bootstrap_recall(
    hits: Sequence[bool],
    groups: Sequence,
    n_boot: int = 500,
    seed: int = 42,
) -> Dict:
    """Recall with 95% group-bootstrap CI (e.g., resampling GitHub repositories)."""
    h = np.asarray(hits, dtype=np.float64)
    if len(h) == 0:
        return {"n": 0, "recall": None, "ci": [None, None]}
    codes, u = pd.factorize(np.asarray(groups))
    n_g = len(u)
    g_hits = np.bincount(codes, weights=h, minlength=n_g)
    g_tot = np.bincount(codes, minlength=n_g).astype(np.float64)
    rng = np.random.default_rng(seed)
    bs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        pick = rng.integers(0, n_g, size=n_g)
        bs[b] = g_hits[pick].sum() / max(g_tot[pick].sum(), 1.0)
    return {
        "n": int(len(h)),
        "recall": rd(h.mean()),
        "ci": [rd(np.percentile(bs, 2.5)), rd(np.percentile(bs, 97.5))],
    }


def mcnemar_test(
    correct_a: Sequence[bool],
    correct_b: Sequence[bool],
) -> Dict:
    """Paired McNemar's test comparing model B (new/MIDE) vs model A (baseline).
    correct_a / correct_b: boolean arrays where True = correct prediction (or hit on positive benchmark).
    """
    a = np.asarray(correct_a, dtype=bool)
    b = np.asarray(correct_b, dtype=bool)
    assert len(a) == len(b)
    n11 = int((a & b).sum())
    n10 = int((a & ~b).sum())  # baseline right, new wrong
    n01 = int((~a & b).sum())  # baseline wrong, new right
    n00 = int((~a & ~b).sum())
    table = np.array([[n11, n10], [n01, n00]], dtype=int)
    exact_res = sm_mcnemar(table, exact=True)
    chi2_res = sm_mcnemar(table, exact=False, correction=True)
    return {
        "n": int(len(a)),
        "rate_baseline": rd(a.mean()),
        "rate_mide": rd(b.mean()),
        "delta": rd(b.mean() - a.mean()),
        "both_correct": n11,
        "baseline_only": n10,
        "mide_only": n01,
        "both_wrong": n00,
        "chi2_stat": rd(float(chi2_res.statistic)),
        "chi2_p": float(f"{chi2_res.pvalue:.4g}"),
        "exact_p": float(f"{exact_res.pvalue:.4g}"),
    }


# --------------------------------------------------------------------------- base classifiers
def fit_tfidf_svm(
    train_texts: Sequence[str],
    y_train: np.ndarray,
    C: float = 0.5,
) -> Tuple[TfidfVectorizer, TfidfVectorizer, LinearSVC, np.ndarray]:
    w = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=60000)
    c = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True, max_features=80000)
    X = sparse.hstack([w.fit_transform(train_texts), c.fit_transform(train_texts)]).tocsr()
    labs, yi = np.unique(y_train, return_inverse=True)
    clf = LinearSVC(C=C, class_weight="balanced", random_state=42)
    clf.fit(X, yi)
    return w, c, clf, labs


def predict_tfidf_svm(
    model_tuple: Tuple[TfidfVectorizer, TfidfVectorizer, LinearSVC, np.ndarray],
    texts: Sequence[str],
    binary_pos: Optional[str] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    w, c, clf, labs = model_tuple
    X = sparse.hstack([w.transform(texts), c.transform(texts)]).tocsr()
    preds = labs[clf.predict(X)]
    scores = None
    if binary_pos is not None and len(labs) == 2:
        raw_dec = clf.decision_function(X)
        scores = raw_dec if labs[1] == binary_pos else -raw_dec
    return preds, scores


def make_xgb(
    n_classes: int,
    y_int: np.ndarray,
    n_jobs: int = 4,
    seed: int = 42,
    scale_pos_weight: Optional[float] = 1.0,
) -> XGBClassifier:
    if n_classes == 2:
        if scale_pos_weight is None:
            n_pos = max(int((y_int == 1).sum()), 1)
            n_neg = max(int((y_int == 0).sum()), 1)
            spw = float(n_neg / n_pos)
        else:
            spw = float(scale_pos_weight)
        return XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.5,
            max_bin=64,
            scale_pos_weight=spw,
            tree_method="hist",
            eval_metric="logloss",
            n_jobs=n_jobs,
            random_state=seed,
        )
    return XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.5,
        max_bin=64,
        tree_method="hist",
        eval_metric="mlogloss",
        n_jobs=n_jobs,
        random_state=seed,
    )


def compute_sample_weights(y_int: np.ndarray) -> np.ndarray:
    """Balanced class sample weights for multiclass XGBoost."""
    counts = np.bincount(y_int)
    n = len(y_int)
    k = len(counts)
    w_cls = n / (k * np.maximum(counts, 1))
    return w_cls[y_int].astype(np.float32)


def fit_dense_clf(
    X_train: np.ndarray,
    y_train: np.ndarray,
    kind: str = "xgb",
    n_jobs: int = 4,
    seed: int = 42,
):
    labs, yi = np.unique(y_train, return_inverse=True)
    if kind == "lr":
        clf = LogisticRegression(
            C=1.0,
            class_weight="balanced",
            max_iter=1000,
            random_state=seed,
        )
        clf.fit(X_train, yi)
    elif kind == "xgb":
        clf = make_xgb(len(labs), yi, n_jobs=n_jobs, seed=seed)
        if len(labs) > 2:
            clf.fit(X_train, yi, sample_weight=compute_sample_weights(yi))
        else:
            clf.fit(X_train, yi)
    else:
        raise ValueError(f"Unknown dense clf kind: {kind}")
    return clf, labs


def predict_dense_clf(
    model_tuple,
    X_test: np.ndarray,
    binary_pos: Optional[str] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    clf, labs = model_tuple
    proba = clf.predict_proba(X_test)
    preds = labs[proba.argmax(axis=1)]
    scores = None
    if binary_pos is not None and len(labs) == 2:
        pos_idx = int(np.where(labs == binary_pos)[0][0])
        scores = proba[:, pos_idx]
    return preds, scores


# --------------------------------------------------------------------------- MIDE model
class MIDEClassifier:
    """Marker-Invariant Debt Extraction (MIDE) classifier.

    Reusable across standalone comment detection and downstream Diff-Context Fusion:
      - `mode="dropout"`: single-view model trained with counterfactual marker-dropout
        probability `p_dropout` (plus optional marker-free lexical-intent features).
      - `mode="dual_view_train"`: single model trained on BOTH original and marker-stripped
        views (2x views for marker-bearing comments) + optional intent features.
      - `mode="mide_dual"`: Dual-Branch Calibrated Fusion:
          * Branch 1 (Full-Text Branch f_full): trained with counterfactual marker-dropout
            (`p_dropout=0.50`) on `[emb(x), intent(x)]`, calibrated via Platt sigmoid.
          * Branch 2 (Marker-Invariant Branch f_inv): trained strictly on marker-stripped
            views `[emb(strip_markers(x)), intent(strip_markers(x))]`, calibrated via Platt sigmoid.
          * At inference: fuses calibrated `p_full(x_orig)` and `p_inv(strip_markers(x))`
            using either weighted average (`fusion="weighted"`), noisy-OR (`fusion="noisy_or"`),
            or max (`fusion="max"`), with threshold calibrated on training OOF probabilities
            (or fixed at 0.50 when `tune_threshold=False`).

    Also exposes `extract_fusion_features(texts)` returning a compact feature matrix
    `[p_full, p_inv, p_fused, intent_features(16)]` so a downstream Diff-Context Fusion
    model can directly combine MIDE signals with PR/diff code-context features.
    """

    def __init__(
        self,
        cache: EmbeddingCache,
        encoders: Sequence[str] = ("BAAI/bge-small-en-v1.5",),
        clf_kind: str = "xgb",
        mode: str = "mide_dual",
        p_dropout: float = 0.50,
        use_intent_features: bool = True,
        fusion: str = "weighted",
        inv_weight: float = 0.65,
        threshold: float = 0.50,
        calibrate: bool = True,
        n_jobs: int = 4,
        seed: int = 42,
    ):
        self.cache = cache
        self.encoders = tuple(encoders)
        self.clf_kind = clf_kind
        self.mode = mode
        self.p_dropout = float(p_dropout)
        self.use_intent_features = use_intent_features
        self.fusion = fusion
        self.inv_weight = float(inv_weight)
        self.threshold = float(threshold)
        self.calibrate = calibrate
        self.n_jobs = n_jobs
        self.seed = seed

        self.scaler_full_: Optional[StandardScaler] = None
        self.scaler_inv_: Optional[StandardScaler] = None
        self.clf_full_ = None
        self.clf_inv_ = None
        self.classes_: Optional[np.ndarray] = None

    def _embed_concat(self, texts: Sequence[str]) -> np.ndarray:
        parts = [self.cache.get(texts, m, verbose=False) for m in self.encoders]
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
            X_int_s = scaler.fit_transform(X_int).astype(np.float32)
        else:
            assert scaler is not None
            X_int_s = scaler.transform(X_int).astype(np.float32)
        return np.hstack([X_emb, X_int_s]).astype(np.float32, copy=False), scaler

    def _make_base_estimator(self, n_classes: int, y_int: np.ndarray, seed: int):
        if self.clf_kind == "lr":
            return LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=seed)
        if self.clf_kind == "xgb":
            return make_xgb(n_classes, y_int, n_jobs=self.n_jobs, seed=seed)
        raise ValueError(f"Unsupported clf_kind={self.clf_kind}")

    def _fit_one(self, X: np.ndarray, y_int: np.ndarray, n_classes: int, seed: int):
        base = self._make_base_estimator(n_classes, y_int, seed)
        if self.calibrate:
            # 3-fold Platt sigmoid calibration (fast & well-calibrated probabilities for fusion)
            cal = CalibratedClassifierCV(base, method="sigmoid", cv=3)
            if self.clf_kind == "xgb" and n_classes > 2:
                cal.fit(X, y_int, sample_weight=compute_sample_weights(y_int))
            else:
                cal.fit(X, y_int)
            return cal
        if self.clf_kind == "xgb" and n_classes > 2:
            base.fit(X, y_int, sample_weight=compute_sample_weights(y_int))
        else:
            base.fit(X, y_int)
        return base

    def _apply_dropout(self, texts: Sequence[str], p: float, rng: np.random.Generator) -> List[str]:
        if p <= 0.0:
            return list(texts)
        if p >= 1.0:
            return [strip_markers(t) for t in texts]
        drop_flags = rng.random(len(texts)) < p
        return [strip_markers(t) if d else t for t, d in zip(texts, drop_flags)]

    def fit(self, texts: Sequence[str], y: Sequence) -> "MIDEClassifier":
        texts = list(texts)
        y_arr = np.asarray(y)
        self.classes_, yi = np.unique(y_arr, return_inverse=True)
        n_cls = len(self.classes_)
        rng = np.random.default_rng(self.seed)

        if self.mode == "dropout":
            tr_texts = self._apply_dropout(texts, self.p_dropout, rng)
            X, self.scaler_full_ = self._build_X(tr_texts, fit_scaler=True)
            self.clf_full_ = self._fit_one(X, yi, n_cls, self.seed)
        elif self.mode == "dual_view_train":
            # Include original view + marker-stripped view for every comment that has a marker
            aug_texts = list(texts)
            aug_y = list(yi)
            for t, lbl in zip(texts, yi):
                ts = strip_markers(t)
                if ts != t:
                    aug_texts.append(ts)
                    aug_y.append(lbl)
            X, self.scaler_full_ = self._build_X(aug_texts, fit_scaler=True)
            self.clf_full_ = self._fit_one(X, np.asarray(aug_y, dtype=np.int64), n_cls, self.seed)
        elif self.mode == "mide_dual":
            # Branch 1: counterfactual marker-dropout full-text branch
            tr_drop = self._apply_dropout(texts, self.p_dropout, rng)
            X_full, self.scaler_full_ = self._build_X(tr_drop, fit_scaler=True)
            self.clf_full_ = self._fit_one(X_full, yi, n_cls, self.seed)

            # Branch 2: strictly marker-invariant semantic+intent branch
            tr_strip = [strip_markers(t) for t in texts]
            X_inv, self.scaler_inv_ = self._build_X(tr_strip, fit_scaler=True)
            self.clf_inv_ = self._fit_one(X_inv, yi, n_cls, self.seed + 101)
        else:
            raise ValueError(f"Unknown MIDE mode: {self.mode}")
        return self

    def _fuse_binary_probs(self, p_full: np.ndarray, p_inv: np.ndarray) -> np.ndarray:
        if self.fusion == "weighted":
            return (1.0 - self.inv_weight) * p_full + self.inv_weight * p_inv
        if self.fusion == "max":
            return np.maximum(p_full, p_inv)
        if self.fusion == "noisy_or":
            return 1.0 - (1.0 - p_full) * (1.0 - p_inv)
        raise ValueError(f"Unknown fusion={self.fusion}")

    def predict_branch_proba(self, texts: Sequence[str]) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        texts = list(texts)
        X_full, _ = self._build_X(texts, scaler=self.scaler_full_, fit_scaler=False)
        p_full = self.clf_full_.predict_proba(X_full)
        if self.mode != "mide_dual":
            return p_full, None
        stripped = [strip_markers(t) for t in texts]
        X_inv, _ = self._build_X(stripped, scaler=self.scaler_inv_, fit_scaler=False)
        p_inv = self.clf_inv_.predict_proba(X_inv)
        return p_full, p_inv

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        p_full, p_inv = self.predict_branch_proba(texts)
        if p_inv is None:
            return p_full
        if len(self.classes_) == 2:
            pos_fused = self._fuse_binary_probs(p_full[:, 1], p_inv[:, 1])
            return np.column_stack([1.0 - pos_fused, pos_fused])
        # Multiclass: weighted linear probability blend
        return (1.0 - self.inv_weight) * p_full + self.inv_weight * p_inv

    def predict(self, texts: Sequence[str], binary_pos: Optional[str] = None) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        proba = self.predict_proba(texts)
        if binary_pos is not None and len(self.classes_) == 2:
            pos_idx = int(np.where(self.classes_ == binary_pos)[0][0])
            neg_idx = 1 - pos_idx
            scores = proba[:, pos_idx]
            preds = np.where(scores >= self.threshold, self.classes_[pos_idx], self.classes_[neg_idx])
            return preds, scores
        preds = self.classes_[proba.argmax(axis=1)]
        return preds, None

    def extract_fusion_features(self, texts: Sequence[str], binary_pos: str = "SATD") -> Dict[str, np.ndarray]:
        """Return compact MIDE feature bundle for downstream Diff-Context Fusion."""
        p_full, p_inv = self.predict_branch_proba(texts)
        pos_idx = int(np.where(self.classes_ == binary_pos)[0][0])
        pf = p_full[:, pos_idx].astype(np.float32)
        pi = p_inv[:, pos_idx].astype(np.float32) if p_inv is not None else pf.copy()
        pfused = self._fuse_binary_probs(pf, pi).astype(np.float32) if p_inv is not None else pf.copy()
        intent = extract_lexical_intent_features(texts)
        return {
            "p_full": pf,
            "p_inv": pi,
            "p_fused": pfused,
            "intent_features": intent,
            "intent_feature_names": np.array(INTENT_FEATURE_NAMES),
        }
