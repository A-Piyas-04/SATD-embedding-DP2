"""SATD inference used by the Gradio demo.

Matches experiments/04_inference_458k_issues/satd-classifications-optimized V2.ipynb:
  text -> Qwen3-Embedding-0.6B (L2-normalized) -> identification XGBoost
       -> if SATD -> categorization XGBoost
"""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import joblib
import numpy as np

EMBED_MODEL_ID = "Qwen/Qwen3-Embedding-0.6B"
MAX_SEQ_LENGTH = 256
# Soft char cap before tokenize (token cap is MAX_SEQ_LENGTH). Avoids huge issue
# descriptions blowing up RAM during demo batch runs.
MAX_INPUT_CHARS = 1500
DEFAULT_ARTIFACT = "issue"
DEFAULT_BATCH_SIZE = 16

# Trained heads store integer class ids (see Pipeline train notebooks):
#   identification: 0 = Not-SATD, 1 = SATD
#   categorization: LabelEncoder order over C/D, DOC, REQ, TES
IDENTIFICATION_LABELS = {0: "Not-SATD", 1: "SATD"}
CATEGORIZATION_LABELS = {0: "C/D", 1: "DOC", 2: "REQ", 3: "TES"}

# Cue phrases for live highlighting only (not used by the model).
KEYWORD_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("TODO", re.compile(r"\bTODO\b", re.IGNORECASE)),
    ("FIXME", re.compile(r"\bFIXME\b", re.IGNORECASE)),
    ("hack", re.compile(r"\bhack\b", re.IGNORECASE)),
    ("workaround", re.compile(r"\bwork\s*-?around\b", re.IGNORECASE)),
    ("temporary", re.compile(r"\btemporary\b", re.IGNORECASE)),
    ("technical debt", re.compile(r"\btechnical\s+debt\b", re.IGNORECASE)),
    ("design debt", re.compile(r"\bdesign\s+debt\b", re.IGNORECASE)),
    ("no tests", re.compile(r"\bno\s+tests?\b", re.IGNORECASE)),
    ("missing tests", re.compile(r"\bmissing\s+tests?\b", re.IGNORECASE)),
    ("unit tests", re.compile(r"\bunit\s+tests?\b", re.IGNORECASE)),
    ("flaky", re.compile(r"\bflaky\b", re.IGNORECASE)),
    ("test coverage", re.compile(r"\btest\s+coverage\b", re.IGNORECASE)),
    ("outdated docs", re.compile(r"\boutdated\s+docs?\b", re.IGNORECASE)),
    ("documentation", re.compile(r"\bdocumentation\b", re.IGNORECASE)),
    ("README", re.compile(r"\bREADME\b", re.IGNORECASE)),
    ("requirement", re.compile(r"\brequirements?\b", re.IGNORECASE)),
    ("never implemented", re.compile(r"\bnever\s+implemented\b", re.IGNORECASE)),
    ("unfinished", re.compile(r"\bunfinished\b", re.IGNORECASE)),
    ("shortcut", re.compile(r"\bshortcut\b", re.IGNORECASE)),
    ("refactor", re.compile(r"\brefactor\b", re.IGNORECASE)),
]

# Pipeline A issue heads (same filenames as V2)
MODEL_NAMES = {
    "issue": (
        "identification_issue_qwen3_xgboost.joblib",
        "categorization_issue_qwen3_xgboost.joblib",
    ),
    "code_comment": (
        "identification_code_comment_qwen3_xgboost.joblib",
        "categorization_code_comment_qwen3_xgboost.joblib",
    ),
    "commit": (
        "identification_commit_qwen3_xgboost.joblib",
        "categorization_commit_qwen3_xgboost.joblib",
    ),
    "pull_request": (
        "identification_pull_request_qwen3_xgboost.joblib",
        "categorization_pull_request_qwen3_xgboost.joblib",
    ),
}

MODES = ("Title only", "Description only", "Title + Description")


def default_model_dir() -> Path:
    env = os.environ.get("SATD_MODEL_DIR")
    if env:
        return Path(env)
    return Path(__file__).resolve().parent / "models"


def default_batch_data_path() -> Path:
    env = os.environ.get("SATD_DEMO_DATA")
    if env:
        return Path(env)
    return Path(__file__).resolve().parent / "data" / "issue_demo_sample_1000.parquet"


def default_batch_embeddings_path() -> Path:
    """Precomputed Title+Description embeddings for the demo parquet slice."""
    env = os.environ.get("SATD_DEMO_EMBEDDINGS")
    if env:
        return Path(env)
    return (
        Path(__file__).resolve().parent
        / "data"
        / "issue_demo_embeddings_title_desc_1000.npy"
    )


def default_batch_results_path() -> Path:
    """Precomputed classification labels for the demo parquet slice (instant batch)."""
    env = os.environ.get("SATD_DEMO_RESULTS")
    if env:
        return Path(env)
    return (
        Path(__file__).resolve().parent / "data" / "issue_demo_batch_results.parquet"
    )


def default_batch_results_json_path() -> Path:
    """JSON twin of the batch results (preferred: no pyarrow/pandas at demo time)."""
    env = os.environ.get("SATD_DEMO_RESULTS_JSON")
    if env:
        return Path(env)
    return (
        Path(__file__).resolve().parent / "data" / "issue_demo_batch_results.json"
    )


@dataclass
class BatchPredictResult:
    preview: "object"  # pandas.DataFrame
    label_counts: dict[str, int]
    n_rows: int
    mode: str
    embed_seconds: float
    classify_seconds: float
    total_seconds: float
    device: str
    rows_per_second: float
    source_path: str
    used_precomputed_embeddings: bool = False
    used_precomputed_results: bool = False


def find_keyword_cues(text: str) -> list[str]:
    """Return cue labels found in text (order preserved, unique)."""
    found: list[str] = []
    seen: set[str] = set()
    for label, pattern in KEYWORD_PATTERNS:
        if label in seen:
            continue
        if pattern.search(text or ""):
            found.append(label)
            seen.add(label)
    return found


def highlight_keyword_cues(text: str) -> str:
    """HTML with matched cue spans marked (for Gradio Markdown)."""
    if not (text or "").strip():
        return "_No text yet._"

    spans: list[tuple[int, int, str]] = []
    for label, pattern in KEYWORD_PATTERNS:
        for match in pattern.finditer(text):
            spans.append((match.start(), match.end(), label))

    if not spans:
        escaped = (
            text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        )
        return f"<pre style='white-space:pre-wrap;font-family:inherit'>{escaped}</pre>"

    # Prefer longer matches when overlapping
    spans.sort(key=lambda s: (s[0], -(s[1] - s[0])))
    chosen: list[tuple[int, int, str]] = []
    occupied_until = -1
    for start, end, label in spans:
        if start < occupied_until:
            continue
        chosen.append((start, end, label))
        occupied_until = end
    chosen.sort(key=lambda s: s[0])

    parts: list[str] = []
    cursor = 0
    for start, end, _label in chosen:
        parts.append(
            text[cursor:start]
            .replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
        )
        chunk = (
            text[start:end]
            .replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
        )
        parts.append(
            f"<mark style='background:#ffe566;padding:0 2px;border-radius:3px'>{chunk}</mark>"
        )
        cursor = end
    parts.append(
        text[cursor:].replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    )
    return (
        "<pre style='white-space:pre-wrap;font-family:inherit'>"
        + "".join(parts)
        + "</pre>"
    )


@dataclass
class PredictResult:
    text_used: str
    identification: str
    category: Optional[str]
    final_label: str
    embed_seconds: float
    classify_seconds: float
    total_seconds: float
    device: str
    mode: str = "Title + Description"
    identification_probs: dict[str, float] = field(default_factory=dict)
    category_probs: Optional[dict[str, float]] = None
    keyword_cues: list[str] = field(default_factory=list)


class SatdClassifier:
    """Load heads fast; encoder lazily. Batch prefers precomputed embeddings."""

    def __init__(
        self,
        model_dir: Optional[Path] = None,
        artifact: str = DEFAULT_ARTIFACT,
        max_seq_length: int = MAX_SEQ_LENGTH,
        use_fp16: bool = True,
    ):
        self.model_dir = Path(model_dir) if model_dir else default_model_dir()
        self.artifact = artifact
        self.max_seq_length = max_seq_length
        # Detect CUDA lazily in load_encoder() so importing this module stays fast.
        self.use_fp16 = bool(use_fp16)
        self.device = "cpu"
        self.embedder = None
        self.identification_model = None
        self.categorization_model = None
        self._heads_loaded = False
        self._encoder_loaded = False

    @property
    def _loaded(self) -> bool:
        """True when both heads and encoder are ready (single-text path)."""
        return self._heads_loaded and self._encoder_loaded

    def load_heads(self) -> str:
        """Load XGBoost heads only (~seconds). Enough for batch with precomputed emb."""
        if self._heads_loaded:
            return self.status()

        if self.artifact not in MODEL_NAMES:
            raise ValueError(f"Unknown artifact: {self.artifact}")

        ident_name, categ_name = MODEL_NAMES[self.artifact]
        ident_path = self.model_dir / ident_name
        categ_path = self.model_dir / categ_name

        missing = [p for p in (ident_path, categ_path) if not p.is_file()]
        if missing:
            raise FileNotFoundError(
                "Missing model file(s):\n  "
                + "\n  ".join(str(p) for p in missing)
                + f"\n\nPlace Pipeline A .joblib files in:\n  {self.model_dir}\n"
                "Or set SATD_MODEL_DIR to the folder that contains them."
            )

        self.identification_model = joblib.load(ident_path)
        self.categorization_model = joblib.load(categ_path)
        self._heads_loaded = True
        return self.status()

    def load_encoder(self) -> str:
        """Load Qwen3 encoder (slow). Needed only for live single-text classify."""
        if self._encoder_loaded:
            return self.status()
        if not self._heads_loaded:
            self.load_heads()

        import torch
        from sentence_transformers import SentenceTransformer

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.use_fp16 = self.use_fp16 and self.device == "cuda"
        model_kwargs = {"torch_dtype": torch.float16} if self.use_fp16 else {}
        self.embedder = SentenceTransformer(
            EMBED_MODEL_ID,
            device=self.device,
            model_kwargs=model_kwargs if self.device == "cuda" else {},
        )
        self.embedder.max_seq_length = self.max_seq_length
        self.embedder.eval()
        self._encoder_loaded = True
        return self.status()

    def load(self) -> str:
        """Load heads + encoder (full path). Prefer load_heads for fast startup."""
        self.load_heads()
        return self.load_encoder()

    def status(self) -> str:
        if not self._heads_loaded:
            return "Heads not loaded yet."
        parts = [
            f"heads=ready | encoder={'ready' if self._encoder_loaded else 'not loaded (batch OK)'} | ",
            f"device={self.device} | artifact={self.artifact} | ",
            f"id_classes={[IDENTIFICATION_LABELS.get(int(c), c) for c in self.identification_model.classes_]} | ",
            f"cat_classes={[CATEGORIZATION_LABELS.get(int(c), c) for c in self.categorization_model.classes_]}",
        ]
        return "".join(parts)

    def build_text(self, title: str, description: str, mode: str) -> str:
        title = (title or "").strip()
        description = (description or "").strip()
        mode = (mode or "Title + Description").strip()

        if mode == "Title only":
            text = title
        elif mode == "Description only":
            text = description
        else:
            text = f"{title} {description}".strip()
        if len(text) > MAX_INPUT_CHARS:
            return text[:MAX_INPUT_CHARS]
        return text

    @staticmethod
    def _raw_label(value) -> object:
        if hasattr(value, "item"):
            return value.item()
        return value

    def _decode_identification(self, raw) -> str:
        value = self._raw_label(raw)
        if isinstance(value, str):
            key = value.strip()
            if key in {"SATD", "Not-SATD"}:
                return key
            if key in {"0", "1"}:
                return IDENTIFICATION_LABELS[int(key)]
            return key
        try:
            return IDENTIFICATION_LABELS[int(value)]
        except (KeyError, TypeError, ValueError):
            return str(value)

    def _decode_category(self, raw) -> str:
        value = self._raw_label(raw)
        if isinstance(value, str):
            key = value.strip()
            if key in CATEGORIZATION_LABELS.values():
                return key
            if key.isdigit():
                return CATEGORIZATION_LABELS.get(int(key), key)
            return key
        try:
            return CATEGORIZATION_LABELS[int(value)]
        except (KeyError, TypeError, ValueError):
            return str(value)

    def _identification_probs(self, emb: np.ndarray) -> dict[str, float]:
        proba = self.identification_model.predict_proba(emb)[0]
        return {
            IDENTIFICATION_LABELS.get(int(cls), str(cls)): float(p)
            for cls, p in zip(self.identification_model.classes_, proba)
        }

    def _category_probs(self, emb: np.ndarray) -> dict[str, float]:
        proba = self.categorization_model.predict_proba(emb)[0]
        return {
            CATEGORIZATION_LABELS.get(int(cls), str(cls)): float(p)
            for cls, p in zip(self.categorization_model.classes_, proba)
        }

    def classify_embedding(
        self, embedding: np.ndarray
    ) -> tuple[str, Optional[str], str, dict[str, float], Optional[dict[str, float]]]:
        """Two-step classify with probabilities."""
        emb = np.asarray(embedding, dtype=np.float32)
        if emb.ndim == 1:
            emb = emb.reshape(1, -1)

        id_probs = self._identification_probs(emb)
        identification = self._decode_identification(
            self.identification_model.predict(emb)[0]
        )
        if identification == "SATD":
            cat_probs = self._category_probs(emb)
            category = self._decode_category(
                self.categorization_model.predict(emb)[0]
            )
            return identification, category, category, id_probs, cat_probs
        return identification, None, identification, id_probs, None

    def _embed_texts(self, texts: list[str], batch_size: Optional[int] = None) -> np.ndarray:
        import torch

        trimmed = [
            (t[:MAX_INPUT_CHARS] if len(t) > MAX_INPUT_CHARS else t) for t in texts
        ]
        bs = batch_size if batch_size is not None else max(1, len(trimmed))
        with torch.inference_mode():
            return self.embedder.encode(
                trimmed,
                batch_size=bs,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )

    def predict(self, title: str, description: str, mode: str) -> PredictResult:
        if not self._heads_loaded:
            self.load_heads()
        if not self._encoder_loaded:
            self.load_encoder()

        text = self.build_text(title, description, mode)
        if not text:
            raise ValueError("Enter a Title and/or Description before classifying.")

        t0 = time.perf_counter()
        emb = self._embed_texts([text])
        t1 = time.perf_counter()

        identification, category, final_label, id_probs, cat_probs = (
            self.classify_embedding(emb)
        )
        t2 = time.perf_counter()

        return PredictResult(
            text_used=text,
            identification=identification,
            category=category,
            final_label=final_label,
            embed_seconds=t1 - t0,
            classify_seconds=t2 - t1,
            total_seconds=t2 - t0,
            device=self.device,
            mode=mode,
            identification_probs=id_probs,
            category_probs=cat_probs,
            keyword_cues=find_keyword_cues(text),
        )

    def predict_three_modes(
        self, title: str, description: str
    ) -> tuple[list[PredictResult], float]:
        """Classify Title / Description / Both in one embedding batch."""
        if not self._heads_loaded:
            self.load_heads()
        if not self._encoder_loaded:
            self.load_encoder()

        mode_texts: list[tuple[str, str]] = []
        for mode in MODES:
            text = self.build_text(title, description, mode)
            if text:
                mode_texts.append((mode, text))

        if not mode_texts:
            raise ValueError("Enter a Title and/or Description before classifying.")

        texts = [t for _, t in mode_texts]
        t0 = time.perf_counter()
        emb = np.asarray(self._embed_texts(texts), dtype=np.float32)
        t1 = time.perf_counter()

        results: list[PredictResult] = []
        for i, (mode, text) in enumerate(mode_texts):
            identification, category, final_label, id_probs, cat_probs = (
                self.classify_embedding(emb[i])
            )
            results.append(
                PredictResult(
                    text_used=text,
                    identification=identification,
                    category=category,
                    final_label=final_label,
                    embed_seconds=0.0,
                    classify_seconds=0.0,
                    total_seconds=0.0,
                    device=self.device,
                    mode=mode,
                    identification_probs=id_probs,
                    category_probs=cat_probs,
                    keyword_cues=find_keyword_cues(text),
                )
            )
        t2 = time.perf_counter()
        # Attach shared timing to each row for display convenience
        total = t2 - t0
        embed_s = t1 - t0
        classify_s = t2 - t1
        for r in results:
            r.embed_seconds = embed_s
            r.classify_seconds = classify_s
            r.total_seconds = total
        return results, total

    def classify_embeddings_batch(
        self, embeddings: np.ndarray
    ) -> tuple[list[str], list[Optional[str]], list[str]]:
        """Vectorized two-step classify for a batch of embeddings."""
        emb = np.asarray(embeddings, dtype=np.float32)
        if emb.ndim == 1:
            emb = emb.reshape(1, -1)

        id_raw = self.identification_model.predict(emb)
        identifications = [self._decode_identification(x) for x in id_raw]
        categories: list[Optional[str]] = [None] * len(identifications)
        finals: list[str] = list(identifications)

        satd_idx = [i for i, lab in enumerate(identifications) if lab == "SATD"]
        if satd_idx:
            cat_raw = self.categorization_model.predict(emb[satd_idx])
            for j, i in enumerate(satd_idx):
                cat = self._decode_category(cat_raw[j])
                categories[i] = cat
                finals[i] = cat
        return identifications, categories, finals

    def predict_batch(
        self,
        n_rows: int = 200,
        mode: str = "Title + Description",
        data_path: Optional[Path] = None,
        batch_size: Optional[int] = None,
        preview_rows: int = 15,
        progress_callback=None,
        embeddings_path: Optional[Path] = None,
        results_path: Optional[Path] = None,
        random_sample: bool = True,
    ) -> BatchPredictResult:
        """Aggregate labels from the real issue demo slice cache.

        Fast path (demo day): load precomputed labels from
        ``issue_demo_batch_results.json`` / ``.parquet`` — no encoder.

        When ``random_sample`` is True and ``n_rows`` < cache size, draw a
        fresh random subset each call (counts/percents vary; labels stay real).
        """
        import random

        path = Path(data_path) if data_path else default_batch_data_path()
        res_path = (
            Path(results_path) if results_path else default_batch_results_path()
        )
        json_path = default_batch_results_json_path()

        t0 = time.perf_counter()

        def _take_subset(rows_all: list, k: int) -> list:
            k = int(min(max(k, 1), len(rows_all)))
            if not random_sample or k >= len(rows_all):
                return rows_all[:k]
            return random.sample(rows_all, k)

        # -------- Instant path A: JSON (stdlib — safest on low-RAM laptops) --------
        if json_path.is_file():
            if progress_callback is not None:
                progress_callback(0.2, "Loading precomputed batch JSON…")
            import json

            rows_all = json.loads(json_path.read_text(encoding="utf-8"))
            subset = _take_subset(rows_all, n_rows)
            n_rows = len(subset)
            if progress_callback is not None:
                progress_callback(0.8, f"Aggregating {n_rows} labels…")
            counts: dict[str, int] = {}
            for row in subset:
                lab = str(row.get("Final_label", ""))
                counts[lab] = counts.get(lab, 0) + 1
            preview = []
            for row in subset[:preview_rows]:
                preview.append(
                    {
                        "ID": row.get("ID"),
                        "Title": str(row.get("Title") or "")[:80],
                        "Identification": row.get("Identification"),
                        "Category": row.get("Category"),
                        "Final_label": row.get("Final_label"),
                    }
                )
            total = time.perf_counter() - t0
            if progress_callback is not None:
                progress_callback(1.0, f"Done — {n_rows} rows in {total:.2f}s")
            return BatchPredictResult(
                preview=preview,
                label_counts=counts,
                n_rows=n_rows,
                mode=mode,
                embed_seconds=0.0,
                classify_seconds=total,
                total_seconds=total,
                device=(
                    "cached-results-json-random"
                    if random_sample and n_rows < len(rows_all)
                    else "cached-results-json"
                ),
                rows_per_second=n_rows / max(total, 1e-9),
                source_path=str(json_path),
                used_precomputed_embeddings=False,
                used_precomputed_results=True,
            )

        # -------- Instant path B: parquet via pyarrow --------
        if res_path.is_file():
            if progress_callback is not None:
                progress_callback(0.2, "Loading precomputed batch results…")
            import pyarrow.parquet as pq

            table = pq.read_table(res_path)
            need = ["ID", "Title", "Identification", "Category", "Final_label"]
            missing_cols = [c for c in need if c not in table.column_names]
            if missing_cols:
                raise ValueError(f"Results file missing columns: {missing_cols}")
            rows_all = [
                {
                    "ID": table.column("ID")[i].as_py(),
                    "Title": table.column("Title")[i].as_py(),
                    "Identification": table.column("Identification")[i].as_py(),
                    "Category": table.column("Category")[i].as_py(),
                    "Final_label": table.column("Final_label")[i].as_py(),
                }
                for i in range(table.num_rows)
            ]
            subset = _take_subset(rows_all, n_rows)
            n_rows = len(subset)
            if progress_callback is not None:
                progress_callback(0.8, f"Aggregating {n_rows} labels…")
            counts = {}
            for row in subset:
                lab = str(row.get("Final_label", ""))
                counts[lab] = counts.get(lab, 0) + 1
            preview = []
            for row in subset[:preview_rows]:
                title = str(row.get("Title") or "")[:80]
                preview.append(
                    {
                        "ID": row.get("ID"),
                        "Title": title,
                        "Identification": row.get("Identification"),
                        "Category": row.get("Category"),
                        "Final_label": row.get("Final_label"),
                    }
                )
            total = time.perf_counter() - t0
            if progress_callback is not None:
                progress_callback(1.0, f"Done — {n_rows} rows in {total:.2f}s")
            return BatchPredictResult(
                preview=preview,
                label_counts=counts,
                n_rows=n_rows,
                mode=mode,
                embed_seconds=0.0,
                classify_seconds=total,
                total_seconds=total,
                device=(
                    "cached-results-random"
                    if random_sample and n_rows < len(rows_all)
                    else "cached-results"
                ),
                rows_per_second=n_rows / max(total, 1e-9),
                source_path=str(res_path),
                used_precomputed_embeddings=False,
                used_precomputed_results=True,
            )

        # -------- Slower paths: need heads (+ emb cache or live encode) --------
        import pandas as pd

        if not self._heads_loaded:
            self.load_heads()

        if not path.is_file():
            raise FileNotFoundError(
                f"Demo batch data not found: {path}\n"
                "And no results cache at "
                f"{default_batch_results_path()}.\n"
                "Run prepare_batch_results.py on GPU/Kaggle once."
            )

        df = pd.read_parquet(path, columns=["ID", "Title", "Description"])
        n_rows = int(min(max(n_rows, 1), len(df)))
        df = df.iloc[:n_rows].copy()
        df["Title"] = df["Title"].fillna("").astype(str)
        df["Description"] = df["Description"].fillna("").astype(str)

        emb_path = (
            Path(embeddings_path) if embeddings_path else default_batch_embeddings_path()
        )
        used_precomputed = False
        embed_seconds = 0.0

        if mode == "Title + Description" and emb_path.is_file():
            all_emb = np.load(emb_path)
            if all_emb.shape[0] < n_rows:
                raise ValueError(
                    f"Embeddings file has {all_emb.shape[0]} rows but need {n_rows}."
                )
            emb = np.asarray(all_emb[:n_rows], dtype=np.float32)
            used_precomputed = True
            if progress_callback is not None:
                progress_callback(0.4, f"Loaded precomputed embeddings ({n_rows})")
        else:
            raise FileNotFoundError(
                "Live CPU embedding is too slow for demo day.\n"
                f"Missing results cache: {default_batch_results_path()}\n"
                "Create it once with GPU (Kaggle T4):\n"
                "  python prepare_batch_results.py\n"
                "Then batch 200/500/1000 finishes in under a second."
            )

        if progress_callback is not None:
            progress_callback(0.85, "Running XGBoost…")
        tc0 = time.perf_counter()
        idents, cats, finals = self.classify_embeddings_batch(emb)
        classify_seconds = time.perf_counter() - tc0
        total = time.perf_counter() - t0

        df = df.reset_index(drop=True)
        df["Identification"] = idents
        df["Category"] = [c if c is not None else "—" for c in cats]
        df["Final_label"] = finals

        counts = {}
        for lab in df["Final_label"].tolist():
            counts[str(lab)] = counts.get(str(lab), 0) + 1
        preview = df.head(preview_rows)[
            ["ID", "Title", "Identification", "Category", "Final_label"]
        ].copy()
        preview["Title"] = preview["Title"].astype(str).str.slice(0, 80)

        if progress_callback is not None:
            progress_callback(1.0, f"Done — {n_rows} rows in {total:.2f}s")

        return BatchPredictResult(
            preview=preview,
            label_counts=counts,
            n_rows=n_rows,
            mode=mode,
            embed_seconds=embed_seconds,
            classify_seconds=classify_seconds,
            total_seconds=total,
            device="cpu(heads)+cached-emb" if used_precomputed else self.device,
            rows_per_second=n_rows / max(total, 1e-9),
            source_path=str(path),
            used_precomputed_embeddings=used_precomputed,
            used_precomputed_results=False,
        )
