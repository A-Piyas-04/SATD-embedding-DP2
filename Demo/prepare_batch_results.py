"""Build Demo/data/issue_demo_batch_results.parquet (instant batch for Gradio).

This is the NEW demo plan:
  - Do the slow Qwen3 embedding ONCE on a GPU (Kaggle T4 recommended)
  - Save final labels for the real 1000-issue slice
  - Gradio batch 200/500/1000 then finishes in <1 second (no live encode)

Usage (Kaggle GPU T4, or any CUDA machine):
  1. Upload Demo/data/issue_demo_sample_1000.parquet
  2. Upload Demo/models/*.joblib (issue qwen3 xgboost heads)
  3. python prepare_batch_results.py

Then copy issue_demo_batch_results.parquet into Demo/data/ on the laptop.
"""

from __future__ import annotations

import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

from satd_infer import (
    CATEGORIZATION_LABELS,
    EMBED_MODEL_ID,
    IDENTIFICATION_LABELS,
    MAX_INPUT_CHARS,
    MAX_SEQ_LENGTH,
    SatdClassifier,
    default_batch_data_path,
    default_batch_results_path,
    default_model_dir,
)

BATCH_SIZE = 64  # raise on GPU if memory allows


def main() -> None:
    data_path = default_batch_data_path()
    out_path = default_batch_results_path()
    model_dir = default_model_dir()

    if not data_path.is_file():
        raise FileNotFoundError(f"Missing {data_path}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device}")
    if device == "cpu":
        print(
            "WARNING: CPU will be slow (many minutes). Prefer Kaggle GPU T4. "
            "Continuing anyway…"
        )

    df = pd.read_parquet(data_path, columns=["ID", "Title", "Description"])
    df["Title"] = df["Title"].fillna("").astype(str)
    df["Description"] = df["Description"].fillna("").astype(str)
    texts = []
    for t, d in zip(df["Title"], df["Description"]):
        text = f"{t} {d}".strip()
        texts.append(text[:MAX_INPUT_CHARS] if len(text) > MAX_INPUT_CHARS else text)

    print(f"Rows: {len(texts)}  Loading {EMBED_MODEL_ID}…")
    model = SentenceTransformer(
        EMBED_MODEL_ID,
        device=device,
        model_kwargs={"torch_dtype": torch.float16} if device == "cuda" else {},
    )
    model.max_seq_length = MAX_SEQ_LENGTH
    model.eval()

    order = np.argsort([len(t) for t in texts], kind="stable")
    emb = np.empty((len(texts), 1024), dtype=np.float32)
    t0 = time.perf_counter()
    with torch.inference_mode():
        for start in range(0, len(texts), BATCH_SIZE):
            idx = order[start : start + BATCH_SIZE]
            batch = [texts[i] for i in idx]
            chunk = model.encode(
                batch,
                batch_size=len(batch),
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            emb[idx] = np.asarray(chunk, dtype=np.float32)
            done = min(start + BATCH_SIZE, len(texts))
            elapsed = time.perf_counter() - t0
            print(
                f"  embed {done}/{len(texts)}  {elapsed:.0f}s  "
                f"({done / max(elapsed, 1e-9):.1f} rows/s)",
                flush=True,
            )

    print("Loading XGBoost heads…")
    clf = SatdClassifier(model_dir=model_dir, use_fp16=device == "cuda")
    clf.load_heads()
    idents, cats, finals = clf.classify_embeddings_batch(emb)

    out = pd.DataFrame(
        {
            "ID": df["ID"].values,
            "Title": df["Title"].values,
            "Description": df["Description"].values,
            "Identification": idents,
            "Category": [c if c is not None else "—" for c in cats],
            "Final_label": finals,
        }
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_path, index=False)
    print(f"Wrote {out_path}  ({len(out)} rows) in {time.perf_counter() - t0:.1f}s")
    print(out["Final_label"].value_counts().to_string())
    print("Copy this file into Demo/data/ on the presentation laptop.")


if __name__ == "__main__":
    main()
