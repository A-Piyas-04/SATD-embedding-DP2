"""Precompute Qwen3 embeddings for Demo/data/issue_demo_sample_1000.parquet.

Run once before the presentation (can take several minutes). After this exists,
batch 200/500/1000 in the Gradio UI finishes in seconds (XGBoost only).

  python prepare_embeddings.py
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

from satd_infer import (
    EMBED_MODEL_ID,
    MAX_INPUT_CHARS,
    MAX_SEQ_LENGTH,
    default_batch_data_path,
    default_batch_embeddings_path,
)

BATCH_SIZE = 16


def main() -> None:
    data_path = default_batch_data_path()
    out_path = default_batch_embeddings_path()
    if not data_path.is_file():
        raise FileNotFoundError(f"Missing {data_path} — run prepare_demo_data.py first.")

    df = pd.read_parquet(data_path, columns=["Title", "Description"])
    texts = []
    for t, d in zip(df["Title"].fillna("").astype(str), df["Description"].fillna("").astype(str)):
        text = f"{t} {d}".strip()
        if len(text) > MAX_INPUT_CHARS:
            text = text[:MAX_INPUT_CHARS]
        texts.append(text)

    print(f"Rows: {len(texts)}")
    print(f"Loading {EMBED_MODEL_ID} …")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(EMBED_MODEL_ID, device=device)
    model.max_seq_length = MAX_SEQ_LENGTH
    model.eval()

    # Length-sorted for less padding waste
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
                f"  {done}/{len(texts)}  {elapsed:.0f}s  "
                f"({done / max(elapsed, 1e-9):.1f} rows/s)",
                flush=True,
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path, emb)
    print(f"Wrote {out_path} shape={emb.shape} in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
