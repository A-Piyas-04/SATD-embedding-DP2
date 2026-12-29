"""Smoke-test fast heads load + batch with precomputed embeddings."""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from satd_infer import (  # noqa: E402
    SatdClassifier,
    default_batch_data_path,
    default_batch_embeddings_path,
)


def main() -> None:
    t0 = time.perf_counter()
    clf = SatdClassifier(use_fp16=False)
    print(clf.load_heads())
    print(f"heads load: {time.perf_counter() - t0:.2f}s")

    data = default_batch_data_path()
    emb = default_batch_embeddings_path()
    print("data", data.is_file(), "emb", emb.is_file(), emb)

    if not emb.is_file():
        print("MISSING embeddings — run: python prepare_embeddings.py")
        return

    b = clf.predict_batch(n_rows=200, embeddings_path=emb)
    print(
        f"batch200: {b.total_seconds:.3f}s  rps={b.rows_per_second:.0f}  "
        f"precomputed={b.used_precomputed_embeddings}  counts={b.label_counts}"
    )
    b2 = clf.predict_batch(n_rows=1000, embeddings_path=emb)
    print(
        f"batch1000: {b2.total_seconds:.3f}s  rps={b2.rows_per_second:.0f}  "
        f"counts={b2.label_counts}"
    )
    print("OK")


if __name__ == "__main__":
    main()
