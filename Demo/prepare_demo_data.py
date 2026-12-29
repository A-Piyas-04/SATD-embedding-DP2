"""Rebuild Demo/data/issue_demo_sample_1000.parquet from the real issue dataset.

Default source (Musaddiq / V2 applied pipeline):
  ../../issue_202608272234.parquet
  or set SATD_ISSUE_PARQUET
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

DEMO_DIR = Path(__file__).resolve().parent
OUT = DEMO_DIR / "data" / "issue_demo_sample_1000.parquet"
DEFAULT_SRC = DEMO_DIR.parent.parent / "issue_202608272234.parquet"


def main() -> None:
    src = Path(os.environ.get("SATD_ISSUE_PARQUET", DEFAULT_SRC))
    if not src.is_file():
        raise FileNotFoundError(
            f"Full issue parquet not found: {src}\n"
            "Download issue_202608272234.parquet or set SATD_ISSUE_PARQUET."
        )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(src, columns=["ID", "Title", "Description"])
    sample = df.iloc[:1000].copy()
    sample["Title"] = sample["Title"].fillna("")
    sample["Description"] = sample["Description"].fillna("")
    sample.to_parquet(OUT, index=False)
    (OUT.parent / "SOURCE.txt").write_text(
        "Source: issue_202608272234.parquet (Musaddiq / V2 applied issue dataset)\n"
        "Slice: first 1000 rows (ID, Title, Description) — real data, not synthetic\n"
        f"Full file: {src}\n"
        f"Rows in slice: {len(sample)}\n",
        encoding="utf-8",
    )
    print(f"Wrote {OUT} ({len(sample)} rows) from {src}")


if __name__ == "__main__":
    main()
