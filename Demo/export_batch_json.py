"""One-shot: parquet batch results -> JSON (stdlib-friendly for demo day)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
SRC = HERE / "data" / "issue_demo_batch_results.parquet"
DST = HERE / "data" / "issue_demo_batch_results.json"
COLS = ["ID", "Title", "Identification", "Category", "Final_label"]


def main() -> int:
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else SRC
    dst = Path(sys.argv[2]) if len(sys.argv) > 2 else DST
    print(f"Reading {src} …", flush=True)
    table = pq.read_table(src, columns=COLS)
    print(f"Rows: {table.num_rows}", flush=True)
    rows = []
    cols = {c: table.column(c).to_pylist() for c in COLS}
    for i in range(table.num_rows):
        title = cols["Title"][i]
        rows.append(
            {
                "ID": cols["ID"][i],
                "Title": str(title if title is not None else "")[:80],
                "Identification": cols["Identification"][i],
                "Category": cols["Category"][i],
                "Final_label": cols["Final_label"][i],
            }
        )
    dst.write_text(json.dumps(rows), encoding="utf-8")
    print(f"Wrote {dst} ({dst.stat().st_size} bytes)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
