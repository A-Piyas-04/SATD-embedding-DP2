"""Build Demo/data/sample_cache.json from existing Pipeline A batch results.

No Qwen3 / Torch — reuses labels already produced offline (Kaggle).
Joins descriptions from issue_demo_sample_1000.parquet when available.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
RESULTS_JSON = DATA / "issue_demo_batch_results.json"
SAMPLE_PARQUET = DATA / "issue_demo_sample_1000.parquet"
OUT = DATA / "sample_cache.json"

# Balanced demo set: 2 of each final label
WANT = [("Not-SATD", 2), ("C/D", 2), ("TES", 2), ("DOC", 2), ("REQ", 2)]

BUTTON_HINT = {
    "Not-SATD": "Not-SATD",
    "C/D": "SATD -> C/D",
    "TES": "SATD -> TES",
    "DOC": "SATD -> DOC",
    "REQ": "SATD -> REQ",
}


def _load_descriptions(ids: set) -> dict:
    """ID -> Description from the real sample parquet (pyarrow only)."""
    if not SAMPLE_PARQUET.is_file():
        print(f"No {SAMPLE_PARQUET.name} — titles only.", flush=True)
        return {}
    import pyarrow.parquet as pq

    print(f"Reading descriptions from {SAMPLE_PARQUET.name}…", flush=True)
    table = pq.read_table(SAMPLE_PARQUET, columns=["ID", "Description"])
    out = {}
    id_col = table.column("ID").to_pylist()
    desc_col = table.column("Description").to_pylist()
    for i, rid in enumerate(id_col):
        if rid in ids:
            out[rid] = "" if desc_col[i] is None else str(desc_col[i])
    print(f"Matched descriptions: {len(out)}", flush=True)
    return out


def main() -> int:
    if not RESULTS_JSON.is_file():
        raise SystemExit(f"Missing {RESULTS_JSON} — export batch JSON first.")

    rows = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    by: dict[str, list] = defaultdict(list)
    for r in rows:
        by[str(r.get("Final_label", ""))].append(r)

    picks = []
    for lab, n in WANT:
        cand = sorted(
            by.get(lab, []),
            key=lambda r: len(str(r.get("Title") or "")),
            reverse=True,
        )
        if len(cand) < n:
            print(f"WARNING: only {len(cand)} rows for {lab}", flush=True)
        picks.extend(cand[:n])

    ids = {r["ID"] for r in picks}
    descs = _load_descriptions(ids)

    samples = []
    for i, r in enumerate(picks, start=1):
        rid = r["ID"]
        title = str(r.get("Title") or "")
        # Prefer full title from parquet join if we only have truncated — results JSON
        # already stores title (may be truncated to 80 in export). Use as-is.
        desc = descs.get(rid, "")
        final = str(r.get("Final_label") or "")
        ident = str(r.get("Identification") or "")
        cat = r.get("Category")
        if cat is None or str(cat) in ("", "None", "—"):
            cat = None
        else:
            cat = str(cat)
        hint = BUTTON_HINT.get(final, final)
        samples.append(
            {
                "sample_id": i,
                "issue_id": rid,
                "button": f"{i} · {hint}",
                "title": title,
                "description": desc[:1500],
                "mode": "Title + Description",
                "identification": ident,
                "category": cat,
                "final_label": final,
                "source": "Pipeline A offline cache (same models as batch)",
            }
        )

    OUT.write_text(json.dumps({"samples": samples}, indent=2), encoding="utf-8")
    print(f"Wrote {OUT} ({len(samples)} samples)", flush=True)
    for s in samples:
        print(f"  {s['button']}  id={s['issue_id']}  {s['title'][:50]}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
