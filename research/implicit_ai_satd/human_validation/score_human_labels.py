#!/usr/bin/env python3
"""
score_human_labels.py
=====================
One-command CLI scorer for the blinded 240-item two-rater SATD human validation kit.

Usage:
  # Score two completed rater workbooks against the secret answer key:
  python score_human_labels.py \
      --rater1 rater1.xlsx \
      --rater2 rater2.xlsx \
      --key _ANSWER_KEY_DO_NOT_SHARE.csv \
      [--adjudicated adjudicated.xlsx] \
      [--out-json human_validation_results.json] \
      [--out-disagreements disagreements_for_adjudication.xlsx]

  # Verify the full pipeline with an ephemeral in-memory/tempdir self-test:
  python score_human_labels.py --selftest

Computes:
  - Row & SHA-256 text integrity checks + label consistency checks
  - Overall & per-stratum Raw Agreement %, Cohen's kappa (+ 95% CI), Gwet's AC1
  - Confusion matrices (3x3 is_satd_label & 8x8 debt_type)
  - Precision per stratum, per archetype, per agent, and Test vs Prod files with Wilson 95% CIs
  - Optional blinded disagreement workbook for consensus adjudication
  - Ready-to-paste IEEEtran LaTeX table rows
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
import pandas as pd
from sklearn.metrics import cohen_kappa_score

DEFAULT_DIR = Path(__file__).resolve().parent
DEFAULT_KEY = DEFAULT_DIR / "_ANSWER_KEY_DO_NOT_SHARE.csv"
DEFAULT_TEMPLATE = DEFAULT_DIR / "rater_sheet_blind_v2.xlsx"

VALID_SATD = ("YES", "NO", "UNSURE")
VALID_DEBT_TYPES = (
    "C/D",
    "REQ",
    "TES",
    "DOC",
    "DEP/COMPAT",
    "INFRA/SEC",
    "DEFECT",
    "NOT-SATD",
)
STRATA_ORDER = ("ai_explicit", "ai_implicit", "human_explicit", "human_implicit")
STRATA_DISPLAY = {
    "ai_explicit": "AI Explicit",
    "ai_implicit": "AI Implicit",
    "human_explicit": "Human Explicit",
    "human_implicit": "Human Implicit",
}


def sanitize_excel_string(s: str) -> str:
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", str(s or ""))
    if cleaned and cleaned[0] in ("=", "+", "-", "@"):
        cleaned = "'" + cleaned
    return cleaned


def text_hash16(s: str) -> str:
    # Excel strips leading apostrophe used as formula escape on cell read; check both forms
    return hashlib.sha256(str(s or "").encode("utf-8")).hexdigest()[:16]


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def prop_dict(k: int, n: int) -> dict[str, Any]:
    lo, hi = wilson_ci(k, n)
    p = (k / n) if n > 0 else 0.0
    return {
        "k": int(k),
        "n": int(n),
        "pct": round(100.0 * p, 2),
        "ci95_pct": [round(100.0 * lo, 2), round(100.0 * hi, 2)],
    }


def cohen_kappa_with_ci(
    y1: list[str], y2: list[str], labels: list[str]
) -> dict[str, Any]:
    """
    Exact Cohen's kappa + Fleiss-Cohen-Everitt (1969) asymptotic 95% CI
    + Gwet's AC1 (robust to high-prevalence paradox) + raw agreement %.
    """
    n = len(y1)
    if n == 0:
        return {
            "n": 0,
            "raw_agreement_pct": None,
            "cohen_kappa": None,
            "cohen_kappa_ci95": [None, None],
            "gwet_ac1": None,
            "confusion_matrix": {},
        }

    idx = {lbl: i for i, lbl in enumerate(labels)}
    k = len(labels)
    cm = np.zeros((k, k), dtype=int)
    for a, b in zip(y1, y2):
        if a in idx and b in idx:
            cm[idx[a], idx[b]] += 1

    total = int(cm.sum())
    if total == 0:
        return {
            "n": 0,
            "raw_agreement_pct": None,
            "cohen_kappa": None,
            "cohen_kappa_ci95": [None, None],
            "gwet_ac1": None,
            "confusion_matrix": {},
        }

    p_mat = cm / total
    p_o = float(np.trace(p_mat))
    p_row = p_mat.sum(axis=1)
    p_col = p_mat.sum(axis=0)
    p_e = float(np.dot(p_row, p_col))

    if abs(1.0 - p_e) < 1e-12:
        kappa = 1.0 if abs(p_o - 1.0) < 1e-12 else 0.0
        k_lo, k_hi = kappa, kappa
    else:
        kappa = (p_o - p_e) / (1.0 - p_e)
        # Fleiss, Cohen, & Everitt (1969) asymptotic variance of kappa
        term1 = sum(
            p_mat[i, i] * ((1.0 - p_e) - (p_row[i] + p_col[i]) * (1.0 - p_o)) ** 2
            for i in range(k)
        )
        term2 = (1.0 - p_o) ** 2 * sum(
            p_mat[i, j] * (p_col[i] + p_row[j]) ** 2
            for i in range(k)
            for j in range(k)
            if i != j
        )
        term3 = (p_o * p_e - 2.0 * p_e + p_o) ** 2
        var_k = max(0.0, (term1 + term2 - term3) / (total * (1.0 - p_e) ** 4))
        se_k = math.sqrt(var_k)
        z = 1.959963984540054
        k_lo = max(-1.0, kappa - z * se_k)
        k_hi = min(1.0, kappa + z * se_k)

    # Gwet's AC1 (2008)
    active_k = int(((p_row + p_col) > 0).sum())
    if active_k <= 1:
        ac1 = 1.0 if abs(p_o - 1.0) < 1e-12 else 0.0
    else:
        pi_bar = 0.5 * (p_row + p_col)
        p_e_ac1 = float(np.sum(pi_bar * (1.0 - pi_bar)) / (active_k - 1))
        ac1 = (p_o - p_e_ac1) / (1.0 - p_e_ac1) if abs(1.0 - p_e_ac1) > 1e-12 else 1.0

    cm_dict = {
        labels[i]: {labels[j]: int(cm[i, j]) for j in range(k)} for i in range(k)
    }

    return {
        "n": total,
        "raw_agreement_pct": round(100.0 * p_o, 2),
        "cohen_kappa": round(float(kappa), 4),
        "cohen_kappa_ci95": [round(float(k_lo), 4), round(float(k_hi), 4)],
        "gwet_ac1": round(float(ac1), 4),
        "confusion_matrix": cm_dict,
    }


def load_rater_workbook(path: Path, rater_name: str) -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name="Blind_Sample", dtype=str)
    required = ["sample_id", "comment_text", "is_satd_label", "debt_type"]
    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        raise ValueError(f"{rater_name} ({path}) missing columns: {missing_cols}")

    out = pd.DataFrame()
    out["sample_id"] = df["sample_id"].fillna("").str.strip()
    out[f"comment_text_{rater_name}"] = df["comment_text"].fillna("")
    out[f"satd_{rater_name}"] = df["is_satd_label"].fillna("").str.strip().str.upper()
    out[f"dtype_{rater_name}"] = df["debt_type"].fillna("").str.strip().str.upper()
    out[f"notes_{rater_name}"] = (
        df["notes"].fillna("").str.strip() if "notes" in df.columns else ""
    )
    return out


def validate_rater_frame(
    merged: pd.DataFrame, rater_name: str
) -> dict[str, Any]:
    satd_col = f"satd_{rater_name}"
    dtype_col = f"dtype_{rater_name}"
    txt_col = f"comment_text_{rater_name}"

    missing_satd = merged.loc[merged[satd_col] == "", "sample_id"].tolist()
    invalid_satd = merged.loc[
        (merged[satd_col] != "") & (~merged[satd_col].isin(VALID_SATD)), "sample_id"
    ].tolist()
    missing_dtype = merged.loc[merged[dtype_col] == "", "sample_id"].tolist()
    invalid_dtype = merged.loc[
        (merged[dtype_col] != "") & (~merged[dtype_col].isin(VALID_DEBT_TYPES)), "sample_id"
    ].tolist()
    no_with_satd_type = merged.loc[
        (merged[satd_col] == "NO") & (~merged[dtype_col].isin(["NOT-SATD", ""])), "sample_id"
    ].tolist()
    yes_with_not_satd = merged.loc[
        (merged[satd_col] == "YES") & (merged[dtype_col] == "NOT-SATD"), "sample_id"
    ].tolist()

    hash_mismatches = []
    if "text_sha256" in merged.columns:
        for _, r in merged.iterrows():
            expected = str(r["text_sha256"])
            raw = str(r[txt_col])
            h1 = text_hash16(raw)
            h2 = text_hash16(sanitize_excel_string(raw))
            if expected not in (h1, h2):
                hash_mismatches.append(str(r["sample_id"]))

    return {
        "missing_is_satd_label_n": len(missing_satd),
        "missing_is_satd_label_ids": missing_satd[:10],
        "invalid_is_satd_label_n": len(invalid_satd),
        "invalid_is_satd_label_ids": invalid_satd[:10],
        "missing_debt_type_n": len(missing_dtype),
        "invalid_debt_type_n": len(invalid_dtype),
        "inconsistent_NO_with_SATD_dtype_ids": no_with_satd_type,
        "inconsistent_YES_with_NOT_SATD_ids": yes_with_not_satd,
        "text_sha256_mismatch_ids": hash_mismatches,
    }


def score_subset(sub: pd.DataFrame, has_adj: bool) -> dict[str, Any]:
    n = len(sub)
    y1 = sub["satd_r1"].tolist()
    y2 = sub["satd_r2"].tolist()

    irr_3class = cohen_kappa_with_ci(y1, y2, list(VALID_SATD))

    # Binary YES vs NO on mutually decisive items (excluding rows where either rater wrote UNSURE/blank)
    dec = sub[sub["satd_r1"].isin(["YES", "NO"]) & sub["satd_r2"].isin(["YES", "NO"])]
    irr_binary_decisive = cohen_kappa_with_ci(
        dec["satd_r1"].tolist(), dec["satd_r2"].tolist(), ["YES", "NO"]
    )

    # Conservative binary (treating UNSURE as NO)
    y1_bin = ["YES" if x == "YES" else "NO" for x in y1]
    y2_bin = ["YES" if x == "YES" else "NO" for x in y2]
    irr_binary_unsure_as_no = cohen_kappa_with_ci(y1_bin, y2_bin, ["YES", "NO"])

    # Precision metrics with Wilson 95% CIs
    r1_yes = int((sub["satd_r1"] == "YES").sum())
    r2_yes = int((sub["satd_r2"] == "YES").sum())
    both_yes = int(((sub["satd_r1"] == "YES") & (sub["satd_r2"] == "YES")).sum())
    both_no = int(((sub["satd_r1"] == "NO") & (sub["satd_r2"] == "NO")).sum())
    disagree_n = int((sub["satd_r1"] != sub["satd_r2"]).sum())
    either_unsure_n = int(((sub["satd_r1"] == "UNSURE") | (sub["satd_r2"] == "UNSURE")).sum())

    res: dict[str, Any] = {
        "n": int(n),
        "disagreements_n": disagree_n,
        "either_unsure_n": either_unsure_n,
        "irr_3class": irr_3class,
        "irr_binary_mutually_decisive": irr_binary_decisive,
        "irr_binary_unsure_as_no": irr_binary_unsure_as_no,
        "precision": {
            "rater1_yes_of_all": prop_dict(r1_yes, n),
            "rater2_yes_of_all": prop_dict(r2_yes, n),
            "strict_both_yes_of_all": prop_dict(both_yes, n),
            "agreed_yes_of_agreed_decisive": prop_dict(both_yes, both_yes + both_no),
        },
    }

    if has_adj:
        adj_yes = int((sub["satd_adj"] == "YES").sum())
        adj_dec = sub[sub["satd_adj"].isin(["YES", "NO"])]
        res["precision"]["adjudicated_yes_of_all"] = prop_dict(adj_yes, n)
        res["precision"]["adjudicated_yes_of_decisive"] = prop_dict(
            int((adj_dec["satd_adj"] == "YES").sum()), len(adj_dec)
        )

    # 8-class debt_type IRR (all items & mutually agreed YES items)
    dt_all = sub[sub["dtype_r1"].isin(VALID_DEBT_TYPES) & sub["dtype_r2"].isin(VALID_DEBT_TYPES)]
    dt_yes = dt_all[(dt_all["satd_r1"] == "YES") & (dt_all["satd_r2"] == "YES")]
    res["debt_type_irr_all8"] = cohen_kappa_with_ci(
        dt_all["dtype_r1"].tolist(), dt_all["dtype_r2"].tolist(), list(VALID_DEBT_TYPES)
    )
    res["debt_type_irr_on_agreed_satd"] = cohen_kappa_with_ci(
        dt_yes["dtype_r1"].tolist(), dt_yes["dtype_r2"].tolist(), list(VALID_DEBT_TYPES[:-1])
    )
    return res


def export_disagreements(merged: pd.DataFrame, out_path: Path) -> int:
    """Export a blinded workbook of items needing consensus adjudication."""
    mask = (
        (merged["satd_r1"] != merged["satd_r2"])
        | (merged["satd_r1"] == "UNSURE")
        | (merged["satd_r2"] == "UNSURE")
        | ((merged["satd_r1"] == "YES") & (merged["dtype_r1"] != merged["dtype_r2"]))
    )
    dis = merged[mask].copy()

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Disagreements_Blind"
    headers = [
        "sample_id",
        "language",
        "file_is_test",
        "comment_text",
        "rater1_is_satd",
        "rater2_is_satd",
        "rater1_debt_type",
        "rater2_debt_type",
        "rater1_notes",
        "rater2_notes",
        "adjudicated_is_satd",
        "adjudicated_debt_type",
        "adjudication_notes",
    ]
    fill_h = PatternFill("solid", fgColor="1B365D")
    fill_edit = PatternFill("solid", fgColor="FFFBE6")
    font_h = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
    thin = Side(border_style="thin", color="CBD5E1")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)

    for ci, h in enumerate(headers, 1):
        c = ws.cell(row=1, column=ci, value=h)
        c.fill = fill_h
        c.font = font_h
        c.border = border

    for r_idx, (_, r) in enumerate(dis.iterrows(), start=2):
        vals = [
            r["sample_id"],
            r["language"],
            "Yes" if str(r["file_is_test"]).lower() in ("true", "yes", "1") else "No",
            sanitize_excel_string(r["comment_text_r1"]),
            r["satd_r1"],
            r["satd_r2"],
            r["dtype_r1"],
            r["dtype_r2"],
            r["notes_r1"],
            r["notes_r2"],
            "",
            "",
            "",
        ]
        for ci, val in enumerate(vals, 1):
            c = ws.cell(row=r_idx, column=ci, value=val)
            c.border = border
            c.alignment = Alignment(vertical="top", wrap_text=(ci in (4, 9, 10, 13)))
            if ci >= 11:
                c.fill = fill_edit

    ws.freeze_panes = "A2"
    wb.save(out_path)
    return int(len(dis))


def render_latex_tables(report: dict[str, Any], has_adj: bool) -> str:
    lines = []
    lines.append("% === IEEEtran Table: Blinded Human Validation (N=240, Two Independent Raters) ===")
    lines.append(r"\begin{table*}[t]")
    lines.append(r"\centering")
    lines.append(r"\caption{Blinded Two-Rater Human Validation Across Explicit and Implicit SATD Strata ($N=240$).}")
    lines.append(r"\label{tab:human_validation}")
    if has_adj:
        lines.append(r"\begin{tabular}{l r r r r r r r}")
        lines.append(r"\toprule")
        lines.append(
            r"Stratum & $N$ & Agree (\%) & Cohen's $\kappa$ [95\% CI] & Gwet's AC1 & R1 Prec. & R2 Prec. & Adjudicated Prec. [95\% CI] \\"
        )
    else:
        lines.append(r"\begin{tabular}{l r r r r r r r}")
        lines.append(r"\toprule")
        lines.append(
            r"Stratum & $N$ & Agree (\%) & Cohen's $\kappa$ [95\% CI] & Gwet's AC1 & R1 Prec. & R2 Prec. & Consensus Prec. [95\% CI] \\"
        )
    lines.append(r"\midrule")

    def fmt_row(label: str, block: dict[str, Any]) -> str:
        irr = block["irr_3class"]
        k_val = irr["cohen_kappa"]
        k_ci = irr["cohen_kappa_ci95"]
        ac1 = irr["gwet_ac1"]
        agree = irr["raw_agreement_pct"]
        p1 = block["precision"]["rater1_yes_of_all"]["pct"]
        p2 = block["precision"]["rater2_yes_of_all"]["pct"]
        if has_adj:
            pf = block["precision"]["adjudicated_yes_of_all"]
        else:
            pf = block["precision"]["agreed_yes_of_agreed_decisive"]
        k_str = f"{k_val:.2f} [{k_ci[0]:.2f}, {k_ci[1]:.2f}]" if k_val is not None else "--"
        ac1_str = f"{ac1:.2f}" if ac1 is not None else "--"
        ag_str = f"{agree:.1f}\\%" if agree is not None else "--"
        pf_str = f"{pf['pct']:.1f}\\% [{pf['ci95_pct'][0]:.1f}, {pf['ci95_pct'][1]:.1f}]"
        return (
            f"{label} & {block['n']} & {ag_str} & {k_str} & {ac1_str} & "
            f"{p1:.1f}\\% & {p2:.1f}\\% & {pf_str} \\\\"
        )

    for st in STRATA_ORDER:
        lines.append(fmt_row(STRATA_DISPLAY[st], report["by_stratum"][st]))
    lines.append(r"\midrule")
    lines.append(fmt_row(r"\textbf{Overall}", report["overall"]))
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table*}")

    # Debt-type distribution table (using adjudicated if present, else mutually agreed)
    lines.append("")
    lines.append("% === IEEEtran Table: Human-Validated 8-Class Debt-Type Breakdown ===")
    lines.append(r"\begin{table*}[t]")
    lines.append(r"\centering")
    source_lbl = "Adjudicated" if has_adj else "Rater-Agreed"
    lines.append(
        rf"\caption{{{source_lbl} Extended 8-Class Debt-Type Distribution Across Strata (Blind Human Sample, $N=240$).}}"
    )
    lines.append(r"\label{tab:human_debt_types}")
    lines.append(r"\begin{tabular}{l r r r r r r r r r}")
    lines.append(r"\toprule")
    lines.append(
        r"Stratum & $n$ & C/D & REQ & TES & DOC & DEP/COM & INF/SEC & DEFECT & NOT-SATD \\"
    )
    lines.append(r"\midrule")
    for st in STRATA_ORDER:
        dt_dist = report["debt_type_distribution_by_stratum"][st]
        row_vals = [f"{dt_dist['counts'].get(c, 0)}" for c in VALID_DEBT_TYPES]
        lines.append(f"{STRATA_DISPLAY[st]} & {dt_dist['n_labeled']} & " + " & ".join(row_vals) + r" \\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table*}")
    return "\n".join(lines)


def run_scoring(
    rater1_path: Path,
    rater2_path: Path,
    key_path: Path,
    adjudicated_path: Path | None = None,
    out_json: Path | None = None,
    out_disagreements: Path | None = None,
) -> dict[str, Any]:
    key_df = pd.read_csv(key_path, dtype=str)
    r1_df = load_rater_workbook(rater1_path, "r1")
    r2_df = load_rater_workbook(rater2_path, "r2")

    merged = key_df.merge(r1_df, on="sample_id", how="left").merge(r2_df, on="sample_id", how="left")
    if len(merged) != len(key_df):
        raise ValueError(f"Merge row count mismatch: key={len(key_df)}, merged={len(merged)}")

    has_adj = adjudicated_path is not None
    if has_adj:
        adj_df = pd.read_excel(adjudicated_path, sheet_name=0, dtype=str)
        # Support either Blind_Sample schema or Disagreements_Blind schema
        if "adjudicated_is_satd" in adj_df.columns:
            adj_map = adj_df.set_index("sample_id")[["adjudicated_is_satd", "adjudicated_debt_type"]]
            merged["satd_adj"] = merged.apply(
                lambda r: str(adj_map.loc[r["sample_id"], "adjudicated_is_satd"]).strip().upper()
                if r["sample_id"] in adj_map.index
                and pd.notna(adj_map.loc[r["sample_id"], "adjudicated_is_satd"])
                and str(adj_map.loc[r["sample_id"], "adjudicated_is_satd"]).strip() != ""
                else r["satd_r1"],
                axis=1,
            )
            merged["dtype_adj"] = merged.apply(
                lambda r: str(adj_map.loc[r["sample_id"], "adjudicated_debt_type"]).strip().upper()
                if r["sample_id"] in adj_map.index
                and pd.notna(adj_map.loc[r["sample_id"], "adjudicated_debt_type"])
                and str(adj_map.loc[r["sample_id"], "adjudicated_debt_type"]).strip() != ""
                else r["dtype_r1"],
                axis=1,
            )
        else:
            adj_clean = load_rater_workbook(adjudicated_path, "adj")
            merged = merged.merge(adj_clean[["sample_id", "satd_adj", "dtype_adj"]], on="sample_id", how="left")

    integrity = {
        "n_key_rows": int(len(key_df)),
        "rater1": validate_rater_frame(merged, "r1"),
        "rater2": validate_rater_frame(merged, "r2"),
    }

    report: dict[str, Any] = {
        "integrity_checks": integrity,
        "has_adjudicated_labels": has_adj,
        "overall": score_subset(merged, has_adj),
        "by_stratum": {
            st: score_subset(merged[merged["stratum"] == st], has_adj) for st in STRATA_ORDER
        },
        "by_author_type": {
            at: score_subset(merged[merged["author_type"] == at], has_adj) for at in ("ai", "human")
        },
        "by_kind": {
            kd: score_subset(merged[merged["kind"] == kd], has_adj) for kd in ("explicit", "implicit")
        },
        "by_file_context_within_ai_implicit": {
            "prod_file": score_subset(
                merged[(merged["stratum"] == "ai_implicit") & (merged["file_is_test"].str.lower() == "false")],
                has_adj,
            ),
            "test_file": score_subset(
                merged[(merged["stratum"] == "ai_implicit") & (merged["file_is_test"].str.lower() == "true")],
                has_adj,
            ),
        },
        "by_agent_within_ai": {
            str(ag): score_subset(merged[merged["agent"] == ag], has_adj)
            for ag in sorted(merged["agent"].dropna().unique().tolist())
        },
        "by_archetype_within_ai_implicit": {
            str(arch): score_subset(
                merged[(merged["stratum"] == "ai_implicit") & (merged["implicit_archetype"] == arch)],
                has_adj,
            )
            for arch in sorted(
                merged.loc[merged["stratum"] == "ai_implicit", "implicit_archetype"].dropna().unique().tolist()
            )
        },
        "debt_type_distribution_by_stratum": {},
    }

    for st in STRATA_ORDER:
        sub = merged[merged["stratum"] == st]
        if has_adj:
            lbls = sub["dtype_adj"]
            valid = lbls[lbls.isin(VALID_DEBT_TYPES)]
        else:
            agreed = sub[(sub["dtype_r1"] == sub["dtype_r2"]) & sub["dtype_r1"].isin(VALID_DEBT_TYPES)]
            valid = agreed["dtype_r1"]
        counts = {c: int((valid == c).sum()) for c in VALID_DEBT_TYPES}
        satd_only = [v for v in valid if v != "NOT-SATD"]
        classic_n = sum(1 for v in satd_only if v in ("C/D", "REQ", "TES", "DOC"))
        out4_n = sum(1 for v in satd_only if v in ("DEP/COMPAT", "INFRA/SEC", "DEFECT"))
        report["debt_type_distribution_by_stratum"][st] = {
            "n_labeled": int(len(valid)),
            "counts": counts,
            "satd_only_classic4_share": prop_dict(classic_n, len(satd_only)),
            "satd_only_out_of_4_share": prop_dict(out4_n, len(satd_only)),
        }

    if out_disagreements is not None:
        n_dis = export_disagreements(merged, out_disagreements)
        report["disagreements_exported"] = {"path": str(out_disagreements), "n_rows": n_dis}

    latex = render_latex_tables(report, has_adj)
    report["latex_tables"] = latex

    if out_json is not None:
        out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report


def run_selftest() -> int:
    """
    Verify score_human_labels.py end-to-end using ephemeral synthetic rater files
    inside a TemporaryDirectory (automatically deleted upon exit; zero fake data persisted).
    """
    if not DEFAULT_TEMPLATE.exists() or not DEFAULT_KEY.exists():
        print(
            f"ERROR: Missing {DEFAULT_TEMPLATE} or {DEFAULT_KEY}. Run build_rater_kit.py first.",
            file=sys.stderr,
        )
        return 1

    print("[SELFTEST] Running synthetic end-to-end verification in TemporaryDirectory (no artifacts persisted)...")
    rng = np.random.default_rng(12345)
    key_df = pd.read_csv(DEFAULT_KEY, dtype=str).set_index("sample_id")

    # Synthetic probabilities purely to exercise all branches (YES/NO/UNSURE, disagreements, all 8 debt types)
    true_rates = {
        "ai_explicit": 0.88,
        "ai_implicit": 0.78,
        "human_explicit": 0.92,
        "human_implicit": 0.65,
    }
    satd_dtypes = ["C/D", "REQ", "TES", "DOC", "DEP/COMPAT", "INFRA/SEC", "DEFECT"]
    satd_probs = [0.35, 0.25, 0.10, 0.06, 0.09, 0.08, 0.07]

    with tempfile.TemporaryDirectory(prefix="satd_rater_selftest_") as tmp:
        tmp_dir = Path(tmp)
        r1_path = tmp_dir / "synth_rater1.xlsx"
        r2_path = tmp_dir / "synth_rater2.xlsx"
        adj_path = tmp_dir / "synth_adjudicated.xlsx"
        dis_path = tmp_dir / "synth_disagreements.xlsx"
        json_path = tmp_dir / "synth_report.json"

        wb1 = openpyxl.load_workbook(DEFAULT_TEMPLATE)
        wb2 = openpyxl.load_workbook(DEFAULT_TEMPLATE)
        wb_adj = openpyxl.load_workbook(DEFAULT_TEMPLATE)
        ws1, ws2, wsa = wb1["Blind_Sample"], wb2["Blind_Sample"], wb_adj["Blind_Sample"]

        y1_check, y2_check = [], []
        for row_i in range(2, ws1.max_row + 1):
            sid = str(ws1.cell(row_i, 1).value).strip()
            st = str(key_df.loc[sid, "stratum"])
            gt_yes = rng.random() < true_rates[st]
            gt_lbl = "YES" if gt_yes else "NO"
            gt_dt = str(rng.choice(satd_dtypes, p=satd_probs)) if gt_yes else "NOT-SATD"

            # Rater 1 & 2 simulate realistic ~90% agreement + occasional UNSURE
            def noisy_rate() -> tuple[str, str]:
                u = rng.random()
                if u < 0.02:
                    return "UNSURE", "NOT-SATD"
                if u < 0.08:
                    flipped = "NO" if gt_lbl == "YES" else "YES"
                    return flipped, ("NOT-SATD" if flipped == "NO" else str(rng.choice(satd_dtypes, p=satd_probs)))
                dt = gt_dt if (gt_lbl == "NO" or rng.random() < 0.85) else str(rng.choice(satd_dtypes, p=satd_probs))
                return gt_lbl, dt

            l1, d1 = noisy_rate()
            l2, d2 = noisy_rate()
            ws1.cell(row_i, 5, value=l1)
            ws1.cell(row_i, 6, value=d1)
            ws2.cell(row_i, 5, value=l2)
            ws2.cell(row_i, 6, value=d2)
            wsa.cell(row_i, 5, value=gt_lbl)
            wsa.cell(row_i, 6, value=gt_dt)
            y1_check.append(l1)
            y2_check.append(l2)

        wb1.save(r1_path)
        wb2.save(r2_path)
        wb_adj.save(adj_path)

        report = run_scoring(
            r1_path,
            r2_path,
            DEFAULT_KEY,
            adjudicated_path=adj_path,
            out_json=json_path,
            out_disagreements=dis_path,
        )

        # Mathematical verification against scikit-learn cohen_kappa_score
        sk_kappa = float(cohen_kappa_score(y1_check, y2_check, labels=list(VALID_SATD)))
        our_kappa = float(report["overall"]["irr_3class"]["cohen_kappa"])
        assert abs(sk_kappa - our_kappa) < 1e-4, f"Kappa mismatch: ours={our_kappa} vs sklearn={sk_kappa}"

        # Integrity assertions
        assert report["integrity_checks"]["n_key_rows"] == 240
        assert report["integrity_checks"]["rater1"]["text_sha256_mismatch_ids"] == []
        assert report["integrity_checks"]["rater2"]["text_sha256_mismatch_ids"] == []
        assert report["integrity_checks"]["rater1"]["missing_is_satd_label_n"] == 0
        assert report["integrity_checks"]["rater2"]["missing_is_satd_label_n"] == 0
        assert sum(report["by_stratum"][s]["n"] for s in STRATA_ORDER) == 240
        assert json_path.exists() and dis_path.exists()
        assert r"\begin{table*}" in report["latex_tables"]

        # Verify Wilson CI monotonicity across all strata
        for st in STRATA_ORDER:
            p_blk = report["by_stratum"][st]["precision"]["adjudicated_yes_of_all"]
            assert 0.0 <= p_blk["ci95_pct"][0] <= p_blk["pct"] <= p_blk["ci95_pct"][1] <= 100.0

        print(
            f"[SELFTEST PASS] Verified N=240 rows, SHA-256 text integrity, "
            f"Cohen's kappa exact match with sklearn ({our_kappa:.4f} == {sk_kappa:.4f}), "
            f"Gwet's AC1 ({report['overall']['irr_3class']['gwet_ac1']:.4f}), "
            f"Wilson 95% CIs, disagreement export ({report['disagreements_exported']['n_rows']} rows), "
            f"and IEEEtran LaTeX generation."
        )
        print("[SELFTEST] Sample LaTeX output preview (SYNTHETIC TEST DATA ONLY — DISCARDED):")
        print(report["latex_tables"])

    # Confirm tempdir cleaned up
    assert not tmp_dir.exists(), "Temporary directory was not cleaned up!"
    print("[SELFTEST] Temporary directory cleaned up cleanly. Exit 0.")
    return 0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Score blinded two-rater SATD human validation workbooks.")
    p.add_argument("--selftest", action="store_true", help="Run synthetic self-test in TemporaryDirectory and exit.")
    p.add_argument("--rater1", type=Path, help="Path to Rater 1 filled .xlsx workbook.")
    p.add_argument("--rater2", type=Path, help="Path to Rater 2 filled .xlsx workbook.")
    p.add_argument("--key", type=Path, default=DEFAULT_KEY, help="Path to _ANSWER_KEY_DO_NOT_SHARE.csv.")
    p.add_argument("--adjudicated", type=Path, default=None, help="Optional adjudicated workbook (.xlsx).")
    p.add_argument("--out-json", type=Path, default=None, help="Optional output JSON report path.")
    p.add_argument("--out-disagreements", type=Path, default=None, help="Optional blinded disagreements .xlsx output.")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if args.selftest:
        return run_selftest()
    if not args.rater1 or not args.rater2:
        print("ERROR: Provide --rater1 and --rater2 (or run --selftest).", file=sys.stderr)
        return 2

    report = run_scoring(
        args.rater1,
        args.rater2,
        args.key,
        adjudicated_path=args.adjudicated,
        out_json=args.out_json,
        out_disagreements=args.out_disagreements,
    )
    print("=== HUMAN VALIDATION SUMMARY ===")
    ov = report["overall"]
    print(
        f"Overall (N={ov['n']}): Raw Agree={ov['irr_3class']['raw_agreement_pct']}%, "
        f"Cohen's kappa={ov['irr_3class']['cohen_kappa']} {ov['irr_3class']['cohen_kappa_ci95']}, "
        f"Gwet's AC1={ov['irr_3class']['gwet_ac1']}"
    )
    for st in STRATA_ORDER:
        b = report["by_stratum"][st]
        p_key = "adjudicated_yes_of_all" if args.adjudicated else "agreed_yes_of_agreed_decisive"
        p_blk = b["precision"][p_key]
        print(
            f"  {STRATA_DISPLAY[st]:15s} (n={b['n']}): Agree={b['irr_3class']['raw_agreement_pct']}%, "
            f"kappa={b['irr_3class']['cohen_kappa']}, AC1={b['irr_3class']['gwet_ac1']}, "
            f"Prec={p_blk['pct']}% {p_blk['ci95_pct']}"
        )
    print("\n" + report["latex_tables"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
