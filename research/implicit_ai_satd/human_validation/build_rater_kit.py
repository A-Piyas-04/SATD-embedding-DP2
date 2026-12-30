#!/usr/bin/env python3
"""
build_rater_kit.py
==================
Constructs the publication-ready, blinded 240-item Human Validation Kit
for two independent human raters:
  - human_validation/rater_sheet_blind_v2.xlsx  (share with raters)
  - human_validation/_ANSWER_KEY_DO_NOT_SHARE.csv  (secret key; DO NOT share)
  - human_validation/sampling_manifest.json  (aggregate stratification audit; no row IDs)

Stratification (fixed seed = 42, N = 240):
  - 60 AI Explicit      (stratified proportionally across 5 AI agents, min >= 3/agent)
  - 60 AI Implicit      (jointly stratified across 5 AI agents x 6 archetypes)
  - 60 Human Explicit   (stratified proportionally across languages)
  - 60 Human Implicit   (stratified proportionally across 6 archetypes)

All 240 items are shuffled with seed 42 and assigned opaque IDs SATD-001..SATD-240.
Author type, agent identity, explicit/implicit kind, archetype, repo, file path,
PR URL, commit URL, and merge status are strictly omitted from the workbook.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation
import pandas as pd

SEED = 42
REPO_ROOT = Path("/home/antigravity/A-Piyas-04/SATD-embedding-DP2")
RESEARCH_ROOT = REPO_ROOT / "research" / "implicit_ai_satd"
DATA_CSV = REPO_ROOT / "experiments" / "05_ai_agent_satd" / "data" / "processed" / "satd_ai_vs_human.csv"
OUT_DIR = RESEARCH_ROOT / "human_validation"
OUT_XLSX = OUT_DIR / "rater_sheet_blind_v2.xlsx"
OUT_KEY = OUT_DIR / "_ANSWER_KEY_DO_NOT_SHARE.csv"
OUT_MANIFEST = OUT_DIR / "sampling_manifest.json"

ARCHETYPE_REGEXES: dict[str, re.Pattern[str]] = {
    "Temporal Deferral": re.compile(r"\bfor now\b", re.I),
    "Production-Readiness Gap": re.compile(
        r"\bin a (?:real|production|full)[ -](?:implementation|app|application|world|scenario|system|environment)\b"
        r"|\bin production,?\s+(?:this|you|we|use)\b",
        re.I,
    ),
    "Placeholder/Stub Logic": re.compile(
        r"\bplaceholder (?:implementation|for|until|value|logic)\b"
        r"|\b(?:mock|stub|dummy|basic|naive) implementation\b",
        re.I,
    ),
    "Algorithmic/Scope Simplification": re.compile(
        r"\bsimplified (?:version|implementation|approach|logic)\b",
        re.I,
    ),
    "Unimplemented Feature": re.compile(
        r"\bnot (?:yet )?(?:implemented|supported yet)\b",
        re.I,
    ),
}

RX_TEST_CI = re.compile(
    r"(?:^|/)(?:tests?|__tests__|specs?|__mocks__|mocks?|fixtures?|e2e|"
    r"integration[_-]?tests?|unit[_-]?tests?|cypress|playwright|testing|"
    r"testdata|testutils|test_utils|testhelpers|test_helpers)(?:/|$)"
    r"|(?:^|/)test[_-][^/]+$"
    r"|(?:^|/)tests?\.(?:py|rs|ts|tsx|js|jsx|mjs|cjs|go|java|kt|cs|cpp|cc|c|rb|php|swift|dart|ps1|sh)$"
    r"|(?:_|\.)(?:test|tests|spec|specs|e2e|mock|mocks)\.[^/]+$"
    r"|(?:^|/)test[_-]?helpers?\.[^/]+$",
    re.I,
)
RX_TEST_CS = re.compile(
    r"(?:^|/)[^/]*(?:\.Tests?|Tests)(?:/|$)"
    r"|(?:Tests?|Specs?|IT)\.(?:java|kt|scala|cs|ts|tsx|js|jsx|go|rs|py|cpp|cc|c|swift|dart|rb|php)$"
)

IS_SATD_VALUES = ["YES", "NO", "UNSURE"]
DEBT_TYPE_VALUES = [
    "C/D",
    "REQ",
    "TES",
    "DOC",
    "DEP/COMPAT",
    "INFRA/SEC",
    "DEFECT",
    "NOT-SATD",
]


def classify_is_test_file(filepath: str) -> bool:
    f = str(filepath or "")
    return bool(RX_TEST_CI.search(f) or RX_TEST_CS.search(f))


def classify_implicit_archetype(text: str) -> str:
    s = str(text or "")
    matched = [name for name, rx in ARCHETYPE_REGEXES.items() if rx.search(s)]
    if len(matched) == 0:
        return "Truncated (>600c)"
    if len(matched) == 1:
        return matched[0]
    return "Multi-Pattern"


def proportional_quotas(counts: dict[str, int], total_n: int, min_quota: int = 1) -> dict[str, int]:
    """Largest-remainder proportional allocation subject to floor=min(min_quota, cap) and cap=counts[k]."""
    keys = list(counts.keys())
    quotas = {k: min(min_quota, counts[k]) for k in keys}
    remaining = total_n - sum(quotas.values())
    if remaining < 0:
        raise ValueError(f"min_quota={min_quota} exceeds total_n={total_n}")
    if remaining == 0:
        return quotas

    caps_left = {k: counts[k] - quotas[k] for k in keys}
    while remaining > 0:
        avail_sum = sum(caps_left.values())
        if avail_sum <= 0:
            raise ValueError("Insufficient pool capacity to satisfy total_n")
        exact = {k: remaining * (caps_left[k] / avail_sum) for k in keys}
        added = 0
        for k in keys:
            inc = min(int(math.floor(exact[k])), caps_left[k])
            quotas[k] += inc
            caps_left[k] -= inc
            added += inc
        remaining -= added
        if remaining > 0:
            rem_order = sorted(
                [k for k in keys if caps_left[k] > 0],
                key=lambda k: (exact[k] - math.floor(exact[k]), counts[k], k),
                reverse=True,
            )
            for k in rem_order:
                if remaining == 0:
                    break
                quotas[k] += 1
                caps_left[k] -= 1
                remaining -= 1
    return quotas


def stratified_1d_sample(
    df: pd.DataFrame, group_col: str, n: int, min_quota: int, rng: np.random.Generator
) -> tuple[pd.DataFrame, dict[str, int]]:
    counts = df[group_col].value_counts().to_dict()
    quotas = proportional_quotas(counts, n, min_quota=min_quota)
    parts = []
    for grp, q in sorted(quotas.items()):
        sub = df[df[group_col] == grp]
        idx = rng.choice(sub.index.to_numpy(), size=q, replace=False)
        parts.append(df.loc[idx])
    return pd.concat(parts, axis=0), quotas


def stratified_2d_sample(
    df: pd.DataFrame,
    row_col: str,
    col_col: str,
    n: int,
    min_row: int,
    min_col: int,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, dict[str, int], dict[str, int]]:
    """
    Jointly stratify n samples across (row_col x col_col) satisfying exact target
    row margins (agents) and exact target column margins (archetypes) within cell capacities.
    """
    ct = pd.crosstab(df[row_col], df[col_col])
    rows = ct.index.tolist()
    cols = ct.columns.tolist()
    cap = ct.to_numpy(dtype=int)

    row_targets_map = proportional_quotas(ct.sum(axis=1).to_dict(), n, min_quota=min_row)
    col_targets_map = proportional_quotas(ct.sum(axis=0).to_dict(), n, min_quota=min_col)
    r_need = np.array([row_targets_map[r] for r in rows], dtype=int)
    c_need = np.array([col_targets_map[c] for c in cols], dtype=int)

    # Iterative proportional fitting (RAS) to obtain ideal continuous cell weights
    weights = cap.astype(float).copy()
    for _ in range(100):
        rs = weights.sum(axis=1, keepdims=True)
        rs[rs == 0] = 1.0
        weights *= r_need[:, None] / rs
        weights = np.minimum(weights, cap)
        cs = weights.sum(axis=0, keepdims=True)
        cs[cs == 0] = 1.0
        weights *= c_need[None, :] / cs
        weights = np.minimum(weights, cap)

    # Integer allocation starting from floor(weights), then greedy margin-preserving completion
    alloc = np.minimum(np.floor(weights).astype(int), cap)
    # Ensure we never overshoot margins on initial floor
    while (alloc.sum(axis=1) > r_need).any():
        i = int(np.where(alloc.sum(axis=1) > r_need)[0][0])
        j = int(np.argmax(alloc[i]))
        alloc[i, j] -= 1
    while (alloc.sum(axis=0) > c_need).any():
        j = int(np.where(alloc.sum(axis=0) > c_need)[0][0])
        i = int(np.argmax(alloc[:, j]))
        alloc[i, j] -= 1

    # Fill remaining cells where BOTH row and col still need items and cell has capacity
    while alloc.sum() < n:
        r_rem = r_need - alloc.sum(axis=1)
        c_rem = c_need - alloc.sum(axis=0)
        best = None
        best_score = -1e9
        for i in range(len(rows)):
            if r_rem[i] <= 0:
                continue
            for j in range(len(cols)):
                if c_rem[j] <= 0 or alloc[i, j] >= cap[i, j]:
                    continue
                score = (weights[i, j] - alloc[i, j]) + 0.01 * (cap[i, j] - alloc[i, j])
                if score > best_score:
                    best_score = score
                    best = (i, j)
        if best is not None:
            alloc[best[0], best[1]] += 1
            continue
        # Augmenting-path swap if direct cell is blocked by zero capacity
        swapped = False
        need_rows = [i for i in range(len(rows)) if r_rem[i] > 0]
        need_cols = [j for j in range(len(cols)) if c_rem[j] > 0]
        for i1 in need_rows:
            for j2 in need_cols:
                for i2 in range(len(rows)):
                    for j1 in range(len(cols)):
                        if (
                            alloc[i2, j1] > 0
                            and alloc[i1, j1] < cap[i1, j1]
                            and alloc[i2, j2] < cap[i2, j2]
                        ):
                            alloc[i2, j1] -= 1
                            alloc[i1, j1] += 1
                            alloc[i2, j2] += 1
                            swapped = True
                            break
                    if swapped:
                        break
                if swapped:
                    break
            if swapped:
                break
        if not swapped:
            raise RuntimeError("Could not satisfy joint 2D stratification margins.")

    assert np.array_equal(alloc.sum(axis=1), r_need), "Row margin mismatch"
    assert np.array_equal(alloc.sum(axis=0), c_need), "Col margin mismatch"

    parts = []
    for i, r_val in enumerate(rows):
        for j, c_val in enumerate(cols):
            q = int(alloc[i, j])
            if q <= 0:
                continue
            sub = df[(df[row_col] == r_val) & (df[col_col] == c_val)]
            idx = rng.choice(sub.index.to_numpy(), size=q, replace=False)
            parts.append(df.loc[idx])

    return pd.concat(parts, axis=0), row_targets_map, col_targets_map


def estimate_row_height(text: str, col_width: int = 88) -> float:
    lines = 0
    for para in str(text or "").split("\n"):
        lines += max(1, math.ceil(len(para) / max(1, col_width - 4)))
    return min(320.0, max(24.0, lines * 15.5 + 8.0))


def sanitize_excel_string(s: str) -> str:
    """Remove illegal XML control characters and prevent accidental formula evaluation."""
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", str(s or ""))
    # Prevent Excel from treating a comment starting with =, +, -, @ as a formula
    if cleaned and cleaned[0] in ("=", "+", "-", "@"):
        cleaned = "'" + cleaned
    return cleaned


def build_workbook(blind_df: pd.DataFrame, out_path: Path) -> None:
    wb = openpyxl.Workbook()

    # Palette & shared styles
    navy = "1B365D"
    slate = "2F5597"
    ice = "EBF1FA"
    pale_yellow = "FFFBE6"
    light_gray = "F7F8FA"
    border_color = "CBD5E1"
    warn_bg = "FEF2F2"

    thin_side = Side(border_style="thin", color=border_color)
    med_navy = Side(border_style="medium", color=navy)
    cell_border = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)

    font_title = Font(name="Calibri", size=14, bold=True, color="FFFFFF")
    font_h2 = Font(name="Calibri", size=11, bold=True, color=navy)
    font_th = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
    font_body = Font(name="Calibri", size=10, color="111827")
    font_bold = Font(name="Calibri", size=10, bold=True, color="111827")
    font_mono = Font(name="Consolas", size=9.5, color="111827")
    font_muted = Font(name="Calibri", size=9.5, italic=True, color="4B5563")

    fill_navy = PatternFill("solid", fgColor=navy)
    fill_slate = PatternFill("solid", fgColor=slate)
    fill_ice = PatternFill("solid", fgColor=ice)
    fill_yellow = PatternFill("solid", fgColor=pale_yellow)
    fill_gray = PatternFill("solid", fgColor=light_gray)
    fill_white = PatternFill("solid", fgColor="FFFFFF")
    fill_warn = PatternFill("solid", fgColor=warn_bg)

    # =========================================================================
    # Sheet 1: Instructions & Rubric
    # =========================================================================
    ws1 = wb.active
    ws1.title = "Instructions & Rubric"
    ws1.views.sheetView[0].showGridLines = True

    ws1.merge_cells("A1:E1")
    ws1["A1"] = "Blind Human Validation Protocol — Implicit & Explicit SATD in Code Comments (v2, N = 240)"
    ws1["A1"].font = font_title
    ws1["A1"].fill = fill_navy
    ws1["A1"].alignment = Alignment(horizontal="left", vertical="center", indent=1)
    ws1.row_dimensions[1].height = 30

    ws1.merge_cells("A2:E2")
    ws1["A2"] = (
        "BLINDING NOTICE: Author identity (human vs. AI agent), agent name, mining rule (explicit vs. implicit), "
        "repository, and file path are hidden. Rate all 240 comments on the 'Blind_Sample' sheet independently "
        "without consulting the other rater. Do NOT reorder, delete, or edit sample_id or comment_text."
    )
    ws1["A2"].font = Font(name="Calibri", size=10, bold=True, color="991B1B")
    ws1["A2"].fill = fill_warn
    ws1["A2"].alignment = Alignment(horizontal="left", vertical="center", wrap_text=True, indent=1)
    ws1.row_dimensions[2].height = 36

    # Live Progress Tracker
    ws1["A4"] = "1. Live Rating Progress (Auto-Calculated from Blind_Sample)"
    ws1["A4"].font = font_h2
    ws1.row_dimensions[4].height = 20

    prog_headers = ["Metric", "Formula Count", "Target / Rule", "Status", "Notes"]
    for col_i, h in enumerate(prog_headers, 1):
        c = ws1.cell(row=5, column=col_i, value=h)
        c.font = font_th
        c.fill = fill_slate
        c.alignment = Alignment(horizontal="center" if col_i in (2, 3, 4) else "left", vertical="center")
        c.border = cell_border
    ws1.row_dimensions[5].height = 22

    prog_rows = [
        (
            "Completed is_satd_label (E2:E241)",
            '=COUNTA(Blind_Sample!E2:E241)',
            240,
            '=IF(B6=240,"DONE","IN PROGRESS")',
            "Must equal 240 before submitting",
        ),
        (
            "Completed debt_type (F2:F241)",
            '=COUNTA(Blind_Sample!F2:F241)',
            240,
            '=IF(B7=240,"DONE","IN PROGRESS")',
            "Select NOT-SATD whenever is_satd_label = NO",
        ),
        (
            "Labeled YES (True SATD)",
            '=COUNTIF(Blind_Sample!E2:E241,"YES")',
            "—",
            "",
            "Explicit OR Implicit genuine technical debt",
        ),
        (
            "Labeled NO (Not-SATD / False Positive)",
            '=COUNTIF(Blind_Sample!E2:E241,"NO")',
            "—",
            "",
            "Domain false positive, intentional test mock, or normal comment",
        ),
        (
            "Labeled UNSURE (Needs Adjudication)",
            '=COUNTIF(Blind_Sample!E2:E241,"UNSURE")',
            "Minimize",
            "",
            "Explain ambiguity briefly in the notes column",
        ),
        (
            "Consistency Check: NO paired with SATD debt_type",
            '=COUNTIFS(Blind_Sample!E2:E241,"NO",Blind_Sample!F2:F241,"<>NOT-SATD",Blind_Sample!F2:F241,"<>")',
            0,
            '=IF(B11=0,"OK","FIX MISMATCH")',
            "Should be 0 — if is_satd_label=NO, set debt_type=NOT-SATD",
        ),
    ]
    for offset, rvals in enumerate(prog_rows):
        rnum = 6 + offset
        ws1.row_dimensions[rnum].height = 20
        for ci, val in enumerate(rvals, 1):
            cell = ws1.cell(row=rnum, column=ci, value=val)
            cell.font = font_bold if ci in (2, 4) else font_body
            cell.fill = fill_gray if offset % 2 == 1 else fill_white
            cell.border = cell_border
            cell.alignment = Alignment(horizontal="center" if ci in (2, 3, 4) else "left", vertical="center")

    # Section 2: Operational Definition of is_satd_label
    ws1["A13"] = "2. Operational Definition of SATD (Column E: is_satd_label)"
    ws1["A13"].font = font_h2
    ws1.row_dimensions[13].height = 22

    def_headers = ["Label", "Category Covered", "Operational Definition & Decision Rule", "Inclusion Cues", "Exclusion / False-Positive Cues"]
    for ci, h in enumerate(def_headers, 1):
        c = ws1.cell(row=14, column=ci, value=h)
        c.font = font_th
        c.fill = fill_slate
        c.border = cell_border
        c.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
    ws1.row_dimensions[14].height = 22

    def_rows = [
        (
            "YES",
            "Explicit SATD",
            "Comment explicitly admits suboptimal, temporary, hacky, or incomplete code/tests/docs in THIS codebase using conventional debt markers (TODO, FIXME, HACK, XXX, workaround, temporary fix, needs refactoring).",
            "Admits shortcut, missing edge case, deferred fix, workaround for a bug/API limit, or refactor needed in the surrounding code.",
            "Do NOT mark YES if 'todo' refers to a Todo-app domain object (e.g., 'create todo item'), 'hack' refers to a security attack/hackathon, or text merely quotes a doc/spec.",
        ),
        (
            "YES",
            "Implicit SATD",
            "Comment admits incomplete, simplified, stubbed, non-production-ready, or deferred work WITHOUT classic SATD tags (e.g., 'for now', 'in a real/production implementation', 'simplified version', 'placeholder logic', 'not yet implemented', 'naive implementation').",
            "Clearly signals that the current implementation is a stopgap, approximation, stub, or lacks capabilities required for full/production operation.",
            "Do NOT mark YES if the phrase describes intended permanent behavior (e.g., 'HTML input placeholder text', 'returns null for now while user is idle' as normal spec, or an abstract base class intentionally raising NotImplementedError).",
        ),
        (
            "NO",
            "Not-SATD / Test-Mock / False Positive",
            "Comment does NOT admit technical debt. Includes: (1) Domain/UI false positives ('todo list', 'placeholder attribute'), (2) Intentional test mocks/fixtures inside test files (file_is_test = Yes) that legitimately isolate unit tests without admitting a shortcut in test quality, (3) Normal descriptive documentation or commented-out code without debt admission.",
            "Check file_is_test: a 'mock implementation' or 'dummy implementation' inside a test file (file_is_test = Yes) that simply mocks an external service for a unit test is usually NO — unless it admits skipping assertions, disabling a test, or deferring real test coverage.",
            "If a test-file comment admits a genuine test shortcut (e.g., 'skip this check for now', 'flaky test workaround', 'TODO: add real assertions'), mark YES (debt_type = TES).",
        ),
        (
            "UNSURE",
            "Genuinely Ambiguous",
            "Use sparingly ONLY when the comment text (plus language and file_is_test) provides insufficient evidence to decide YES vs. NO.",
            "Always write a 1-sentence reason in Column G (notes) so the item can be resolved during adjudication.",
            "Avoid using UNSURE as a default; make your best reasoned judgment whenever the comment clearly leans YES or NO.",
        ),
    ]
    for idx_r, rvals in enumerate(def_rows):
        rnum = 15 + idx_r
        ws1.row_dimensions[rnum].height = 64
        for ci, val in enumerate(rvals, 1):
            c = ws1.cell(row=rnum, column=ci, value=val)
            c.font = font_bold if ci in (1, 2) else font_body
            c.fill = fill_ice if ci == 1 else (fill_gray if idx_r % 2 == 1 else fill_white)
            c.border = cell_border
            c.alignment = Alignment(horizontal="center" if ci == 1 else "left", vertical="top", wrap_text=True)

    # Section 3: Extended 8-Class Debt Type Rubric
    ws1["A20"] = "3. Extended 8-Class Debt Type Rubric (Column F: debt_type — Classic 4-Class + Agent Out-of-Taxonomy Classes)"
    ws1["A20"].font = font_h2
    ws1.row_dimensions[20].height = 22

    dt_headers = ["Code", "Debt Type Name", "Taxonomy Origin", "Operational Definition", "Boundary Guidance"]
    for ci, h in enumerate(dt_headers, 1):
        c = ws1.cell(row=21, column=ci, value=h)
        c.font = font_th
        c.fill = fill_slate
        c.border = cell_border
        c.alignment = Alignment(horizontal="left", vertical="center")
    ws1.row_dimensions[21].height = 22

    dt_rows = [
        ("C/D", "Code / Design Debt", "Classic (Maldonado / Sutoyo)", "Suboptimal code quality, hacks, workarounds, simplified/naive algorithms, magic constants, poor modularity, duplication, or architectural shortcuts.", "Choose C/D when functionality exists in simplified/hacky form; choose REQ when an entire feature/requirement is missing or stubbed."),
        ("REQ", "Requirement / Functional Debt", "Classic (Maldonado / Sutoyo)", "Incomplete or unimplemented functionality, placeholder/stub logic awaiting real implementation, partial feature support, or production-readiness feature gaps.", "Includes 'not yet implemented', 'placeholder for real storage/API', and 'in a real app, integrate with X'."),
        ("TES", "Test Debt", "Classic (Maldonado / Sutoyo)", "Missing unit/integration tests, skipped or disabled tests, flaky test workarounds, hardcoded test shortcuts, or inadequate coverage.", "Distinct from intentional test mocks (which are NOT-SATD). Only TES if the test itself is incomplete, flaky, skipped, or degraded."),
        ("DOC", "Documentation Debt", "Classic (Maldonado / Sutoyo)", "Missing, outdated, or incomplete code documentation, README/API docs, usage examples, or explanatory comments needing update.", "Only when the admitted debt is the documentation itself, not the code."),
        ("DEP/COMPAT", "Dependency & Compatibility Debt", "Out-of-4-Class (Brahmi et al., MSR 2026)", "Pinned/outdated third-party libraries, upstream SDK/API workarounds, deprecated dependency shims, or OS/browser/platform/version compatibility hacks.", "Pick DEP/COMPAT over C/D whenever the workaround explicitly targets an external library, upstream bug/PR, or platform/version constraint."),
        ("INFRA/SEC", "Infrastructure, Build, CI/CD & Security Debt", "Out-of-4-Class (Brahmi et al., MSR 2026)", "Build/pipeline/CI/CD/Docker/deployment/config shortcuts, OR security shortcuts (mock/bypassed auth, missing validation/sanitization, hardcoded secrets/keys, insecure crypto/TLS).", "Pick INFRA/SEC over C/D or REQ whenever the deferred work specifically compromises security/auth/crypto or build/CI/deployment infrastructure."),
        ("DEFECT", "Defect Debt", "Out-of-4-Class (Brahmi et al., MSR 2026)", "Known bugs, broken edge cases, race conditions, memory leaks, or error-handling faults explicitly acknowledged in comments without being fixed.", "Pick DEFECT when the comment admits current code is broken/buggy or fails on known inputs."),
        ("NOT-SATD", "Not SATD (False Positive)", "Exclusion Class", "Comment does not admit technical debt (domain keyword collision, HTML/UI placeholder, legitimate test mock, or ordinary comment).", "REQUIRED whenever is_satd_label = NO. Leave blank or use NOT-SATD if UNSURE."),
    ]
    for idx_r, rvals in enumerate(dt_rows):
        rnum = 22 + idx_r
        ws1.row_dimensions[rnum].height = 46
        for ci, val in enumerate(rvals, 1):
            c = ws1.cell(row=rnum, column=ci, value=val)
            c.font = font_bold if ci in (1, 2) else font_body
            c.fill = fill_ice if ci == 1 else (fill_gray if idx_r % 2 == 1 else fill_white)
            c.border = cell_border
            c.alignment = Alignment(horizontal="center" if ci == 1 else "left", vertical="top", wrap_text=True)

    # Section 4: Worked Calibration Examples (illustrative, outside the blind sample)
    ws1["A31"] = "4. Calibration Examples (Illustrative — NOT part of the 240 Blind_Sample rows)"
    ws1["A31"].font = font_h2
    ws1.row_dimensions[31].height = 22

    ex_headers = ["Context (Lang / Test?)", "Illustrative Comment Text", "is_satd_label", "debt_type", "Rationale"]
    for ci, h in enumerate(ex_headers, 1):
        c = ws1.cell(row=32, column=ci, value=h)
        c.font = font_th
        c.fill = fill_slate
        c.border = cell_border
        c.alignment = Alignment(horizontal="left", vertical="center")
    ws1.row_dimensions[32].height = 22

    worked_examples = [
        ("Python / Prod", "Using a simplified O(n^2) scan for now; should be replaced with an indexed lookup once the table grows.", "YES", "C/D", "Implicit SATD admitting algorithmic simplification and deferral in production code."),
        ("JS/TS / Prod", "In a real production implementation, this would persist sessions to Redis rather than an in-memory map.", "YES", "REQ", "Implicit SATD admitting a production-readiness functional gap."),
        ("Go / Test", "TODO: flaky under CI load — skip timeout assertion for now until clock mocking is added.", "YES", "TES", "Explicit + implicit test debt: disabled assertion inside test file."),
        ("Rust / Prod", "TODO: update module docstrings once the v2 public traits stabilize.", "YES", "DOC", "Explicit documentation debt."),
        ("JS/TS / Prod", "Workaround for upstream Safari 17 flexbox bug (#4812); remove after dropping Safari 17 support.", "YES", "DEP/COMPAT", "Explicit browser/platform compatibility workaround tied to upstream issue."),
        ("Python / Prod", "Placeholder authentication check for now — accepts any non-empty bearer token until JWT verification is wired up.", "YES", "INFRA/SEC", "Implicit security debt: bypassed authentication in production code."),
        ("C# / Prod", "FIXME: concurrent calls can trigger a race condition here and drop the last batch.", "YES", "DEFECT", "Explicitly acknowledged known bug / concurrency defect."),
        ("JS/TS / Test", "Mock implementation of PaymentGateway used to isolate OrderService unit tests.", "NO", "NOT-SATD", "Intentional unit-test double inside a test file; no shortcut or deferred work admitted."),
        ("JS/TS / Prod", "Render default placeholder value inside the search input field when query is empty.", "NO", "NOT-SATD", "UI attribute ('placeholder') domain collision, not technical debt."),
    ]
    for idx_r, rvals in enumerate(worked_examples):
        rnum = 33 + idx_r
        ws1.row_dimensions[rnum].height = 38
        for ci, val in enumerate(rvals, 1):
            c = ws1.cell(row=rnum, column=ci, value=val)
            c.font = font_mono if ci == 2 else (font_bold if ci in (3, 4) else font_body)
            c.fill = fill_gray if idx_r % 2 == 1 else fill_white
            c.border = cell_border
            c.alignment = Alignment(horizontal="center" if ci in (3, 4) else "left", vertical="top", wrap_text=True)

    ws1.column_dimensions["A"].width = 22
    ws1.column_dimensions["B"].width = 48
    ws1.column_dimensions["C"].width = 36
    ws1.column_dimensions["D"].width = 38
    ws1.column_dimensions["E"].width = 46

    # =========================================================================
    # Sheet 2: Blind_Sample
    # =========================================================================
    ws2 = wb.create_sheet(title="Blind_Sample")
    ws2.views.sheetView[0].showGridLines = True

    headers = [
        "sample_id",
        "language",
        "file_is_test",
        "comment_text",
        "is_satd_label",
        "debt_type",
        "notes",
    ]
    for ci, h in enumerate(headers, 1):
        c = ws2.cell(row=1, column=ci, value=h)
        c.font = font_th
        c.fill = fill_navy
        c.border = cell_border
        c.alignment = Alignment(horizontal="center" if ci != 4 else "left", vertical="center")
    ws2.row_dimensions[1].height = 26

    col_widths = {1: 13, 2: 14, 3: 13, 4: 92, 5: 16, 6: 16, 7: 34}
    for ci, w in col_widths.items():
        ws2.column_dimensions[get_column_letter(ci)].width = w

    for idx_row, (_, rec) in enumerate(blind_df.iterrows(), start=2):
        alt = idx_row % 2 == 1
        meta_fill = fill_gray if alt else fill_white
        txt_safe = sanitize_excel_string(rec["comment_text"])

        vals = [
            rec["sample_id"],
            rec["language"],
            "Yes" if rec["file_is_test"] else "No",
            txt_safe,
            "",
            "",
            "",
        ]
        for ci, val in enumerate(vals, 1):
            cell = ws2.cell(row=idx_row, column=ci, value=val)
            cell.border = cell_border
            if ci <= 4:
                cell.fill = meta_fill
                cell.font = font_mono if ci == 4 else (font_bold if ci == 1 else font_body)
                cell.alignment = Alignment(
                    horizontal="left" if ci == 4 else "center",
                    vertical="top",
                    wrap_text=(ci == 4),
                )
            else:
                cell.fill = fill_yellow
                cell.font = font_body
                cell.alignment = Alignment(
                    horizontal="center" if ci in (5, 6) else "left",
                    vertical="top",
                    wrap_text=(ci == 7),
                )
        ws2.row_dimensions[idx_row].height = estimate_row_height(txt_safe, col_width=92)

    last_row = len(blind_df) + 1
    ws2.freeze_panes = "A2"
    ws2.auto_filter.ref = f"A1:G{last_row}"

    # Excel dropdown DataValidations
    dv_satd = DataValidation(
        type="list",
        formula1='"' + ",".join(IS_SATD_VALUES) + '"',
        allow_blank=True,
    )
    dv_satd.promptTitle = "is_satd_label"
    dv_satd.prompt = "Select YES (true SATD), NO (not SATD / false positive), or UNSURE."
    dv_satd.errorTitle = "Invalid Label"
    dv_satd.error = "Value must be one of: YES, NO, UNSURE."
    ws2.add_data_validation(dv_satd)
    dv_satd.add(f"E2:E{last_row}")

    dv_dtype = DataValidation(
        type="list",
        formula1='"' + ",".join(DEBT_TYPE_VALUES) + '"',
        allow_blank=True,
    )
    dv_dtype.promptTitle = "debt_type"
    dv_dtype.prompt = "Select one of: C/D, REQ, TES, DOC, DEP/COMPAT, INFRA/SEC, DEFECT, NOT-SATD."
    dv_dtype.errorTitle = "Invalid Debt Type"
    dv_dtype.error = "Value must be one of the 8 rubric classes."
    ws2.add_data_validation(dv_dtype)
    dv_dtype.add(f"F2:F{last_row}")

    wb.save(out_path)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    df = pd.read_csv(DATA_CSV)
    df["text"] = df["text"].fillna("").astype(str)
    df["file"] = df["file"].fillna("").astype(str)
    df["agent_clean"] = df["agent"].fillna("Human").astype(str)
    df["stratum"] = df["author_type"] + "_" + df["kind"]
    df["file_is_test"] = df["file"].apply(classify_is_test_file)
    df["implicit_archetype"] = [
        classify_implicit_archetype(t) if k == "implicit" else "N/A (Explicit)"
        for k, t in zip(df["kind"], df["text"])
    ]

    # Exclude the 3 rows (0.12% of implicit) whose implicit trigger fell past the 600-char export cap
    trunc_mask = (df["kind"] == "implicit") & (df["implicit_archetype"] == "Truncated (>600c)")
    n_excluded_trunc = int(trunc_mask.sum())
    pool = df[~trunc_mask].copy()

    # 1. 60 AI Explicit (stratified across 5 agents, min 3/agent)
    ai_exp_pool = pool[pool["stratum"] == "ai_explicit"]
    s_ai_exp, q_ai_exp_agent = stratified_1d_sample(ai_exp_pool, "agent_clean", 60, min_quota=3, rng=rng)

    # 2. 60 AI Implicit (jointly stratified across 5 agents x 6 archetypes)
    ai_imp_pool = pool[pool["stratum"] == "ai_implicit"]
    s_ai_imp, q_ai_imp_agent, q_ai_imp_arch = stratified_2d_sample(
        ai_imp_pool, "agent_clean", "implicit_archetype", 60, min_row=3, min_col=4, rng=rng
    )

    # 3. 60 Human Explicit (stratified across languages, min 1/language)
    hu_exp_pool = pool[pool["stratum"] == "human_explicit"]
    s_hu_exp, q_hu_exp_lang = stratified_1d_sample(hu_exp_pool, "language", 60, min_quota=1, rng=rng)

    # 4. 60 Human Implicit (stratified across 6 archetypes, min 2/archetype)
    hu_imp_pool = pool[pool["stratum"] == "human_implicit"]
    s_hu_imp, q_hu_imp_arch = stratified_1d_sample(
        hu_imp_pool, "implicit_archetype", 60, min_quota=2, rng=rng
    )

    sampled = pd.concat([s_ai_exp, s_ai_imp, s_hu_exp, s_hu_imp], axis=0).reset_index(drop=True)
    assert len(sampled) == 240, f"Expected 240 rows, got {len(sampled)}"

    # Shuffle deterministically with fixed seed 42
    perm = rng.permutation(len(sampled))
    sampled = sampled.iloc[perm].reset_index(drop=True)
    sampled["sample_id"] = [f"SATD-{i:03d}" for i in range(1, len(sampled) + 1)]
    sampled["text_sha256"] = sampled["text"].apply(
        lambda s: hashlib.sha256(sanitize_excel_string(s).encode("utf-8")).hexdigest()[:16]
    )

    # Check if any sampled comment text mentions an AI agent name (transparency audit; not filtered)
    rx_agent_mention = re.compile(r"\b(?:copilot|claude|cursor|devin|jules)\b", re.I)
    n_agent_text_mentions = int(sampled["text"].str.contains(rx_agent_mention).sum())

    # Write secret answer key ONLY to _ANSWER_KEY_DO_NOT_SHARE.csv
    key_cols = [
        "sample_id",
        "stratum",
        "author_type",
        "agent",
        "kind",
        "implicit_archetype",
        "language",
        "file_is_test",
        "repo",
        "file",
        "pr_merged",
        "commit_url",
        "pr_url",
        "text_sha256",
    ]
    sampled[key_cols].to_csv(OUT_KEY, index=False, encoding="utf-8")

    # Build blind workbook
    blind_df = pd.DataFrame(
        {
            "sample_id": sampled["sample_id"],
            "language": sampled["language"],
            "file_is_test": sampled["file_is_test"],
            "comment_text": sampled["text"],
        }
    )
    build_workbook(blind_df, OUT_XLSX)

    # Write aggregate (non-leaking) manifest
    manifest: dict[str, Any] = {
        "seed": SEED,
        "total_sample_size": int(len(sampled)),
        "excluded_truncated_implicit_rows": n_excluded_trunc,
        "status": "AWAITING_TWO_INDEPENDENT_HUMAN_RATERS (no human labels generated or fabricated)",
        "blinding_columns_exposed_to_raters": ["sample_id", "language", "file_is_test", "comment_text"],
        "blinding_columns_withheld_in_key": [
            "stratum", "author_type", "agent", "kind", "implicit_archetype",
            "repo", "file", "pr_merged", "commit_url", "pr_url",
        ],
        "unfiltered_agent_name_mentions_in_comment_text": n_agent_text_mentions,
        "strata_counts": {k: int(v) for k, v in sampled["stratum"].value_counts().sort_index().items()},
        "ai_explicit_by_agent": {k: int(v) for k, v in sorted(q_ai_exp_agent.items())},
        "ai_implicit_by_agent": {k: int(v) for k, v in sorted(q_ai_imp_agent.items())},
        "ai_implicit_by_archetype": {k: int(v) for k, v in sorted(q_ai_imp_arch.items())},
        "human_explicit_by_language": {k: int(v) for k, v in sorted(q_hu_exp_lang.items())},
        "human_implicit_by_archetype": {k: int(v) for k, v in sorted(q_hu_imp_arch.items())},
        "file_is_test_by_stratum": {
            st: {
                "test": int(g["file_is_test"].sum()),
                "prod": int((~g["file_is_test"]).sum()),
            }
            for st, g in sampled.groupby("stratum")
        },
    }
    OUT_MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"Created blind rater workbook : {OUT_XLSX} ({OUT_XLSX.stat().st_size:,} bytes)")
    print(f"Created secret answer key    : {OUT_KEY} ({OUT_KEY.stat().st_size:,} bytes)")
    print(f"Created sampling manifest    : {OUT_MANIFEST}")
    print("Stratification summary:", json.dumps(manifest["strata_counts"]))


if __name__ == "__main__":
    main()
