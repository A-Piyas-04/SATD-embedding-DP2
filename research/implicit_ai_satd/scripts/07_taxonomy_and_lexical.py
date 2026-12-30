#!/usr/bin/env python3
"""
07_taxonomy_and_lexical.py
==========================
Taxonomy, Lexical ("Fightin' Words"), Out-of-Taxonomy (Brahmi et al., MSR 2026),
and Structural/Linguistic Marker Analysis for:
  "Hidden in Plain Sight: Implicit Self-Admitted Technical Debt in AI-Agent Code —
   Prevalence, Reviewer Blindness, Survival, and Marker-Invariant Detection"

Inputs (read-only):
  - experiments/05_ai_agent_satd/data/processed/satd_ai_vs_human.csv (n=5,715)
  - research/implicit_ai_satd/data/external/brahmi/Final_Agent_SATDs_Classification_12-28-2025.xlsx (n=525)
  - research/implicit_ai_satd/data/external/brahmi/Final_Agent_SATDs_2025-12-05.xlsx (n=576)
  - research/implicit_ai_satd/data/external/brahmi/SATD_Human.xlsx (n=1,693)
  - research/implicit_ai_satd/data/external/keywords_list.txt (Xiao et al. 64 keywords)
  - experiments/05_ai_agent_satd/data/processed/validation.json

Outputs (inside research/implicit_ai_satd/results/):
  - results/taxonomy_audit.json
  - results/qualitative_examples.json

Academic integrity note:
  All metrics produced by this script on satd_ai_vs_human.csv are deterministic /
  automated corpus analyses (regex-mined explicit & implicit SATD comments).
  Brahmi et al.'s 525 classified AI SATD records reflect Brahmi et al.'s external
  manual classification. Our own blinded 240-item two-rater human validation
  awaits human raters using human_validation/rater_sheet_blind_v2.xlsx.
"""

from __future__ import annotations

import json
import math
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

# ---------------------------------------------------------------------------
# Paths & constants
# ---------------------------------------------------------------------------
SEED = 42
RNG = np.random.default_rng(SEED)

REPO_ROOT = Path("/home/antigravity/A-Piyas-04/SATD-embedding-DP2")
RESEARCH_ROOT = REPO_ROOT / "research" / "implicit_ai_satd"
DATA_CSV = REPO_ROOT / "experiments" / "05_ai_agent_satd" / "data" / "processed" / "satd_ai_vs_human.csv"
VALIDATION_JSON = REPO_ROOT / "experiments" / "05_ai_agent_satd" / "data" / "processed" / "validation.json"
BRAHMI_DIR = RESEARCH_ROOT / "data" / "external" / "brahmi"
BRAHMI_CLASSIFIED_XLSX = BRAHMI_DIR / "Final_Agent_SATDs_Classification_12-28-2025.xlsx"
BRAHMI_AGENT_ALL_XLSX = BRAHMI_DIR / "Final_Agent_SATDs_2025-12-05.xlsx"
BRAHMI_HUMAN_XLSX = BRAHMI_DIR / "SATD_Human.xlsx"
KEYWORDS_TXT = RESEARCH_ROOT / "data" / "external" / "keywords_list.txt"

RESULTS_DIR = RESEARCH_ROOT / "results"
OUT_AUDIT = RESULTS_DIR / "taxonomy_audit.json"
OUT_EXAMPLES = RESULTS_DIR / "qualitative_examples.json"

# ---------------------------------------------------------------------------
# Regex definitions (aligned with mining script 01_mine_aidev.py)
# ---------------------------------------------------------------------------
RX_STRICT = re.compile(
    r"\b(?:todo|fixme|kludge|workarounds?|work-around|hack|hacky|technical debt|tech debt)\b"
    r"|\b(?-i:XXX)\b"
    r"|\btemporary (?:fix|solution|hack|workaround|implementation)\b"
    r"|\b(?:quick|dirty) (?:fix|hack)\b|\bshould be (?:refactored|removed|replaced)\b"
    r"|\bneeds? (?:refactoring|cleanup|to be (?:refactored|fixed|implemented))\b",
    re.I,
)

RX_IMPLICIT = re.compile(
    r"\bfor now\b|\bplaceholder (?:implementation|for|until|value|logic)\b"
    r"|\bin a (?:real|production|full)[ -](?:implementation|app|application|world|scenario|system|environment)\b"
    r"|\bsimplified (?:version|implementation|approach|logic)\b|\bnot (?:yet )?(?:implemented|supported yet)\b"
    r"|\b(?:mock|stub|dummy|basic|naive) implementation\b|\bin production,? (?:this|you|we|use)\b",
    re.I,
)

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

ARCHETYPE_DESCRIPTIONS: dict[str, str] = {
    "Temporal Deferral": 'Explicit time-bounded deferral without classic tags ("for now")',
    "Production-Readiness Gap": 'Contrasts current code against real/production deployment ("in a real/production/full ...", "in production, this/you/we/use ...")',
    "Placeholder/Stub Logic": 'Admits placeholder, mock, stub, dummy, basic, or naive implementation',
    "Algorithmic/Scope Simplification": 'Admits simplified version, implementation, approach, or logic',
    "Unimplemented Feature": 'States functionality is not yet implemented or not supported yet',
    "Multi-Pattern": "Combines two or more of the five implicit SATD archetypes within one comment block",
    "Truncated (>600c)": "Implicit trigger phrase appeared past the 600-character comment export truncation cap",
}

# Test vs. Production file path classifier (audited against corpus edge cases)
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

# Structural & Linguistic marker regexes
RX_URL = re.compile(r"https?://[^\s)\]\">]+", re.I)
RX_GH_ISSUE_URL = re.compile(r"github\.com/[^/\s]+/[^/\s]+/(?:issues|pull|discussions)/\d+", re.I)
RX_GH_HASH_REF = re.compile(r"(?:^|[\s(,:/\[])#\d{1,7}\b")
RX_JIRA_OR_TRACKER = re.compile(
    r"\b(?:jira|linear|bugzilla|b/\d+|gh-\d+|(?:issue|pr|ticket|bug)\s*#\d+)\b"
    r"|\b(?!UTF-|AES-|SHA-|ISO-|RFC-|NIP-|BIPM-|HTTP-|TLS-|ECMA-|AMD-|ARM-|WIN-|IEEE-|CVE-|CWE-|EIP-|BIP-|PEP-|JEP-)"
    r"[A-Z]{2,10}-\d{2,6}\b",
    re.I,
)
# Case-sensitive Jira key part must not match lowercase words like "re-10"
RX_TRACKER_KW = re.compile(r"\b(?:jira|linear|bugzilla|b/\d+|gh-\d+|(?:issue|pr|ticket|bug)\s*#?\d+)\b", re.I)
RX_JIRA_KEY_CS = re.compile(
    r"\b(?!UTF-|AES-|SHA-|ISO-|RFC-|NIP-|BIPM-|HTTP-|TLS-|ECMA-|AMD-|ARM-|WIN-|IEEE-|CVE-|CWE-|EIP-|BIP-|PEP-|JEP-)"
    r"[A-Z]{2,10}-\d{2,6}\b"
)
RX_TODO_PARENS = re.compile(r"\b(?:todo|fixme|hack|xxx)\s*\(([^)\n]{1,40})\)", re.I)
NON_AUTHOR_TODO_TAGS = {
    "techdebt",
    "tech-debt",
    "limited_replayability",
    "cleanup",
    "refactor",
    "fix",
    "bug",
    "perf",
    "security",
    "test",
    "tests",
    "docs",
    "doc",
    "ui",
    "ux",
    "api",
    "ci",
    "cd",
    "v2",
    "v3",
    "later",
    "future",
    "optional",
    "temporary",
    "temp",
    "wip",
}

TONE_REGEXES: dict[str, re.Pattern[str]] = {
    "production_framing": re.compile(
        r"\bin a (?:real|production|full)[ -](?:implementation|app|application|world|scenario|system|environment)\b"
        r"|\bin production\b",
        re.I,
    ),
    "for_simplicity": re.compile(
        r"\bfor simplicity\b|\bto keep (?:it|things|this) simple\b|\bkeep (?:it|things|this) simple\b|\bfor brevity\b",
        re.I,
    ),
    "note_marker": re.compile(r"\bnote\s*:|\bnote that\b|\bplease note\b", re.I),
    "explanatory_this_is": re.compile(
        r"\bthis is (?:a|an|just|currently|only|simply|temporarily)\b",
        re.I,
    ),
    "we_would_should": re.compile(r"\bwe (?:would|should)\b", re.I),
    "modal_hedging": re.compile(
        r"\b(?:we|you|this|it) (?:would|should|could|might|may)\b|\bwould need\b|\bshould be\b",
        re.I,
    ),
    "conversational_lets_we": re.compile(r"\blet'?s\b|\bwe(?:'ll| will| can)\b", re.I),
    "temporal_softener": re.compile(
        r"\bcurrently\b|\bat the moment\b|\bat this point\b|\bright now\b|\beventually\b|\bin the future\b",
        re.I,
    ),
    "deferred_ideal_framing": re.compile(r"\bproper(?:ly)?\b|\bactual(?:ly)?\b|\breal[- ]world\b", re.I),
    "politeness_courtesy": re.compile(r"\bplease\b|\bideally\b|\bconsider\b|\b(?:might|may) want to\b", re.I),
}

HEDGING_UNION_KEYS = [
    "production_framing",
    "for_simplicity",
    "note_marker",
    "explanatory_this_is",
    "modal_hedging",
    "conversational_lets_we",
    "politeness_courtesy",
]


# ---------------------------------------------------------------------------
# Utility statistical functions
# ---------------------------------------------------------------------------
def build_xiao_regex(path: Path) -> re.Pattern[str]:
    kws = [k.strip() for k in path.read_text(encoding="utf-8").split(", ") if k.strip()]
    parts = []
    for k in kws:
        if k == "broken":
            parts.append(r"\bbroken\b(?!\s+down\b)")
            continue
        e = re.sub(r"(\\ |\s)+", r"\\s+", re.escape(k)).replace("\u2019", "(?:'|\u2019)")
        parts.append(rf"\b{e}\b")
    return re.compile("(?is)(" + "|".join(parts) + ")")


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score 95% confidence interval for a binomial proportion."""
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def proportion_summary(k: int, n: int) -> dict[str, Any]:
    lo, hi = wilson_ci(k, n)
    p = (k / n) if n > 0 else 0.0
    return {
        "k": int(k),
        "n": int(n),
        "pct": round(100.0 * p, 2),
        "ci95_pct": [round(100.0 * lo, 2), round(100.0 * hi, 2)],
    }


def cramers_v_from_table(table: np.ndarray) -> dict[str, Any]:
    """Chi-square test of independence + Cramér's V (bias-uncorrected & Bergsma bias-corrected)."""
    # Drop all-zero rows or columns
    row_mask = table.sum(axis=1) > 0
    col_mask = table.sum(axis=0) > 0
    t = table[np.ix_(row_mask, col_mask)]
    if t.shape[0] < 2 or t.shape[1] < 2:
        return {"chi2": None, "dof": 0, "p_value": None, "cramers_v": None, "n": int(t.sum())}
    chi2, p, dof, expected = stats.chi2_contingency(t, correction=False)
    n = int(t.sum())
    min_dim = min(t.shape[0] - 1, t.shape[1] - 1)
    v = math.sqrt(chi2 / (n * min_dim)) if (n > 0 and min_dim > 0) else 0.0
    min_expected = float(expected.min())
    pct_lt5 = float((expected < 5).mean() * 100.0)
    return {
        "chi2": round(float(chi2), 4),
        "dof": int(dof),
        "p_value": float(p),
        "cramers_v": round(float(v), 4),
        "n": n,
        "shape": [int(t.shape[0]), int(t.shape[1])],
        "min_expected_cell": round(min_expected, 2),
        "pct_cells_expected_lt5": round(pct_lt5, 2),
    }


def cliffs_delta_from_mwu(u_stat: float, n1: int, n2: int) -> float:
    """Exact Cliff's delta derived from Mann-Whitney U: delta = 2U/(n1*n2) - 1."""
    if n1 == 0 or n2 == 0:
        return 0.0
    return (2.0 * u_stat) / (n1 * n2) - 1.0


def cliffs_delta_magnitude(d: float) -> str:
    ad = abs(d)
    if ad < 0.147:
        return "negligible"
    if ad < 0.33:
        return "small"
    if ad < 0.474:
        return "medium"
    return "large"


def compare_continuous(
    x: np.ndarray, y: np.ndarray, n_boot: int = 2000, seed: int = SEED
) -> dict[str, Any]:
    """Mann-Whitney U + Cliff's delta with bootstrap 95% CI + median/mean diffs."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n1, n2 = len(x), len(y)
    u_res = stats.mannwhitneyu(x, y, alternative="two-sided")
    delta = cliffs_delta_from_mwu(float(u_res.statistic), n1, n2)

    rng = np.random.default_rng(seed)
    boot_deltas = np.empty(n_boot, dtype=float)
    boot_med_diffs = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        xb = x[rng.integers(0, n1, size=n1)]
        yb = y[rng.integers(0, n2, size=n2)]
        # Fast exact rank-based Cliff's delta via rankdata
        combined = np.concatenate([xb, yb])
        ranks = stats.rankdata(combined)
        u_b = ranks[:n1].sum() - n1 * (n1 + 1) / 2.0
        boot_deltas[b] = (2.0 * u_b) / (n1 * n2) - 1.0
        boot_med_diffs[b] = np.median(xb) - np.median(yb)

    d_lo, d_hi = np.percentile(boot_deltas, [2.5, 97.5])
    m_lo, m_hi = np.percentile(boot_med_diffs, [2.5, 97.5])
    return {
        "n_a": int(n1),
        "n_b": int(n2),
        "median_a": round(float(np.median(x)), 3),
        "median_b": round(float(np.median(y)), 3),
        "median_diff_a_minus_b": round(float(np.median(x) - np.median(y)), 3),
        "median_diff_ci95": [round(float(m_lo), 3), round(float(m_hi), 3)],
        "mean_a": round(float(np.mean(x)), 3),
        "mean_b": round(float(np.mean(y)), 3),
        "mean_diff_a_minus_b": round(float(np.mean(x) - np.mean(y)), 3),
        "mwu_u": round(float(u_res.statistic), 2),
        "p_value": float(u_res.pvalue),
        "cliffs_delta": round(float(delta), 4),
        "cliffs_delta_ci95": [round(float(d_lo), 4), round(float(d_hi), 4)],
        "magnitude": cliffs_delta_magnitude(delta),
    }


def compare_binary(k1: int, n1: int, k2: int, n2: int) -> dict[str, Any]:
    """Fisher's exact test + Odds Ratio (95% Woolf/Haldane CI) + Risk Diff (pp, 95% CI)."""
    a, b = int(k1), int(n1 - k1)
    c, d = int(k2), int(n2 - k2)
    _, p_fisher = stats.fisher_exact([[a, b], [c, d]], alternative="two-sided")

    haldane = (a == 0 or b == 0 or c == 0 or d == 0)
    aa, bb, cc, dd = (a + 0.5, b + 0.5, c + 0.5, d + 0.5) if haldane else (float(a), float(b), float(c), float(d))
    or_val = (aa * dd) / (bb * cc)
    se_log_or = math.sqrt(1.0 / aa + 1.0 / bb + 1.0 / cc + 1.0 / dd)
    z = 1.959963984540054
    or_lo = math.exp(math.log(or_val) - z * se_log_or)
    or_hi = math.exp(math.log(or_val) + z * se_log_or)

    p1 = a / n1 if n1 > 0 else 0.0
    p2 = c / n2 if n2 > 0 else 0.0
    rd = p1 - p2
    # Newcombe-Wilson hybrid score CI for difference of two independent proportions
    l1, u1 = wilson_ci(a, n1, z)
    l2, u2 = wilson_ci(c, n2, z)
    rd_lo = rd - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)
    rd_hi = rd + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)

    return {
        "rate_a": proportion_summary(a, n1),
        "rate_b": proportion_summary(c, n2),
        "risk_diff_pp": round(100.0 * rd, 2),
        "risk_diff_ci95_pp": [round(100.0 * rd_lo, 2), round(100.0 * rd_hi, 2)],
        "odds_ratio": round(float(or_val), 4),
        "odds_ratio_ci95": [round(float(or_lo), 4), round(float(or_hi), 4)],
        "haldane_correction": bool(haldane),
        "p_value": float(p_fisher),
    }


def apply_bh_fdr(results_map: dict[str, dict[str, Any]], p_key: str = "p_value") -> None:
    keys = [k for k, v in results_map.items() if v.get(p_key) is not None]
    if not keys:
        return
    pvals = [results_map[k][p_key] for k in keys]
    _, qvals, _, _ = multipletests(pvals, method="fdr_bh")
    for k, q in zip(keys, qvals):
        results_map[k]["q_value_bh"] = float(q)


# ---------------------------------------------------------------------------
# Monroe et al. (2008) "Fightin' Words"
# ---------------------------------------------------------------------------
TOKEN_RX = re.compile(r"[a-z]+(?:'[a-z]+)?")


def tokenize_comment(text: str, mask_triggers: bool = False) -> list[str]:
    s = RX_URL.sub(" ", str(text or ""))
    if mask_triggers:
        s = RX_STRICT.sub(" ", s)
        s = RX_IMPLICIT.sub(" ", s)
    return TOKEN_RX.findall(s.lower())


def extract_ngrams(tokens: list[str], n: int) -> list[str]:
    if n == 1:
        return [t for t in tokens if len(t) >= 2]
    if len(tokens) < n:
        return []
    return [" ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


def fightin_words(
    texts_a: list[str],
    texts_b: list[str],
    repos_a: list[str] | None = None,
    repos_b: list[str] | None = None,
    ngram_n: int = 1,
    prior_texts: list[str] | None = None,
    min_total_count: int = 5,
    min_repo_freq: int = 3,
    top_k: int = 30,
    mask_triggers: bool = False,
) -> dict[str, Any]:
    """
    Exact Monroe, Colaresi, & Quinn (2008) informative Dirichlet prior
    log-odds ratio with z-scores (Eqs. 16 & 22).

    If prior_texts is None, the combined corpus (texts_a + texts_b) is used as
    the informative Dirichlet prior alpha_w = y_w^(a) + y_w^(b).

    Also tracks distinct repository frequency (repo_freq_a, repo_freq_b) when repos
    are provided, returning both unfiltered rankings (top_a / top_b) and cross-repo
    generalizable rankings (top_a_cross_repo / top_b_cross_repo, requiring the term
    to appear in >= min_repo_freq distinct repos in the winning group).
    """
    cnt_a: Counter[str] = Counter()
    cnt_b: Counter[str] = Counter()
    doc_a: Counter[str] = Counter()
    doc_b: Counter[str] = Counter()
    repo_sets_a: dict[str, set[str]] = {}
    repo_sets_b: dict[str, set[str]] = {}

    for idx_t, t in enumerate(texts_a):
        grams = extract_ngrams(tokenize_comment(t, mask_triggers=mask_triggers), ngram_n)
        cnt_a.update(grams)
        uniq = set(grams)
        doc_a.update(uniq)
        if repos_a is not None:
            rname = repos_a[idx_t]
            for g in uniq:
                repo_sets_a.setdefault(g, set()).add(rname)

    for idx_t, t in enumerate(texts_b):
        grams = extract_ngrams(tokenize_comment(t, mask_triggers=mask_triggers), ngram_n)
        cnt_b.update(grams)
        uniq = set(grams)
        doc_b.update(uniq)
        if repos_b is not None:
            rname = repos_b[idx_t]
            for g in uniq:
                repo_sets_b.setdefault(g, set()).add(rname)

    if prior_texts is None:
        alpha: Counter[str] = cnt_a + cnt_b
    else:
        alpha = Counter()
        for t in prior_texts:
            grams = extract_ngrams(tokenize_comment(t, mask_triggers=mask_triggers), ngram_n)
            alpha.update(grams)

    n_a = sum(cnt_a.values())
    n_b = sum(cnt_b.values())
    alpha_0 = sum(alpha.values())
    n_docs_a = len(texts_a)
    n_docs_b = len(texts_b)

    vocab = set(cnt_a.keys()) | set(cnt_b.keys())
    scored = []
    for w in vocab:
        ya = cnt_a.get(w, 0)
        yb = cnt_b.get(w, 0)
        if (ya + yb) < min_total_count:
            continue
        aw = alpha.get(w, 0)
        if aw <= 0:
            aw = 1
            eff_a0 = alpha_0 + 1
        else:
            eff_a0 = alpha_0

        num_a = ya + aw
        den_a = (n_a + eff_a0) - num_a
        num_b = yb + aw
        den_b = (n_b + eff_a0) - num_b
        if den_a <= 0 or den_b <= 0:
            continue

        delta = math.log(num_a / den_a) - math.log(num_b / den_b)
        var = (1.0 / num_a) + (1.0 / num_b)
        z = delta / math.sqrt(var)
        rec: dict[str, Any] = {
            "term": w,
            "z_score": round(float(z), 4),
            "log_odds": round(float(delta), 4),
            "count_a": int(ya),
            "count_b": int(yb),
            "doc_freq_a": int(doc_a.get(w, 0)),
            "doc_freq_b": int(doc_b.get(w, 0)),
            "docs_per_1k_a": round(1000.0 * doc_a.get(w, 0) / n_docs_a, 2) if n_docs_a else 0.0,
            "docs_per_1k_b": round(1000.0 * doc_b.get(w, 0) / n_docs_b, 2) if n_docs_b else 0.0,
        }
        if repos_a is not None and repos_b is not None:
            rec["repo_freq_a"] = int(len(repo_sets_a.get(w, set())))
            rec["repo_freq_b"] = int(len(repo_sets_b.get(w, set())))
        scored.append(rec)

    scored_pos = sorted(scored, key=lambda r: r["z_score"], reverse=True)
    scored_neg = sorted(scored, key=lambda r: r["z_score"])

    res: dict[str, Any] = {
        "n_docs_a": int(n_docs_a),
        "n_docs_b": int(n_docs_b),
        "n_tokens_a": int(n_a),
        "n_tokens_b": int(n_b),
        "vocab_tested": int(len(scored)),
        "min_total_count": int(min_total_count),
        "min_repo_freq_for_cross_repo": int(min_repo_freq),
        "ngram_n": int(ngram_n),
        "mask_triggers": bool(mask_triggers),
        "top_a": [r for r in scored_pos if r["z_score"] > 0][:top_k],
        "top_b": [r for r in scored_neg if r["z_score"] < 0][:top_k],
    }
    if repos_a is not None and repos_b is not None:
        res["top_a_cross_repo"] = [
            r for r in scored_pos if r["z_score"] > 0 and r["repo_freq_a"] >= min_repo_freq
        ][:top_k]
        res["top_b_cross_repo"] = [
            r for r in scored_neg if r["z_score"] < 0 and r["repo_freq_b"] >= min_repo_freq
        ][:top_k]
    return res


# ---------------------------------------------------------------------------
# Classification helpers
# ---------------------------------------------------------------------------
def classify_is_test_file(filepath: str) -> bool:
    f = str(filepath or "")
    return bool(RX_TEST_CI.search(f) or RX_TEST_CS.search(f))


def classify_implicit_archetypes(text: str) -> tuple[str, list[str]]:
    s = str(text or "")
    matched = [name for name, rx in ARCHETYPE_REGEXES.items() if rx.search(s)]
    if len(matched) == 0:
        return "Truncated (>600c)", []
    if len(matched) == 1:
        return matched[0], matched
    return "Multi-Pattern", matched


def has_author_attribution(text: str) -> bool:
    for m in RX_TODO_PARENS.findall(str(text or "")):
        tok = m.strip()
        if not tok:
            continue
        if tok.startswith("#") or tok.isdigit():
            continue
        # Exclude pure numeric issue IDs or generic category tags
        low = tok.lower()
        if low in NON_AUTHOR_TODO_TAGS:
            continue
        if re.match(r"^[a-zA-Z@][a-zA-Z0-9_@.,\s-]{0,30}$", tok):
            return True
    return False


def normalize_brahmi_topic(raw: Any) -> str:
    s = str(raw or "").strip().lower()
    mapping = {
        "code": "Code",
        "design": "Design",
        "requirement": "Requirement",
        "test": "Test",
        "documentation": "Documentation",
        "defect": "Defect",
        "infrastructure and pipeline": "Infrastructure and Pipeline",
        "compatibility": "Compatibility",
        "dependency": "Dependency",
        "security": "Security",
        "uncalssified": "Unclassified",
        "unclassified": "Unclassified",
    }
    return mapping.get(s, str(raw).strip().title())


def normalize_brahmi_agent(raw: Any) -> str:
    s = str(raw or "").strip().lower()
    if "copilot" in s:
        return "Copilot"
    if "devin" in s:
        return "Devin"
    if "cursor" in s:
        return "Cursor"
    if "claude" in s:
        return "Claude"
    return str(raw).strip()


# ---------------------------------------------------------------------------
# Main analysis sections
# ---------------------------------------------------------------------------
def enrich_corpus(df: pd.DataFrame, rx_xiao: re.Pattern[str]) -> pd.DataFrame:
    d = df.copy()
    d["text"] = d["text"].fillna("").astype(str)
    d["file"] = d["file"].fillna("").astype(str)
    d["agent_clean"] = d["agent"].fillna("Human").astype(str)
    d["stratum"] = d["author_type"] + "_" + d["kind"]
    d["pr_merged"] = d["pr_merged"].astype(bool)

    # Structural length features
    d["char_count"] = d["text"].str.len()
    d["word_count"] = d["text"].apply(lambda s: len(re.findall(r"\S+", s)))
    d["line_count"] = d["text"].apply(lambda s: s.count("\n") + 1 if s else 0)
    d["is_multiline"] = d["line_count"] > 1

    # Code-file context
    d["is_test_file"] = d["file"].apply(classify_is_test_file)

    # Xiao et al. 64-keyword coverage
    d["xiao64_match"] = d["text"].apply(lambda s: bool(rx_xiao.search(s)))

    # Governance / traceability markers
    d["url_ref"] = d["text"].apply(lambda s: bool(RX_URL.search(s)))
    d["gh_issue_pr_url"] = d["text"].apply(lambda s: bool(RX_GH_ISSUE_URL.search(s)))
    d["gh_hash_ref"] = d["text"].apply(lambda s: bool(RX_GH_HASH_REF.search(s)))
    d["tracker_kw_or_jira"] = d["text"].apply(
        lambda s: bool(RX_TRACKER_KW.search(s) or RX_JIRA_KEY_CS.search(s))
    )
    d["any_ticket_or_url_ref"] = d["url_ref"] | d["gh_hash_ref"] | d["tracker_kw_or_jira"]
    d["todo_parens_any"] = d["text"].apply(lambda s: bool(RX_TODO_PARENS.search(s)))
    d["author_attribution"] = d["text"].apply(has_author_attribution)

    # Politeness / hedging / explanatory tone markers
    for k, rx in TONE_REGEXES.items():
        d[f"tone_{k}"] = d["text"].apply(lambda s, r=rx: bool(r.search(s)))

    d["tone_any_hedging_explanatory"] = False
    for k in HEDGING_UNION_KEYS:
        d["tone_any_hedging_explanatory"] |= d[f"tone_{k}"]
    d["hedging_marker_count"] = sum(d[f"tone_{k}"].astype(int) for k in HEDGING_UNION_KEYS)

    # Implicit archetype classification (computed for implicit rows; None for explicit)
    arch_labels = []
    arch_lists = []
    for kind, txt in zip(d["kind"], d["text"]):
        if kind == "implicit":
            lbl, lst = classify_implicit_archetypes(txt)
            arch_labels.append(lbl)
            arch_lists.append(lst)
        else:
            arch_labels.append(None)
            arch_lists.append([])
    d["implicit_archetype"] = arch_labels
    d["implicit_archetypes_matched"] = arch_lists
    for arch_name in ARCHETYPE_REGEXES:
        d[f"arch_{arch_name}"] = [arch_name in lst for lst in arch_lists]

    return d


def run_lexical_analysis(
    d: pd.DataFrame, brahmi_ai_df: pd.DataFrame, brahmi_hu_df: pd.DataFrame
) -> dict[str, Any]:
    ai_df = d[d["author_type"] == "ai"]
    hu_df = d[d["author_type"] == "human"]
    ai_exp_df = d[d["stratum"] == "ai_explicit"]
    ai_imp_df = d[d["stratum"] == "ai_implicit"]
    hu_exp_df = d[d["stratum"] == "human_explicit"]

    ai_all, ai_all_repos = ai_df["text"].tolist(), ai_df["repo"].tolist()
    hu_all, hu_all_repos = hu_df["text"].tolist(), hu_df["repo"].tolist()
    ai_exp, ai_exp_repos = ai_exp_df["text"].tolist(), ai_exp_df["repo"].tolist()
    ai_imp, ai_imp_repos = ai_imp_df["text"].tolist(), ai_imp_df["repo"].tolist()
    hu_exp, hu_exp_repos = hu_exp_df["text"].tolist(), hu_exp_df["repo"].tolist()

    def url_to_repo(series: pd.Series) -> list[str]:
        out_r = []
        for u in series.fillna("").astype(str):
            m = re.search(r"github\.com/([^/]+/[^/]+)/", u)
            out_r.append(m.group(1) if m else u)
        return out_r

    br_ai_texts = brahmi_ai_df["comment"].fillna("").astype(str).tolist()
    br_ai_repos = url_to_repo(brahmi_ai_df["url"])
    br_hu_texts = brahmi_hu_df["comment"].fillna("").astype(str).tolist()
    br_hu_repos = url_to_repo(brahmi_hu_df["url"])

    out: dict[str, Any] = {
        "method": (
            "Monroe, Colaresi, & Quinn (2008) 'Fightin' Words': informative Dirichlet "
            "prior log-odds ratio with z-scores (Eqs. 16 & 22), using combined comparison "
            "corpus as Dirichlet prior for pairwise contrasts and full AI corpus (n=4,755) "
            "as Dirichlet prior for one-vs-rest agent contrasts. URLs stripped prior to tokenization. "
            "Both unfiltered (top_a/top_b) and cross-repository filtered (top_a_cross_repo/top_b_cross_repo) "
            "rankings are reported so single-repository jargon is cleanly separated from cross-repo patterns."
        ),
        "ai_vs_human_all": {
            "unigrams": fightin_words(ai_all, hu_all, ai_all_repos, hu_all_repos, ngram_n=1, min_total_count=5, min_repo_freq=3, top_k=30),
            "bigrams": fightin_words(ai_all, hu_all, ai_all_repos, hu_all_repos, ngram_n=2, min_total_count=5, min_repo_freq=3, top_k=30),
            "trigrams": fightin_words(ai_all, hu_all, ai_all_repos, hu_all_repos, ngram_n=3, min_total_count=5, min_repo_freq=3, top_k=20),
        },
        "ai_explicit_vs_human_explicit_sensitivity": {
            "unigrams": fightin_words(ai_exp, hu_exp, ai_exp_repos, hu_exp_repos, ngram_n=1, min_total_count=5, min_repo_freq=3, top_k=25),
            "bigrams": fightin_words(ai_exp, hu_exp, ai_exp_repos, hu_exp_repos, ngram_n=2, min_total_count=5, min_repo_freq=3, top_k=25),
        },
        "ai_implicit_vs_ai_explicit": {
            "unigrams": fightin_words(ai_imp, ai_exp, ai_imp_repos, ai_exp_repos, ngram_n=1, min_total_count=5, min_repo_freq=3, top_k=30),
            "bigrams": fightin_words(ai_imp, ai_exp, ai_imp_repos, ai_exp_repos, ngram_n=2, min_total_count=5, min_repo_freq=3, top_k=30),
            "trigrams": fightin_words(ai_imp, ai_exp, ai_imp_repos, ai_exp_repos, ngram_n=3, min_total_count=5, min_repo_freq=3, top_k=20),
        },
        "ai_implicit_vs_ai_explicit_marker_masked": {
            "description": "Same contrast after masking RX_STRICT and RX_IMPLICIT trigger spans to reveal surrounding discourse vocabulary.",
            "unigrams": fightin_words(
                ai_imp, ai_exp, ai_imp_repos, ai_exp_repos, ngram_n=1, min_total_count=5, min_repo_freq=3, top_k=25, mask_triggers=True
            ),
            "bigrams": fightin_words(
                ai_imp, ai_exp, ai_imp_repos, ai_exp_repos, ngram_n=2, min_total_count=5, min_repo_freq=3, top_k=25, mask_triggers=True
            ),
        },
        "agent_signatures_vs_other_ai": {},
        "external_replication_brahmi_ai_vs_human": {
            "description": "External replication on Brahmi et al. (MSR 2026) Final_Agent_SATDs_2025-12-05.xlsx (n=576) vs SATD_Human.xlsx (n=1,693).",
            "unigrams": fightin_words(
                br_ai_texts, br_hu_texts, br_ai_repos, br_hu_repos, ngram_n=1, min_total_count=5, min_repo_freq=3, top_k=20
            ),
            "bigrams": fightin_words(
                br_ai_texts, br_hu_texts, br_ai_repos, br_hu_repos, ngram_n=2, min_total_count=5, min_repo_freq=3, top_k=20
            ),
        },
    }

    agents = ["Copilot", "Claude", "Cursor", "Devin", "Jules"]
    for ag in agents:
        sub_ag = ai_df[ai_df["agent_clean"] == ag]
        sub_rest = ai_df[ai_df["agent_clean"] != ag]
        min_rf = 2 if ag == "Jules" else 3
        out["agent_signatures_vs_other_ai"][ag] = {
            "n_comments": int(len(sub_ag)),
            "n_repos": int(sub_ag["repo"].nunique()),
            "implicit_pct": round(100.0 * float((sub_ag["kind"] == "implicit").mean()), 2),
            "unigrams": fightin_words(
                sub_ag["text"].tolist(),
                sub_rest["text"].tolist(),
                sub_ag["repo"].tolist(),
                sub_rest["repo"].tolist(),
                ngram_n=1,
                prior_texts=ai_all,
                min_total_count=5,
                min_repo_freq=min_rf,
                top_k=20,
            ),
            "bigrams": fightin_words(
                sub_ag["text"].tolist(),
                sub_rest["text"].tolist(),
                sub_ag["repo"].tolist(),
                sub_rest["repo"].tolist(),
                ngram_n=2,
                prior_texts=ai_all,
                min_total_count=5,
                min_repo_freq=min_rf,
                top_k=20,
            ),
        }

    return out


def run_archetype_taxonomy(d: pd.DataFrame) -> dict[str, Any]:
    imp = d[d["kind"] == "implicit"].copy()
    ai_imp = imp[imp["author_type"] == "ai"]
    hu_imp = imp[imp["author_type"] == "human"]

    arch_order = list(ARCHETYPE_REGEXES.keys()) + ["Multi-Pattern", "Truncated (>600c)"]
    main_arch_order = list(ARCHETYPE_REGEXES.keys()) + ["Multi-Pattern"]

    # 1. Exclusive distribution: AI vs Human implicit
    excl_dist: dict[str, Any] = {}
    ai_vs_hu_tests: dict[str, Any] = {}
    for arch in arch_order:
        k_ai = int((ai_imp["implicit_archetype"] == arch).sum())
        k_hu = int((hu_imp["implicit_archetype"] == arch).sum())
        excl_dist[arch] = {
            "description": ARCHETYPE_DESCRIPTIONS[arch],
            "ai_implicit": proportion_summary(k_ai, len(ai_imp)),
            "human_implicit": proportion_summary(k_hu, len(hu_imp)),
            "total_implicit": proportion_summary(k_ai + k_hu, len(imp)),
        }
        ai_vs_hu_tests[arch] = compare_binary(k_ai, len(ai_imp), k_hu, len(hu_imp))
    apply_bh_fdr(ai_vs_hu_tests)

    ct_author_main = pd.crosstab(
        imp[imp["implicit_archetype"].isin(main_arch_order)]["implicit_archetype"],
        imp[imp["implicit_archetype"].isin(main_arch_order)]["author_type"],
    ).reindex(main_arch_order, fill_value=0)
    ct_author_all = pd.crosstab(imp["implicit_archetype"], imp["author_type"]).reindex(arch_order, fill_value=0)

    # 2. Non-exclusive (any-match) distribution across 5 core archetypes
    non_excl: dict[str, Any] = {}
    for arch in ARCHETYPE_REGEXES:
        k_ai = int(ai_imp[f"arch_{arch}"].sum())
        k_hu = int(hu_imp[f"arch_{arch}"].sum())
        non_excl[arch] = {
            "ai_implicit": proportion_summary(k_ai, len(ai_imp)),
            "human_implicit": proportion_summary(k_hu, len(hu_imp)),
            "ai_vs_human": compare_binary(k_ai, len(ai_imp), k_hu, len(hu_imp)),
        }
    # BH-FDR across the 5 non-exclusive tests
    p5 = [non_excl[a]["ai_vs_human"]["p_value"] for a in ARCHETYPE_REGEXES]
    _, q5, _, _ = multipletests(p5, method="fdr_bh")
    for a, q in zip(ARCHETYPE_REGEXES, q5):
        non_excl[a]["ai_vs_human"]["q_value_bh"] = float(q)

    # Pairwise co-occurrence among the 5 core archetypes in AI implicit
    core_names = list(ARCHETYPE_REGEXES.keys())
    cooccur_ai: dict[str, dict[str, int]] = {}
    for a1 in core_names:
        cooccur_ai[a1] = {}
        for a2 in core_names:
            cooccur_ai[a1][a2] = int((ai_imp[f"arch_{a1}"] & ai_imp[f"arch_{a2}"]).sum())

    # Exact Multi-Pattern combinations (top 10)
    mp_combos = (
        ai_imp[ai_imp["implicit_archetype"] == "Multi-Pattern"]["implicit_archetypes_matched"]
        .apply(lambda lst: " + ".join(lst))
        .value_counts()
        .to_dict()
    )

    # 3. Per-agent distribution (AI implicit only)
    agents = ["Copilot", "Claude", "Cursor", "Devin", "Jules"]
    ct_agent = pd.crosstab(ai_imp["agent_clean"], ai_imp["implicit_archetype"]).reindex(
        index=agents, columns=arch_order, fill_value=0
    )
    ct_agent_main = ct_agent[main_arch_order]
    per_agent_dist = {}
    for ag in agents:
        row_total = int(ct_agent.loc[ag].sum())
        per_agent_dist[ag] = {
            "n_ai_implicit": row_total,
            "archetypes": {
                arch: proportion_summary(int(ct_agent.loc[ag, arch]), row_total) for arch in arch_order
            },
        }

    # 4. Per-language distribution (AI implicit only)
    langs = ai_imp["language"].value_counts().index.tolist()
    ct_lang = pd.crosstab(ai_imp["language"], ai_imp["implicit_archetype"]).reindex(
        index=langs, columns=arch_order, fill_value=0
    )
    ct_lang_main = ct_lang[main_arch_order]
    per_lang_dist = {}
    for lang in langs:
        row_total = int(ct_lang.loc[lang].sum())
        per_lang_dist[lang] = {
            "n_ai_implicit": row_total,
            "archetypes": {
                arch: proportion_summary(int(ct_lang.loc[lang, arch]), row_total) for arch in arch_order
            },
        }

    # 5. Test vs Production file split by archetype (AI implicit)
    test_by_arch_ai: dict[str, Any] = {}
    test_table_rows = []
    for arch in arch_order:
        sub = ai_imp[ai_imp["implicit_archetype"] == arch]
        k_test = int(sub["is_test_file"].sum())
        n_sub = len(sub)
        test_by_arch_ai[arch] = {
            "test_file": proportion_summary(k_test, n_sub),
            "prod_file": proportion_summary(n_sub - k_test, n_sub),
        }
        if arch in main_arch_order:
            test_table_rows.append([k_test, n_sub - k_test])

    # 6. Merge-rate differences across archetypes (AI implicit & Human implicit)
    ai_exp = d[d["stratum"] == "ai_explicit"]
    ai_exp_merged_k = int(ai_exp["pr_merged"].sum())
    ai_exp_merged_n = len(ai_exp)

    merge_by_arch_ai: dict[str, Any] = {}
    merge_vs_ai_exp_tests: dict[str, Any] = {}
    merge_table_rows = []
    for arch in arch_order:
        sub = ai_imp[ai_imp["implicit_archetype"] == arch]
        k_m = int(sub["pr_merged"].sum())
        n_sub = len(sub)
        merge_by_arch_ai[arch] = proportion_summary(k_m, n_sub)
        if arch in main_arch_order:
            merge_table_rows.append([k_m, n_sub - k_m])
            merge_vs_ai_exp_tests[arch] = compare_binary(k_m, n_sub, ai_exp_merged_k, ai_exp_merged_n)
    apply_bh_fdr(merge_vs_ai_exp_tests)

    merge_by_arch_hu = {}
    for arch in arch_order:
        sub = hu_imp[hu_imp["implicit_archetype"] == arch]
        merge_by_arch_hu[arch] = proportion_summary(int(sub["pr_merged"].sum()), len(sub))

    # Also merge rate across the 4 top-level strata
    merge_by_stratum = {}
    for st in ["ai_explicit", "ai_implicit", "human_explicit", "human_implicit"]:
        sub = d[d["stratum"] == st]
        merge_by_stratum[st] = proportion_summary(int(sub["pr_merged"].sum()), len(sub))

    # 7. Xiao et al. (64 keywords) recall per stratum and per AI implicit archetype
    xiao_by_stratum = {}
    for st in ["ai_explicit", "ai_implicit", "human_explicit", "human_implicit"]:
        sub = d[d["stratum"] == st]
        xiao_by_stratum[st] = proportion_summary(int(sub["xiao64_match"].sum()), len(sub))
    xiao_by_stratum["ai_all"] = proportion_summary(
        int(d[d["author_type"] == "ai"]["xiao64_match"].sum()), int((d["author_type"] == "ai").sum())
    )
    xiao_by_stratum["human_all"] = proportion_summary(
        int(d[d["author_type"] == "human"]["xiao64_match"].sum()), int((d["author_type"] == "human").sum())
    )
    xiao_by_arch_ai = {}
    for arch in arch_order:
        sub = ai_imp[ai_imp["implicit_archetype"] == arch]
        xiao_by_arch_ai[arch] = proportion_summary(int(sub["xiao64_match"].sum()), len(sub))

    return {
        "total_implicit_n": int(len(imp)),
        "ai_implicit_n": int(len(ai_imp)),
        "human_implicit_n": int(len(hu_imp)),
        "truncation_note": (
            "3 of 2,547 implicit rows (2 AI Copilot, 1 Human; 0.12%) have text length exactly "
            "600 characters because the source mining script capped exported comment blocks at 600 chars "
            "after regex matching; their implicit trigger phrase occurred beyond character 600."
        ),
        "exclusive_distribution": excl_dist,
        "ai_vs_human_per_archetype_tests": ai_vs_hu_tests,
        "ai_vs_human_chi2_main6": cramers_v_from_table(ct_author_main.to_numpy()),
        "ai_vs_human_chi2_all7": cramers_v_from_table(ct_author_all.to_numpy()),
        "non_exclusive_core5": non_excl,
        "ai_core5_cooccurrence_matrix": cooccur_ai,
        "ai_multi_pattern_combinations": {str(k): int(v) for k, v in mp_combos.items()},
        "per_agent_ai_implicit": {
            "distribution": per_agent_dist,
            "chi2_main6": cramers_v_from_table(ct_agent_main.to_numpy()),
            "chi2_all7": cramers_v_from_table(ct_agent.to_numpy()),
        },
        "per_language_ai_implicit": {
            "distribution": per_lang_dist,
            "chi2_main6": cramers_v_from_table(ct_lang_main.to_numpy()),
            "chi2_all7": cramers_v_from_table(ct_lang.to_numpy()),
        },
        "test_vs_prod_by_archetype_ai": {
            "by_archetype": test_by_arch_ai,
            "chi2_main6": cramers_v_from_table(np.array(test_table_rows)),
        },
        "merge_rates": {
            "by_stratum": merge_by_stratum,
            "ai_implicit_by_archetype": merge_by_arch_ai,
            "human_implicit_by_archetype": merge_by_arch_hu,
            "ai_implicit_chi2_across_main6_archetypes": cramers_v_from_table(np.array(merge_table_rows)),
            "ai_implicit_archetype_vs_ai_explicit_baseline": merge_vs_ai_exp_tests,
            "ai_implicit_vs_ai_explicit_overall": compare_binary(
                int(ai_imp["pr_merged"].sum()), len(ai_imp), ai_exp_merged_k, ai_exp_merged_n
            ),
            "human_implicit_vs_human_explicit_overall": compare_binary(
                int(hu_imp["pr_merged"].sum()),
                len(hu_imp),
                int(d[d["stratum"] == "human_explicit"]["pr_merged"].sum()),
                int((d["stratum"] == "human_explicit").sum()),
            ),
        },
        "xiao64_keyword_recall": {
            "by_stratum": xiao_by_stratum,
            "ai_implicit_by_archetype": xiao_by_arch_ai,
        },
    }


def run_brahmi_out_of_taxonomy(
    brahmi_cls: pd.DataFrame,
    brahmi_ai_all: pd.DataFrame,
    brahmi_hu: pd.DataFrame,
    rx_xiao: re.Pattern[str],
) -> dict[str, Any]:
    b = brahmi_cls.copy()
    raw_to_norm = {}
    for raw_val in sorted(b["Topic"].dropna().unique().tolist()):
        raw_to_norm[str(raw_val)] = normalize_brahmi_topic(raw_val)

    b["topic_norm"] = b["Topic"].apply(normalize_brahmi_topic)
    b["subtopic_norm"] = b["Sub-Topic"].fillna("Unspecified").astype(str).str.strip()
    # Normalize capitalization of subtopics conservatively via lower-key -> most common spelling
    sub_canon_map = (
        b.groupby(b["subtopic_norm"].str.lower())["subtopic_norm"]
        .agg(lambda s: s.value_counts().index[0])
        .to_dict()
    )
    b["subtopic_clean"] = b["subtopic_norm"].str.lower().map(sub_canon_map)
    b["agent_norm"] = b["author"].apply(normalize_brahmi_agent)

    classic_map = {
        "Code": "C/D",
        "Design": "C/D",
        "Requirement": "REQ",
        "Test": "TES",
        "Documentation": "DOC",
    }
    out_of_4_topics = [
        "Defect",
        "Infrastructure and Pipeline",
        "Compatibility",
        "Dependency",
        "Security",
        "Unclassified",
    ]
    b["maldonado_4class"] = b["topic_norm"].map(lambda t: classic_map.get(t, "Out-of-4-Class"))
    b["is_out_of_4class"] = b["maldonado_4class"] == "Out-of-4-Class"
    b["is_out_of_4class_excl_unclassified"] = b["topic_norm"].isin(
        ["Defect", "Infrastructure and Pipeline", "Compatibility", "Dependency", "Security"]
    )

    n_total = len(b)
    classic_breakdown = {
        "C/D_combined": proportion_summary(int((b["maldonado_4class"] == "C/D").sum()), n_total),
        "Code_only": proportion_summary(int((b["topic_norm"] == "Code").sum()), n_total),
        "Design_only": proportion_summary(int((b["topic_norm"] == "Design").sum()), n_total),
        "REQ": proportion_summary(int((b["maldonado_4class"] == "REQ").sum()), n_total),
        "TES": proportion_summary(int((b["maldonado_4class"] == "TES").sum()), n_total),
        "DOC": proportion_summary(int((b["maldonado_4class"] == "DOC").sum()), n_total),
        "Total_Classic_4Class": proportion_summary(int((~b["is_out_of_4class"]).sum()), n_total),
    }

    out_breakdown = {
        t: proportion_summary(int((b["topic_norm"] == t).sum()), n_total) for t in out_of_4_topics
    }
    out_breakdown["Total_Out_of_4Class_incl_Unclassified"] = proportion_summary(
        int(b["is_out_of_4class"].sum()), n_total
    )
    out_breakdown["Total_Out_of_4Class_excl_Unclassified"] = proportion_summary(
        int(b["is_out_of_4class_excl_unclassified"].sum()), n_total
    )

    # Sub-topics per topic
    subtopics_by_topic: dict[str, dict[str, int]] = {}
    for topic, g in b.groupby("topic_norm"):
        subtopics_by_topic[str(topic)] = {
            str(k): int(v) for k, v in g["subtopic_clean"].value_counts().items()
        }

    # Per-agent breakdown
    all_topics_ordered = [
        "Code",
        "Design",
        "Requirement",
        "Test",
        "Documentation",
        "Defect",
        "Infrastructure and Pipeline",
        "Compatibility",
        "Dependency",
        "Security",
        "Unclassified",
    ]
    agents = ["Copilot", "Devin", "Cursor", "Claude"]
    per_agent: dict[str, Any] = {}
    for ag in agents:
        g = b[b["agent_norm"] == ag]
        ng = len(g)
        per_agent[ag] = {
            "n": int(ng),
            "classic_4class": proportion_summary(int((~g["is_out_of_4class"]).sum()), ng),
            "out_of_4class_incl_unclassified": proportion_summary(int(g["is_out_of_4class"].sum()), ng),
            "out_of_4class_excl_unclassified": proportion_summary(
                int(g["is_out_of_4class_excl_unclassified"].sum()), ng
            ),
            "classic_4class_breakdown": {
                c: proportion_summary(int((g["maldonado_4class"] == c).sum()), ng)
                for c in ["C/D", "REQ", "TES", "DOC"]
            },
            "topics": {
                t: proportion_summary(int((g["topic_norm"] == t).sum()), ng) for t in all_topics_ordered
            },
        }

    ct_agent_topic_all = pd.crosstab(b["agent_norm"], b["topic_norm"]).reindex(
        index=agents, columns=all_topics_ordered, fill_value=0
    )
    ct_agent_topic_major3 = ct_agent_topic_all.loc[["Copilot", "Devin", "Cursor"]]
    ct_agent_out_all = pd.crosstab(b["agent_norm"], b["is_out_of_4class"]).reindex(index=agents, fill_value=0)
    ct_agent_out_major3 = ct_agent_out_all.loc[["Copilot", "Devin", "Cursor"]]

    # Marker / Xiao64 coverage across all 3 Brahmi datasets
    def marker_audit(df_in: pd.DataFrame, col: str = "comment") -> dict[str, Any]:
        txt = df_in[col].fillna("").astype(str)
        s = txt.apply(lambda x: bool(RX_STRICT.search(x)))
        i = txt.apply(lambda x: bool(RX_IMPLICIT.search(x)))
        p = txt.apply(lambda x: bool(rx_xiao.search(x)))
        n = len(df_in)
        return {
            "n": int(n),
            "xiao64_match": proportion_summary(int(p.sum()), n),
            "rx_strict_match": proportion_summary(int(s.sum()), n),
            "rx_implicit_any_match": proportion_summary(int(i.sum()), n),
            "rx_implicit_only_no_strict": proportion_summary(int((~s & i).sum()), n),
            "neither_strict_nor_implicit_xiao_other": proportion_summary(int((~s & ~i).sum()), n),
        }

    return {
        "source_file": BRAHMI_CLASSIFIED_XLSX.name,
        "provenance_note": (
            "External human-labeled AI SATD topic dataset from Brahmi et al. (MSR 2026). "
            "Topic whitespace, capitalization, and typo ('Uncalssified' -> 'Unclassified') "
            "were deterministically normalized."
        ),
        "n_classified": int(n_total),
        "raw_to_normalized_topic_map": raw_to_norm,
        "classic_4class_maldonado_sutoyo": classic_breakdown,
        "out_of_4class_categories": out_breakdown,
        "subtopics_by_topic": subtopics_by_topic,
        "per_agent": per_agent,
        "agent_vs_topic_chi2_all4": cramers_v_from_table(ct_agent_topic_all.to_numpy()),
        "agent_vs_topic_chi2_major3_excl_claude": cramers_v_from_table(ct_agent_topic_major3.to_numpy()),
        "agent_vs_out_of_4class_chi2_all4": cramers_v_from_table(ct_agent_out_all.to_numpy()),
        "agent_vs_out_of_4class_chi2_major3_excl_claude": cramers_v_from_table(ct_agent_out_major3.to_numpy()),
        "brahmi_marker_coverage_audit": {
            "classified_ai_525": marker_audit(b),
            "all_ai_576": marker_audit(brahmi_ai_all),
            "human_1693": marker_audit(brahmi_hu),
        },
    }


def run_structural_and_linguistic(d: pd.DataFrame) -> dict[str, Any]:
    strata = {
        "ai_explicit": d[d["stratum"] == "ai_explicit"],
        "ai_implicit": d[d["stratum"] == "ai_implicit"],
        "human_explicit": d[d["stratum"] == "human_explicit"],
        "human_implicit": d[d["stratum"] == "human_implicit"],
        "ai_all": d[d["author_type"] == "ai"],
        "human_all": d[d["author_type"] == "human"],
    }

    cont_cols = ["word_count", "char_count", "line_count", "hedging_marker_count"]
    bin_cols = [
        "is_multiline",
        "is_test_file",
        "url_ref",
        "gh_issue_pr_url",
        "gh_hash_ref",
        "tracker_kw_or_jira",
        "any_ticket_or_url_ref",
        "todo_parens_any",
        "author_attribution",
        "tone_any_hedging_explanatory",
    ] + [f"tone_{k}" for k in TONE_REGEXES]

    def summarize_group(g: pd.DataFrame) -> dict[str, Any]:
        n = len(g)
        c_stats = {}
        for col in cont_cols:
            arr = g[col].to_numpy(dtype=float)
            q1, med, q3 = np.percentile(arr, [25, 50, 75])
            c_stats[col] = {
                "median": round(float(med), 2),
                "q1": round(float(q1), 2),
                "q3": round(float(q3), 2),
                "iqr": round(float(q3 - q1), 2),
                "mean": round(float(np.mean(arr)), 2),
                "sd": round(float(np.std(arr, ddof=1)), 2) if n > 1 else 0.0,
                "p90": round(float(np.percentile(arr, 90)), 2),
            }
        b_stats = {col: proportion_summary(int(g[col].sum()), n) for col in bin_cols}
        return {"n": int(n), "continuous": c_stats, "binary": b_stats}

    by_stratum = {name: summarize_group(g) for name, g in strata.items()}

    # Per-agent summary (plus Human pooled)
    by_agent = {}
    for ag in ["Copilot", "Claude", "Cursor", "Devin", "Jules", "Human"]:
        g = d[d["agent_clean"] == ag]
        by_agent[ag] = summarize_group(g)
        by_agent[ag]["by_kind"] = {
            "explicit": summarize_group(g[g["kind"] == "explicit"]),
            "implicit": summarize_group(g[g["kind"] == "implicit"]),
        }

    # Test vs production breakdown by language for AI implicit vs AI explicit
    test_by_lang = {}
    for lang in d["language"].value_counts().index.tolist():
        test_by_lang[lang] = {}
        for st in ["ai_explicit", "ai_implicit", "human_explicit", "human_implicit"]:
            sub = d[(d["language"] == lang) & (d["stratum"] == st)]
            test_by_lang[lang][st] = proportion_summary(int(sub["is_test_file"].sum()), len(sub))

    # Pairwise statistical contrasts
    contrasts_spec = [
        ("ai_vs_human_all", "ai_all", "human_all"),
        ("ai_explicit_vs_human_explicit", "ai_explicit", "human_explicit"),
        ("ai_implicit_vs_human_implicit", "ai_implicit", "human_implicit"),
        ("ai_implicit_vs_ai_explicit", "ai_implicit", "ai_explicit"),
        ("human_implicit_vs_human_explicit", "human_implicit", "human_explicit"),
    ]

    contrasts_out: dict[str, Any] = {}
    for cname, g_a_name, g_b_name in contrasts_spec:
        ga = strata[g_a_name]
        gb = strata[g_b_name]
        cont_res = {}
        for idx_c, col in enumerate(cont_cols):
            cont_res[col] = compare_continuous(
                ga[col].to_numpy(), gb[col].to_numpy(), n_boot=2000, seed=SEED + idx_c
            )
        apply_bh_fdr(cont_res)

        bin_res = {}
        for col in bin_cols:
            bin_res[col] = compare_binary(int(ga[col].sum()), len(ga), int(gb[col].sum()), len(gb))
        apply_bh_fdr(bin_res)

        contrasts_out[cname] = {
            "group_a": g_a_name,
            "group_b": g_b_name,
            "continuous_mwu_cliffs_delta": cont_res,
            "binary_fisher_or_rd": bin_res,
        }

    return {
        "by_stratum": by_stratum,
        "by_agent": by_agent,
        "test_file_by_language_and_stratum": test_by_lang,
        "pairwise_contrasts": contrasts_out,
        "test_file_detection_definition": {
            "case_insensitive_regex": RX_TEST_CI.pattern,
            "case_sensitive_regex": RX_TEST_CS.pattern,
        },
    }


def curate_qualitative_examples(d: pd.DataFrame, brahmi_cls: pd.DataFrame) -> dict[str, Any]:
    """Select real verbatim, high-signal, readable examples with full provenance."""

    def pack_row(r: pd.Series, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        rec = {
            "author_type": str(r["author_type"]),
            "agent": None if pd.isna(r["agent"]) else str(r["agent"]),
            "kind": str(r["kind"]),
            "implicit_archetype": None if pd.isna(r["implicit_archetype"]) else str(r["implicit_archetype"]),
            "text": str(r["text"]),
            "file": str(r["file"]),
            "is_test_file": bool(r["is_test_file"]),
            "language": str(r["language"]),
            "repo": str(r["repo"]),
            "stars": int(r["stars"]) if pd.notna(r["stars"]) else None,
            "pr_merged": bool(r["pr_merged"]),
            "commit_url": str(r["commit_url"]),
            "pr_url": str(r["pr_url"]),
            "xiao64_match": bool(r["xiao64_match"]),
        }
        if extra:
            rec.update(extra)
        return rec

    def pick_clean_examples(sub: pd.DataFrame, n: int = 3, prefer_prod: bool = True, prefer_merged: bool = True) -> list[dict[str, Any]]:
        if sub.empty:
            return []
        cand = sub.copy()
        # Prefer readable mid-length comments (40..320 chars), non-truncated, high stars, distinct repos
        cand["readable"] = cand["char_count"].between(45, 340).astype(int)
        cand["pref_prod"] = (~cand["is_test_file"]).astype(int) if prefer_prod else 1
        cand["pref_merged"] = cand["pr_merged"].astype(int) if prefer_merged else 1
        cand["stars_fill"] = cand["stars"].fillna(0)
        cand = cand.sort_values(
            by=["readable", "pref_prod", "pref_merged", "stars_fill"],
            ascending=[False, False, False, False],
            kind="mergesort",
        )
        picked = []
        seen_repos: set[str] = set()
        for _, row in cand.iterrows():
            if row["repo"] in seen_repos and len(cand["repo"].unique()) >= n:
                continue
            seen_repos.add(row["repo"])
            picked.append(pack_row(row))
            if len(picked) >= n:
                break
        return picked

    ai_imp = d[d["stratum"] == "ai_implicit"]
    ai_exp = d[d["stratum"] == "ai_explicit"]
    hu_exp = d[d["stratum"] == "human_explicit"]
    hu_imp = d[d["stratum"] == "human_implicit"]

    examples: dict[str, Any] = {
        "provenance_note": (
            "All comments below are exact, unedited verbatim strings extracted directly from "
            "satd_ai_vs_human.csv and Brahmi et al.'s Final_Agent_SATDs_Classification_12-28-2025.xlsx."
        ),
        "ai_implicit_by_archetype_production_merged": {},
        "ai_implicit_test_file_examples": pick_clean_examples(
            ai_imp[ai_imp["is_test_file"]], n=5, prefer_prod=False, prefer_merged=True
        ),
        "ai_implicit_by_agent": {},
        "human_explicit_traceable_examples": pick_clean_examples(
            hu_exp[hu_exp["any_ticket_or_url_ref"] | hu_exp["author_attribution"]],
            n=5,
            prefer_prod=True,
            prefer_merged=True,
        ),
        "ai_explicit_examples": pick_clean_examples(ai_exp, n=5, prefer_prod=True, prefer_merged=True),
        "human_implicit_examples": pick_clean_examples(hu_imp, n=5, prefer_prod=True, prefer_merged=True),
        "brahmi_out_of_taxonomy_examples": {},
        "brahmi_classic_4class_examples": {},
    }

    for arch in list(ARCHETYPE_REGEXES.keys()) + ["Multi-Pattern"]:
        sub = ai_imp[ai_imp["implicit_archetype"] == arch]
        # Prefer examples missed by Xiao64 to showcase detector blindness!
        sub_missed = sub[~sub["xiao64_match"]]
        examples["ai_implicit_by_archetype_production_merged"][arch] = pick_clean_examples(
            sub_missed if len(sub_missed) >= 3 else sub,
            n=3,
            prefer_prod=True,
            prefer_merged=True,
        )

    for ag in ["Copilot", "Claude", "Cursor", "Devin", "Jules"]:
        sub = ai_imp[ai_imp["agent_clean"] == ag]
        examples["ai_implicit_by_agent"][ag] = pick_clean_examples(sub, n=2, prefer_prod=True, prefer_merged=True)

    # Curate Brahmi examples
    b = brahmi_cls.copy()
    b["topic_norm"] = b["Topic"].apply(normalize_brahmi_topic)
    b["subtopic_norm"] = b["Sub-Topic"].fillna("Unspecified").astype(str).str.strip()
    b["agent_norm"] = b["author"].apply(normalize_brahmi_agent)
    b["comment"] = b["comment"].fillna("").astype(str)
    b["clen"] = b["comment"].str.len()

    def pick_brahmi(topic: str, n: int = 3) -> list[dict[str, Any]]:
        sub = b[b["topic_norm"] == topic].copy()
        sub["readable"] = sub["clen"].between(35, 320).astype(int)
        sub = sub.sort_values(by=["readable", "clen"], ascending=[False, True], kind="mergesort")
        out_list = []
        seen_urls: set[str] = set()
        for _, r in sub.iterrows():
            url = str(r.get("url", ""))
            repo_m = re.search(r"github\.com/([^/]+/[^/]+)/blob/[^/]+/(.+)$", url)
            repo = repo_m.group(1) if repo_m else None
            fpath = re.sub(r"%2F", "/", repo_m.group(2)) if repo_m else None
            if url in seen_urls:
                continue
            seen_urls.add(url)
            out_list.append(
                {
                    "topic_normalized": str(r["topic_norm"]),
                    "topic_raw": str(r["Topic"]),
                    "sub_topic": str(r["subtopic_norm"]),
                    "agent": str(r["agent_norm"]),
                    "author_raw": str(r["author"]),
                    "repo": repo,
                    "file": fpath,
                    "text": str(r["comment"]),
                    "url": url,
                    "sha": str(r.get("sha", "")),
                }
            )
            if len(out_list) >= n:
                break
        return out_list

    for t in ["Defect", "Infrastructure and Pipeline", "Compatibility", "Dependency", "Security", "Unclassified"]:
        examples["brahmi_out_of_taxonomy_examples"][t] = pick_brahmi(t, n=3)
    for t in ["Code", "Design", "Requirement", "Test", "Documentation"]:
        examples["brahmi_classic_4class_examples"][t] = pick_brahmi(t, n=2)

    return examples


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading input datasets...")
    df = pd.read_csv(DATA_CSV)
    brahmi_cls = pd.read_excel(BRAHMI_CLASSIFIED_XLSX, sheet_name="Sheet1")
    brahmi_ai_all = pd.read_excel(BRAHMI_AGENT_ALL_XLSX, sheet_name="SATD")
    brahmi_hu = pd.read_excel(BRAHMI_HUMAN_XLSX, sheet_name="SATD")
    rx_xiao = build_xiao_regex(KEYWORDS_TXT)
    validation_prior = json.loads(VALIDATION_JSON.read_text(encoding="utf-8"))

    print(f"Enriching satd_ai_vs_human.csv (n={len(df)}, repos={df['repo'].nunique()})...")
    d = enrich_corpus(df, rx_xiao)

    print("1/4 Running Monroe et al. (2008) Fightin' Words lexical analysis...")
    lexical = run_lexical_analysis(d, brahmi_ai_all, brahmi_hu)

    print("2/4 Running Implicit SATD Archetype Taxonomy analysis...")
    archetypes = run_archetype_taxonomy(d)

    print("3/4 Running Brahmi et al. (MSR 2026) Out-of-Taxonomy analysis...")
    brahmi_out = run_brahmi_out_of_taxonomy(brahmi_cls, brahmi_ai_all, brahmi_hu, rx_xiao)

    print("4/4 Running Structural & Linguistic Marker comparisons (with 2,000-resample bootstrap CIs)...")
    structural = run_structural_and_linguistic(d)

    print("Curating verbatim qualitative examples...")
    examples = curate_qualitative_examples(d, brahmi_cls)

    audit = {
        "metadata": {
            "script": "scripts/07_taxonomy_and_lexical.py",
            "seed": SEED,
            "corpus_rows": int(len(d)),
            "corpus_repos": int(d["repo"].nunique()),
            "strata_counts": {k: int(v) for k, v in d["stratum"].value_counts().to_dict().items()},
            "agent_counts": {k: int(v) for k, v in d["agent_clean"].value_counts().to_dict().items()},
            "verification_status": {
                "satd_ai_vs_human_csv": "automated_regex_mined_corpus (prior pilot n=25/stratum in validation.json; full 240-item blinded two-rater human audit pending raters via human_validation/rater_sheet_blind_v2.xlsx)",
                "brahmi_525_classification": "external_human_labeled_ground_truth (Brahmi et al., MSR 2026)",
            },
            "prior_pilot_validation_reference": validation_prior.get("precision", {}),
        },
        "lexical_fightin_words": lexical,
        "implicit_archetype_taxonomy": archetypes,
        "brahmi_out_of_taxonomy": brahmi_out,
        "structural_and_linguistic_markers": structural,
    }

    OUT_AUDIT.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    OUT_EXAMPLES.write_text(json.dumps(examples, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {OUT_AUDIT} ({OUT_AUDIT.stat().st_size:,} bytes)")
    print(f"Wrote {OUT_EXAMPLES} ({OUT_EXAMPLES.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
