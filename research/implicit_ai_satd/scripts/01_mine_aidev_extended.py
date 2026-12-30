#!/usr/bin/env python3
"""
01_mine_aidev_extended.py
=========================
Stream/batch-parse AIDev v4 commit patches (1.3 GB pr_commit_details.parquet)
with multiprocessing (WORKERS=4), extending 01_mine_aidev.py with:
  (a) Surrounding code-diff context features (1-6 added non-comment code lines
      following each comment block, plus inline code prefix when present):
      ctx_stub_body, ctx_dummy_return, ctx_mock_hardcode, ctx_lint_suppress,
      ctx_any_shortcut, file_is_test, ctx_code_snippet
  (b) Expanded deferral & suppression signals per commit (overall and prod-only):
      broad_deferral, lint_suppress_lines, explicit_or_implicit, plus
      production-file-only (file_is_test == False) aggregations
  (c) Deterministic stratified unseeded sample (seed=42) of 4,000 newly added
      non-SATD comments (2,000 AI stratified across agents + 2,000 Human)
      that did NOT match RX_STRICT, RX_IMPLICIT, or RX_PAPER (>=4 words,
      excluding license/boilerplate).

Outputs under research/implicit_ai_satd/data/processed/:
  - commits_ext.parquet
  - satd_ext.parquet
  - deleted_ext.parquet
  - pr_order_ext.parquet
  - unseeded_sample.csv
"""
from __future__ import annotations

import hashlib
import os
import re
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

RESEARCH_ROOT = Path("/home/antigravity/A-Piyas-04/SATD-embedding-DP2/research/implicit_ai_satd")
RAW = Path(os.environ.get("RAW", str(RESEARCH_ROOT / "data" / "raw" / "aidev_v4")))
OUT = Path(os.environ.get("OUT", str(RESEARCH_ROOT / "data" / "processed")))
KEYWORDS_PATH = Path(os.environ.get("KEYWORDS", str(RESEARCH_ROOT / "data" / "external" / "keywords_list.txt")))
WORKERS = int(os.environ.get("WORKERS", 4))
LIMIT = int(os.environ.get("LIMIT", 0))
MAX_ADDED = 10_000
SEED = 42

# ---------------------------------------------------------------- authorship
AGENT_LOGINS = {
    "copilot": "Copilot",
    "copilot-swe-agent[bot]": "Copilot",
    "copilot-swe-agent": "Copilot",
    "devin-ai-integration[bot]": "Devin",
    "cursoragent": "Cursor",
    "cursor[bot]": "Cursor",
    "google-labs-jules[bot]": "Jules",
    "claude": "Claude",
    "claude[bot]": "Claude",
}
RX_CLAUDE = re.compile(r"co-authored-by:\s*claude", re.I)
RX_CURSOR = re.compile(r"co-authored-by:\s*cursor", re.I)
RX_AI_ANY = re.compile(
    r"co-authored-by:[^\n]*(claude|cursor|copilot|devin|codex|jules|gemini)"
    r"|generated with \[?claude|chatgpt\.com/codex",
    re.I,
)
RX_MERGE = re.compile(r"^\s*merge (branch|remote|pull|main|master|upstream|commit|tag)\b", re.I)
OWN_ACCOUNT_PRS = {"Copilot", "Devin", "Google_Jules"}


def author_type(author: str, message: str, pr_agent: str):
    """Return (type, agent); type is ai / human / ambiguous / bot / unknown."""
    a, m = (author or "").strip().lower(), message or ""
    if a in AGENT_LOGINS:
        return "ai", AGENT_LOGINS[a]
    if RX_CLAUDE.search(m):
        return "ai", "Claude"
    if RX_CURSOR.search(m):
        return "ai", "Cursor"
    if not a:
        return "unknown", None
    if a.endswith("[bot]") or a.endswith("-bot") or a in {"web-flow", "github-actions"}:
        return "bot", None
    if RX_AI_ANY.search(m) or pr_agent not in OWN_ACCOUNT_PRS:
        return "ambiguous", None
    return "human", None


# ---------------------------------------------------------------- files
C_EXT = set(
    "js jsx ts tsx mjs cjs java kt kts scala c h cc cpp hpp cxx cs go rs swift "
    "php dart m mm scss less groovy proto sol vue svelte".split()
)
HASH_EXT = set("py rb sh bash yml yaml toml tf r pl ex exs jl cmake nix ps1".split())
LANG = {
    "js": "JS/TS", "jsx": "JS/TS", "ts": "JS/TS", "tsx": "JS/TS", "mjs": "JS/TS",
    "cjs": "JS/TS", "vue": "JS/TS", "svelte": "JS/TS", "py": "Python",
    "java": "JVM", "kt": "JVM", "kts": "JVM", "scala": "JVM", "groovy": "JVM",
    "c": "C/C++", "h": "C/C++", "cc": "C/C++", "cpp": "C/C++", "hpp": "C/C++", "cxx": "C/C++",
    "cs": "C#", "go": "Go", "rs": "Rust",
    "yml": "Config/Shell", "yaml": "Config/Shell", "toml": "Config/Shell",
    "tf": "Config/Shell", "sh": "Config/Shell", "bash": "Config/Shell",
    "ps1": "Config/Shell", "cmake": "Config/Shell",
}
RX_VENDOR = re.compile(
    r"(^|/)(vendor|node_modules|dist|build|out|target|bin|third[_-]?party|"
    r"godeps|bundle|generated|__generated__|\.venv|venv|site-packages)/"
    r"|\.min\.|_pb2|\.pb\.|\.g\.dart|\.lock$|-lock\.|\.designer\.cs$",
    re.I,
)
# Case-sensitive on Test(s).<ext> so filenames like latest.py / contest.ts are not flagged.
RX_FILE_IS_TEST = re.compile(
    r"(?i:(?:^|/)(?:test|tests|spec|specs|__tests__|fixtures|mocks)/"
    r"|_test\.|\.test\.|\.spec\.|(?:^|/)test_[^/]+\.py$)"
    r"|Tests?\.(?:java|kt|cs|ts|js|py)$"
)


def file_style(name: str):
    base = name.rsplit("/", 1)[-1].lower()
    if base.startswith(("dockerfile", "makefile")):
        return "hash", "Config/Shell"
    ext = base.rsplit(".", 1)[-1] if "." in base else ""
    if ext in C_EXT:
        return "c", LANG.get(ext, "Other")
    if ext in HASH_EXT:
        return "hash", LANG.get(ext, "Other")
    return None, None


# ---------------------------------------------------------------- comments
RX_SLASH = re.compile(r"(?:^|\s)//+(.*)$")
RX_HASH = re.compile(r"(?:^|\s)#+(?!!)(.*)$")
RX_STAR = re.compile(r"^\s*\*(?!/)\s?(.*)$")


def comment_and_code_of(line: str, style: str, in_block: bool):
    """Return (comment_text_or_None, code_part_stripped, new_in_block)."""
    if style == "hash":
        m = RX_HASH.search(line)
        if m:
            return m.group(1).strip(), line[:m.start()].strip(), False
        return None, line.strip(), False
    if in_block:
        end = line.find("*/")
        if end < 0:
            return line.strip().lstrip("*").strip(), "", True
        return line[:end].strip().lstrip("*").strip(), line[end + 2:].strip(), False
    start = line.find("/*")
    m = RX_SLASH.search(line)
    if start >= 0 and not (m and m.start() < start):
        end = line.find("*/", start + 2)
        if end < 0:
            return line[start + 2:].strip().lstrip("*").strip(), line[:start].strip(), True
        code = (line[:start] + " " + line[end + 2:]).strip()
        return line[start + 2:end].strip().lstrip("*").strip(), code, False
    if m:
        return m.group(1).strip(), line[:m.start()].strip(), False
    m = RX_STAR.match(line)
    if m:
        return m.group(1).strip(), "", False
    return None, line.strip(), False


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


# ---------------------------------------------------------------- SATD & Context lexicons
def paper_regex(path: str | Path):
    kws = [k.strip() for k in open(path, encoding="utf-8").read().split(", ") if k.strip()]
    parts = []
    for k in kws:
        if k == "broken":
            parts.append(r"\bbroken\b(?!\s+down\b)")
            continue
        e = re.sub(r"(\\ |\s)+", r"\\s+", re.escape(k)).replace("’", "(?:'|’)")
        parts.append(rf"\b{e}\b")
    return re.compile("(?is)(" + "|".join(parts) + ")")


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
RX_BROAD_DEFERRAL = re.compile(
    r"\b(?:for simplicity|to keep (?:it|this) simple|in the future"
    r"|will be (?:added|implemented|replaced|updated|removed)"
    r"|can be (?:improved|optimized|refactored|extended)"
    r"|should be (?:improved|optimized|revisited)"
    r"|temp(?:orary)?\b|fallback\b|caveat\b|limitation\b|hardcoded\b"
    r"|magic number|needs? (?:more )?work|revisit later|good enough for)\b",
    re.I,
)

# Code-diff context shortcut regexes (applied strictly to code_part, never comment text)
RX_CTX_STUB_BODY = re.compile(
    r"(?:^\s*|[:;]\s*)\bpass\b\s*$"
    r"|(?:^\s*|[:;]\s*)\.\.\.\s*$"
    r"|\btodo!\("
    r"|\bunimplemented!\("
    r"|\bNotImplementedError\b"
    r"|\bUnsupportedOperationException\b"
    r"|\bnot implemented\b"
    r"|\braise\s+NotImplemented\b",
    re.I | re.M,
)
RX_CTX_DUMMY_RETURN = re.compile(
    r'\breturn\s+(?:null|None|undefined|true|false|True|False|0|""|\'\'|\{\}|\[\]|0\.0)\s*;?$',
    re.M,
)
RX_CTX_MOCK_HARDCODE = re.compile(
    r"\b(?:mock|fake|dummy|stub|placeholder|hardcode|hardcoded|localhost|127\.0\.0\.1|setTimeout)\b"
    r"|\bsleep\s*\(",
    re.I,
)
RX_LINT_SUPPRESS = re.compile(
    r"#\s*noqa|#\s*type:\s*ignore|@SuppressWarnings|eslint-disable"
    r"|@ts-ignore|@ts-expect-error|#\[allow\(|\bnolint\b|pylint:\s*disable",
    re.I,
)

# Unseeded comment eligibility filters
RX_WORD = re.compile(r"[A-Za-z]{2,}")
RX_BOILERPLATE = re.compile(
    r"\b(?:copyright|spdx-license|all rights reserved|licensed under"
    r"|apache license|mit license|gnu general public|bsd license"
    r"|permission is hereby granted|without warranty|as-is|auto-?generated"
    r"|do not edit|generated by|eslint-disable|@ts-ignore|@ts-expect-error"
    r"|noqa|type:\s*ignore|pragma:\s*no\s*cover|fmt:\s*off|prettier-ignore"
    r"|pylint:\s*disable|nolint|region\b|endregion\b)\b",
    re.I,
)

RX_PAPER = None


def init_worker(kw_path: str):
    global RX_PAPER
    RX_PAPER = paper_regex(kw_path)


def det_hash_u64(sha: str, fname: str, block_idx: int) -> int:
    h = hashlib.blake2b(f"seed{SEED}|{sha}|{fname}|{block_idx}".encode("utf-8", errors="ignore"), digest_size=8)
    return int.from_bytes(h.digest(), "big")


def extract_context(hunk_added, block_end_idx: int, inline_codes: list[str], block_raw: list[str]):
    """Extract code-diff context from inline code + next 1-6 added non-comment code lines."""
    code_lines: list[str] = [c for c in inline_codes if c]
    raw_window: list[str] = list(block_raw)
    # Scan forward through subsequent '+' lines in the same hunk
    scanned = 0
    for idx in range(block_end_idx, len(hunk_added)):
        if len(code_lines) >= 6 or scanned >= 14:
            break
        code_part, raw_body = hunk_added[idx]
        scanned += 1
        if raw_body.strip():
            raw_window.append(raw_body)
        if code_part:
            code_lines.append(code_part)
    code_lines = code_lines[:6]
    joined_code = "\n".join(code_lines)
    joined_raw = "\n".join(raw_window)
    ctx_stub = bool(RX_CTX_STUB_BODY.search(joined_code)) if joined_code else False
    ctx_dummy = bool(RX_CTX_DUMMY_RETURN.search(joined_code)) if joined_code else False
    ctx_mock = bool(RX_CTX_MOCK_HARDCODE.search(joined_code)) if joined_code else False
    ctx_lint = bool(RX_LINT_SUPPRESS.search(joined_raw)) if joined_raw else False
    ctx_any = ctx_stub or ctx_dummy or ctx_mock
    snippet = joined_code[:250]
    return ctx_stub, ctx_dummy, ctx_mock, ctx_lint, ctx_any, snippet


def scan(job):
    """Parse one file patch.

    job: (sha, fname, patch, unseeded_cutoff_u64)
    unseeded_cutoff_u64 == 0 disables unseeded collection for this commit.
    """
    sha, fname, patch, cutoff_u64 = job
    style, lang = file_style(fname)
    is_test = bool(RX_FILE_IS_TEST.search(fname))

    added = 0
    lint_sup_lines = 0
    n_comments = 0
    satd = []
    broad_only_keys = []   # (key_str, is_test) for non-strict/non-implicit broad_deferral blocks
    deleted = []
    deleted_all_norm = set()
    unseeded_cands = []

    block_idx = 0

    def process_hunk(hunk_lines):
        nonlocal added, lint_sup_lines, n_comments, block_idx
        block_new = False
        block_old = False
        # Track '+' lines for lookahead: list of (code_part, raw_body)
        hunk_added = []
        # Pending blocks: (comments_list, inline_codes, raw_lines, end_pos_in_hunk_added)
        pending_blocks = []
        cur_c, cur_code, cur_raw = [], [], []

        def flush_cur():
            if cur_c:
                pending_blocks.append((list(cur_c), list(cur_code), list(cur_raw), len(hunk_added)))
                cur_c.clear()
                cur_code.clear()
                cur_raw.clear()

        for line in hunk_lines:
            tag, body = line[:1], line[1:]
            if tag == "-":
                c, _, block_old = comment_and_code_of(body, style, block_old)
                if c:
                    nc = norm(c)
                    if nc:
                        deleted_all_norm.add(nc)
                    if (
                        RX_STRICT.search(c)
                        or RX_IMPLICIT.search(c)
                        or RX_PAPER.search(c)
                        or RX_BROAD_DEFERRAL.search(c)
                    ):
                        deleted.append(nc)
                continue
            c, code_part, block_new = comment_and_code_of(body, style, block_new)
            if tag == "+":
                if body.strip():
                    added += 1
                if RX_LINT_SUPPRESS.search(body):
                    lint_sup_lines += 1
                if c:
                    cur_c.append(c)
                    if code_part:
                        cur_code.append(code_part)
                    cur_raw.append(body)
                    hunk_added.append((code_part, body))
                    continue
                flush_cur()
                hunk_added.append((code_part, body))
            else:
                _, _, block_old = comment_and_code_of(body, style, block_old)
                flush_cur()
        flush_cur()

        n_comments += len(pending_blocks)
        for b_comments, b_inline, b_raw, end_pos in pending_blocks:
            b_idx = block_idx
            block_idx += 1
            text = "\n".join(b_comments)
            s = bool(RX_STRICT.search(text))
            i = bool(RX_IMPLICIT.search(text))
            p = bool(RX_PAPER.search(text))
            bd = bool(RX_BROAD_DEFERRAL.search(text))

            if s or i or p:
                rx = RX_STRICT if s else (RX_IMPLICIT if i else RX_PAPER)
                key_parts = [norm(x) for x in b_comments if rx.search(x)]
                key = "|".join(k for k in key_parts if k) or norm(text)[:200]
                ctx = extract_context(hunk_added, end_pos, b_inline, b_raw)
                satd.append((text[:600], key, s, i, p, bd, is_test, *ctx))
            else:
                if bd:
                    key_parts = [norm(x) for x in b_comments if RX_BROAD_DEFERRAL.search(x)]
                    key = "|".join(k for k in key_parts if k) or norm(text)[:200]
                    broad_only_keys.append((key, is_test))
                # Unseeded candidate check (did NOT match RX_STRICT, RX_IMPLICIT, or RX_PAPER)
                if cutoff_u64 > 0:
                    # Must be >= 4 alphabetic words, non-boilerplate, not moved/identical to deleted line
                    if len(RX_WORD.findall(text)) >= 4 and not RX_BOILERPLATE.search(text):
                        if not any(norm(x) in deleted_all_norm for x in b_comments if norm(x)):
                            u64 = det_hash_u64(sha, fname, b_idx)
                            if u64 < cutoff_u64:
                                ctx = extract_context(hunk_added, end_pos, b_inline, b_raw)
                                unseeded_cands.append((u64, sha, fname, lang, is_test, text[:600], bd, *ctx))

    cur_hunk = []
    for line in patch.split("\n"):
        if line.startswith("@@"):
            if cur_hunk:
                process_hunk(cur_hunk)
                cur_hunk = []
            continue
        cur_hunk.append(line)
    if cur_hunk:
        process_hunk(cur_hunk)

    return sha, fname, lang, is_test, added, n_comments, lint_sup_lines, satd, broad_only_keys, deleted, unseeded_cands


def main():
    import pyarrow.parquet as pq

    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    assert KEYWORDS_PATH.exists(), f"Missing {KEYWORDS_PATH}"

    print("[01] Loading metadata tables...", flush=True)
    pr = pd.read_parquet(
        RAW / "pull_request.parquet",
        columns=["id", "agent", "state", "created_at", "closed_at", "merged_at", "repo_id"],
    )
    repo = pd.read_parquet(
        RAW / "repository.parquet",
        columns=["id", "full_name", "stars", "language"],
    ).rename(columns={"id": "repo_id", "full_name": "repo", "language": "repo_language"})
    pr = pr.merge(repo, on="repo_id", how="left")

    pc = pd.read_parquet(RAW / "pr_commits.parquet")
    pc[["author", "message"]] = pc[["author", "message"]].fillna("")
    pc["idx"] = pc.groupby("pr_id").cumcount()
    pc = pc.merge(
        pr[["id", "agent", "repo_id", "repo", "stars"]].rename(columns={"id": "pr_id", "agent": "pr_agent"}),
        on="pr_id",
        how="inner",
    )
    t = [author_type(a, m, g) for a, m, g in zip(pc.author, pc.message, pc.pr_agent)]
    pc["atype"], pc["agent"] = zip(*t)
    pc["merge"] = pc.message.str.match(RX_MERGE)
    pc = pc.drop(columns=["message", "committer"])
    print(f"[01] commit rows={len(pc)} breakdown={pc.groupby(['atype', 'merge']).size().to_dict()}", flush=True)

    # Map each non-merge sha -> deterministic unseeded sampling cutoff (generous oversample, exact bottom-k later)
    U64_MAX = (1 << 64) - 1
    STRATUM_PROB = {
        "Jules": 1.00,
        "Claude": 0.30,
        "Cursor": 0.30,
        "Devin": 0.15,
        "Copilot": 0.05,
        "Human": 0.25,
    }
    pc_dedup = pc[~pc["merge"]].drop_duplicates("sha")
    sha_cutoff: dict[str, int] = {}
    for sha, at, ag in zip(pc_dedup.sha, pc_dedup.atype, pc_dedup.agent):
        if at == "ai" and ag in STRATUM_PROB:
            sha_cutoff[sha] = int(STRATUM_PROB[ag] * U64_MAX)
        elif at == "human":
            sha_cutoff[sha] = int(STRATUM_PROB["Human"] * U64_MAX)
        else:
            sha_cutoff[sha] = 0

    want = set(pc_dedup.sha)
    seen: set[tuple[str, str]] = set()

    files = []
    sat = []
    broad_only = []
    dele = []
    unseeded_pool = []

    pf = pq.ParquetFile(RAW / "pr_commit_details.parquet", buffer_size=1 << 20, pre_buffer=False)
    print(f"[01] Streaming pr_commit_details.parquet ({pf.metadata.num_rows} rows) with {WORKERS} workers...", flush=True)
    with Pool(WORKERS, init_worker, (str(KEYWORDS_PATH),)) as pool:
        for b, rb in enumerate(pf.iter_batches(8000, columns=["sha", "filename", "patch"], use_threads=False)):
            if LIMIT and b >= LIMIT:
                break
            jobs = []
            for sha, fn, patch in zip(*[c.to_pylist() for c in rb.columns]):
                if not patch or not fn or sha not in want:
                    continue
                key_sf = (sha, fn)
                if key_sf in seen:
                    continue
                if RX_VENDOR.search(fn) or file_style(fn)[0] is None:
                    continue
                seen.add(key_sf)
                jobs.append((sha, fn, patch, sha_cutoff.get(sha, 0)))

            for res in pool.imap_unordered(scan, jobs, chunksize=200):
                sha, fn, lang, is_test, add, nb, lsup, ss, bk, dd, uc = res
                files.append((sha, lang, is_test, add, nb, lsup))
                if ss:
                    sat.extend((sha, fn, lang, *s) for s in ss)
                if bk:
                    broad_only.extend((sha, k, it) for k, it in bk)
                if dd:
                    dele.extend((sha, d) for d in dd)
                if uc:
                    unseeded_pool.extend(uc)

            if b % 25 == 0:
                print(
                    f"[01] batch={b:3d} files={len(files):,} satd={len(sat):,} "
                    f"broad_only={len(broad_only):,} unseeded_cands={len(unseeded_pool):,} "
                    f"elapsed={time.time()-t0:.1f}s",
                    flush=True,
                )

    print(f"[01] Parsing finished in {time.time()-t0:.1f}s. Aggregating...", flush=True)

    F = pd.DataFrame(files, columns=["sha", "lang", "is_test", "added", "comments", "lint_suppress_lines"])
    S = pd.DataFrame(
        sat,
        columns=[
            "sha", "file", "lang", "text", "key",
            "strict", "implicit", "paper", "broad_deferral", "file_is_test",
            "ctx_stub_body", "ctx_dummy_return", "ctx_mock_hardcode",
            "ctx_lint_suppress", "ctx_any_shortcut", "ctx_code_snippet",
        ],
    )
    D = pd.DataFrame(dele, columns=["sha", "key"]).drop_duplicates()

    gone = D.groupby("sha").key.agg(set).to_dict()
    S["moved"] = [any(k in gone.get(s, ()) for k in key.split("|")) for s, key in zip(S.sha, S.key)]

    # Broad-only deferral blocks (not strict, not implicit, not paper)
    B_df = pd.DataFrame(broad_only, columns=["sha", "key", "file_is_test"])
    if len(B_df):
        B_df["moved"] = [any(k in gone.get(s, ()) for k in key.split("|")) for s, key in zip(B_df.sha, B_df.key)]
        B_new = B_df[~B_df["moved"]]
    else:
        B_new = B_df

    # Commit-level aggregations (all files)
    def dominant_lang(s):
        return s.value_counts().index[0]

    C = (
        F.groupby("sha")
        .agg(
            files=("added", "size"),
            added=("added", "sum"),
            comments=("comments", "sum"),
            lint_suppress_lines=("lint_suppress_lines", "sum"),
            n_test_files=("is_test", "sum"),
            lang=("lang", dominant_lang),
        )
        .reset_index()
    )
    C["has_test_files"] = (C["n_test_files"] > 0).astype(int)

    # Production-only (file_is_test == False) commit-level aggregations
    F_prod = F[~F["is_test"]]
    C_prod = (
        F_prod.groupby("sha")
        .agg(
            n_prod_files=("added", "size"),
            prod_added=("added", "sum"),
            prod_comments=("comments", "sum"),
            prod_lint_suppress_lines=("lint_suppress_lines", "sum"),
            prod_lang=("lang", dominant_lang),
        )
        .reset_index()
    )
    C = C.merge(C_prod, on="sha", how="left")
    for col in ["n_prod_files", "prod_added", "prod_comments", "prod_lint_suppress_lines"]:
        C[col] = C[col].fillna(0).astype(int)
    C["prod_lang"] = C["prod_lang"].fillna(C["lang"])

    # SATD & deferral block counts per commit
    new_S = S[~S["moved"]]
    new_S_prod = new_S[~new_S["file_is_test"]]

    # Broad deferral non-strict & non-implicit: includes both B_new AND paper-only blocks with broad_deferral
    broad_from_S = new_S[new_S["broad_deferral"] & ~new_S["strict"] & ~new_S["implicit"]][["sha", "file_is_test"]]
    broad_non_si = pd.concat([B_new[["sha", "file_is_test"]], broad_from_S], ignore_index=True)
    broad_non_si_prod = broad_non_si[~broad_non_si["file_is_test"]]

    # Broad deferral across all non-moved blocks (regardless of strict/implicit)
    broad_all = pd.concat(
        [B_new[["sha", "file_is_test"]], new_S[new_S["broad_deferral"]][["sha", "file_is_test"]]],
        ignore_index=True,
    )

    count_map = {
        "n_strict_all": S[S["strict"]],
        "n_strict": new_S[new_S["strict"]],
        "n_paper": new_S[new_S["paper"]],
        "n_paper_all": S[S["paper"]],
        "n_implicit": new_S[new_S["implicit"] & ~new_S["strict"]],
        "n_explicit_or_implicit": new_S[new_S["strict"] | new_S["implicit"]],
        "n_broad_deferral": broad_non_si,
        "n_broad_deferral_all": broad_all,
        # Production-only non-moved counts
        "prod_n_strict": new_S_prod[new_S_prod["strict"]],
        "prod_n_implicit": new_S_prod[new_S_prod["implicit"] & ~new_S_prod["strict"]],
        "prod_n_paper": new_S_prod[new_S_prod["paper"]],
        "prod_n_explicit_or_implicit": new_S_prod[new_S_prod["strict"] | new_S_prod["implicit"]],
        "prod_n_broad_deferral": broad_non_si_prod,
    }
    for col, sub in count_map.items():
        C[col] = C["sha"].map(sub.groupby("sha").size()).fillna(0).astype(int)

    # Merge deduplicated commit metadata
    C = C.merge(pc.drop_duplicates("sha"), on="sha", how="inner")

    # Enrich S with commit/PR metadata for downstream convenience
    pr_meta = pr[["id", "state", "created_at", "closed_at", "merged_at"]].rename(columns={"id": "pr_id"})
    pr_meta["pr_merged"] = pr_meta["merged_at"].notna()
    c_meta = C[["sha", "pr_id", "repo_id", "repo", "stars", "atype", "agent", "pr_agent", "added"]].rename(
        columns={"added": "commit_added"}
    )
    S = S.merge(c_meta, on="sha", how="left").merge(pr_meta, on="pr_id", how="left")

    # Save parquet outputs
    C.to_parquet(OUT / "commits_ext.parquet", index=False)
    S.to_parquet(OUT / "satd_ext.parquet", index=False)
    D.to_parquet(OUT / "deleted_ext.parquet", index=False)
    pc.to_parquet(OUT / "pr_order_ext.parquet", index=False)

    print(
        f"[01] Saved parquets: commits={len(C):,} {C.atype.value_counts().to_dict()} "
        f"satd={len(S):,} moved={S.moved.mean():.3f} deleted={len(D):,}",
        flush=True,
    )

    # ---------------------------------------------------------------- Unseeded sample (4,000 comments)
    U = pd.DataFrame(
        unseeded_pool,
        columns=[
            "u64", "sha", "file", "language", "file_is_test", "text", "broad_deferral",
            "ctx_stub_body", "ctx_dummy_return", "ctx_mock_hardcode",
            "ctx_lint_suppress", "ctx_any_shortcut", "ctx_code_snippet",
        ],
    )
    # Restrict to clean evaluation commits (added > 0 and added <= MAX_ADDED, ai or human, non-merge)
    valid_c = C[C.atype.isin(["ai", "human"]) & ~C["merge"] & (C.added > 0) & (C.added <= MAX_ADDED)][
        ["sha", "pr_id", "repo_id", "repo", "atype", "agent", "pr_agent"]
    ].rename(columns={"atype": "author_type"})
    U = U.merge(valid_c, on="sha", how="inner")
    # Deduplicate identical normalized comment text within same (repo_id, file) to avoid copy-paste clones
    U["_norm"] = U["text"].map(norm)
    U = U.sort_values("u64", kind="mergesort").drop_duplicates(["repo_id", "file", "_norm"]).drop(columns=["_norm"])

    print(
        f"[01] Eligible unseeded pool after clean commit filter & dedup: {len(U):,} "
        f"by author_type={U.author_type.value_counts().to_dict()} "
        f"by AI agent={U[U.author_type=='ai'].agent.value_counts().to_dict()}",
        flush=True,
    )

    # Exact stratified selection: 2,000 Human + 2,000 AI stratified across agents
    human_u = U[U["author_type"] == "human"].sort_values("u64", kind="mergesort").head(2000)

    ai_u = U[U["author_type"] == "ai"]
    agents = sorted(ai_u["agent"].dropna().unique().tolist())
    target_ai = 2000
    quotas = {}
    avail = {ag: int((ai_u["agent"] == ag).sum()) for ag in agents}
    remaining_agents = list(agents)
    remaining_target = target_ai
    while remaining_agents and remaining_target > 0:
        base_q = remaining_target // len(remaining_agents)
        extra = remaining_target % len(remaining_agents)
        short = [ag for ag in remaining_agents if avail[ag] < base_q]
        if short:
            for ag in short:
                quotas[ag] = avail[ag]
                remaining_target -= avail[ag]
                remaining_agents.remove(ag)
        else:
            for idx_a, ag in enumerate(remaining_agents):
                take = base_q + (1 if idx_a < extra else 0)
                quotas[ag] = min(avail[ag], take)
                remaining_target -= quotas[ag]
            break

    ai_parts = [
        ai_u[ai_u["agent"] == ag].sort_values("u64", kind="mergesort").head(quotas[ag])
        for ag in agents
    ]
    unseeded = pd.concat([*ai_parts, human_u], ignore_index=True)
    # Deterministic shuffle with seed=42
    unseeded = unseeded.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    unseeded.insert(0, "sample_id", np.arange(1, len(unseeded) + 1))

    cols_out = [
        "sample_id", "text", "author_type", "agent", "pr_agent",
        "repo", "repo_id", "pr_id", "sha", "file", "language", "file_is_test",
        "broad_deferral", "ctx_stub_body", "ctx_dummy_return", "ctx_mock_hardcode",
        "ctx_lint_suppress", "ctx_any_shortcut", "ctx_code_snippet",
    ]
    unseeded[cols_out].to_csv(OUT / "unseeded_sample.csv", index=False)
    print(
        f"[01] Saved unseeded_sample.csv: n={len(unseeded):,} "
        f"author_type={unseeded.author_type.value_counts().to_dict()} "
        f"ai_agents={unseeded[unseeded.author_type=='ai'].agent.value_counts().to_dict()} "
        f"total_time={time.time()-t0:.1f}s",
        flush=True,
    )


def selftest():
    init_worker(str(KEYWORDS_PATH))
    patch = (
        "@@ -1,4 +1,14 @@\n"
        " ctx\n"
        "-// TODO: old thing\n"
        "+// TODO: old thing\n"
        "+int a = 1; // plain comment with enough words here\n"
        "+/* FIXME broken\n"
        "+ * second line\n"
        "+ */\n"
        "+// @ts-ignore\n"
        "+const x = foo();\n"
        "+url = \"http://x.y/todo\";\n"
        "+// For now, return a placeholder value\n"
        "+return null;\n"
        "+// Keeping this simple for simplicity in the future\n"
        "+const endpoint = \"http://localhost:3000\"; // simple local config for dev\n"
    )
    sha, fn, lang, is_test, add, nb, lsup, ss, bk, dd, uc = scan(("s1", "src/a/b.ts", patch, (1 << 64) - 1))
    assert lang == "JS/TS" and not is_test, (lang, is_test)
    assert lsup == 1, lsup
    assert dd == ["todo old thing"], dd
    # Verify FIXME block gets ctx_lint_suppress=True (because // @ts-ignore follows right after)
    fixme_rows = [r for r in ss if "FIXME" in r[0]]
    assert len(fixme_rows) == 1 and fixme_rows[0][10] is True, fixme_rows
    # Verify "For now" block gets implicit=True, ctx_dummy_return=True, ctx_any_shortcut=True
    imp_rows = [r for r in ss if "For now" in r[0]]
    assert len(imp_rows) == 1 and imp_rows[0][3] is True and imp_rows[0][8] is True and imp_rows[0][11] is True, imp_rows
    # Verify broad_only caught "for simplicity"
    assert len(bk) == 1, bk
    # Verify unseeded caught the inline localhost comment with ctx_mock_hardcode=True and NOT the @ts-ignore directive
    assert any("simple local config" in u[5] and u[9] is True for u in uc), uc
    assert not any("@ts-ignore" in u[5] for u in uc), uc

    # Python stub test + test file regex edge cases
    py_patch = (
        "@@ -0,0 +1,5 @@\n"
        "+def stub_fn():\n"
        "+    # placeholder implementation\n"
        "+    pass\n"
        "+def real_fn():\n"
        "+    bypass = True\n"
    )
    _, _, _, _, _, _, _, ss2, _, _, _ = scan(("s2", "src/latest.py", py_patch, (1 << 64) - 1))
    assert len(ss2) == 1 and ss2[0][6] is False and ss2[0][7] is True and ss2[0][11] is True, ss2
    assert RX_FILE_IS_TEST.search("src/latest.py") is None
    assert RX_FILE_IS_TEST.search("src/AuthTest.java") is not None
    assert RX_FILE_IS_TEST.search("tests/test_core.py") is not None
    assert RX_FILE_IS_TEST.search("pkg/foo_test.go") is not None
    assert RX_CTX_STUB_BODY.search("const y = { ...props };") is None
    assert RX_CTX_STUB_BODY.search("    ...") is not None
    assert RX_CTX_MOCK_HARDCODE.search("time.sleep(1)") is not None
    assert RX_CTX_MOCK_HARDCODE.search("sleep()") is not None
    print("01_mine_aidev_extended selftest OK!")


if __name__ == "__main__":
    selftest() if "--selftest" in sys.argv else main()
