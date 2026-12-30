#!/usr/bin/env python3
"""
04_postmerge_survival.py
========================
Live GitHub HEAD post-merge survival audit of 300 merged SATD comments:
  - 100 AI Explicit SATD
  - 100 AI Implicit SATD
  - 100 Human SATD (prioritizing all eligible merged human implicit + human explicit)
Restricted to SATD blocks from merged PRs that survived to PR merge (not moved
and not deleted in a later pre-merge commit of the same PR), capped at <=3
comments per repository (prevents single-repo dominance), reproducible seed=42.

Checks current default-branch HEAD via authenticated `gh api` (4 threads, gentle
pacing, repo-level cache on 404 to distinguish FILE_DELETED_OR_RENAMED from
REPO_UNAVAILABLE). Matches each comment using BOTH exact normalized substring
match AND comment-line/block token Jaccard >= 0.65.

Outputs:
  - data/processed/postmerge_survival.csv
  - results/postmerge_survival.json
"""
from __future__ import annotations

import base64
import json
import math
import os
import re
import subprocess
import threading
import time
import urllib.parse
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.contingency_tables import Table2x2

warnings.filterwarnings("ignore")

RESEARCH_ROOT = Path("/home/antigravity/A-Piyas-04/SATD-embedding-DP2/research/implicit_ai_satd")
PROC = Path(os.environ.get("PROC", str(RESEARCH_ROOT / "data" / "processed")))
RESULTS = Path(os.environ.get("RESULTS", str(RESEARCH_ROOT / "results")))
MAX_ADDED = 10_000
SEED = 42
AS_OF_DATE = pd.Timestamp("2026-12-29T00:00:00Z")
JACCARD_THRESHOLD = 0.65
THREADS = int(os.environ.get("THREADS", 4))

# Comment parser matching 01_mine_aidev_extended.py
C_EXT = set(
    "js jsx ts tsx mjs cjs java kt kts scala c h cc cpp hpp cxx cs go rs swift "
    "php dart m mm scss less groovy proto sol vue svelte".split()
)
HASH_EXT = set("py rb sh bash yml yaml toml tf r pl ex exs jl cmake nix ps1".split())
RX_SLASH = re.compile(r"(?:^|\s)//+(.*)$")
RX_HASH = re.compile(r"(?:^|\s)#+(?!!)(.*)$")
RX_STAR = re.compile(r"^\s*\*(?!/)\s?(.*)$")


def file_style(name: str) -> str:
    base = name.rsplit("/", 1)[-1].lower()
    if base.startswith(("dockerfile", "makefile")):
        return "hash"
    ext = base.rsplit(".", 1)[-1] if "." in base else ""
    if ext in HASH_EXT:
        return "hash"
    return "c"


def comment_of(line: str, style: str, in_block: bool):
    if style == "hash":
        m = RX_HASH.search(line)
        return (m.group(1).strip() if m else None), False
    if in_block:
        end = line.find("*/")
        text = line if end < 0 else line[:end]
        return text.strip().lstrip("*").strip(), end < 0
    start = line.find("/*")
    m = RX_SLASH.search(line)
    if start >= 0 and not (m and m.start() < start):
        end = line.find("*/", start + 2)
        text = line[start + 2:] if end < 0 else line[start + 2:end]
        return text.strip().lstrip("*").strip(), end < 0
    if m:
        return m.group(1).strip(), False
    m = RX_STAR.match(line)
    return (m.group(1).strip() if m else None), False


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()


def extract_head_comments(source_text: str, fname: str):
    """Return (comment_lines, comment_blocks) parsed from full source file at HEAD."""
    style = file_style(fname)
    in_block = False
    lines = []
    blocks = []
    cur = []
    for raw in source_text.splitlines():
        c, in_block = comment_of(raw, style, in_block)
        if c:
            lines.append(c)
            cur.append(c)
        else:
            if cur:
                blocks.append("\n".join(cur))
                cur = []
    if cur:
        blocks.append("\n".join(cur))
    return lines, blocks


def match_comment_in_head(target_text: str, target_key: str, source_text: str, fname: str):
    """Check if target SATD comment survives in source_text at HEAD.

    Matches via BOTH:
      1) Exact normalized substring match (against parsed HEAD comment blocks/corpus,
         or exact full-line match for very short <12 char comments)
      2) Comment-line / block / sliding-window token Jaccard >= 0.65
    Returns (survived: bool, method: str, max_jaccard: float).
    """
    head_lines, head_blocks = extract_head_comments(source_text, fname)
    norm_target = norm(target_text)
    if not norm_target:
        return False, "empty_target", 0.0

    head_lines_norm = [norm(x) for x in head_lines if norm(x)]
    head_blocks_norm = [norm(x) for x in head_blocks if norm(x)]
    all_comments_norm = " ".join(head_lines_norm)

    # 1. Exact normalized match
    if len(norm_target) >= 12:
        if norm_target in all_comments_norm:
            return True, "exact_substring", 1.0
    else:
        if norm_target in head_lines_norm or norm_target in head_blocks_norm:
            return True, "exact_line", 1.0

    # Also check exact normalized substring on distinctive SATD key lines (>=18 chars)
    for k in (target_key or "").split("|"):
        k = k.strip()
        if len(k) >= 18 and k in all_comments_norm:
            return True, "exact_key_substring", 1.0

    # 2. Token Jaccard similarity against head blocks, head lines, and k-line windows
    t_tokens = set(norm_target.split())
    if not t_tokens:
        return False, "no_tokens", 0.0

    n_target_lines = max(1, len([ln for ln in target_text.splitlines() if norm(ln)]))
    candidates = []
    for b in head_blocks_norm:
        candidates.append(set(b.split()))
    for ln in head_lines_norm:
        candidates.append(set(ln.split()))
    if n_target_lines > 1 and len(head_lines_norm) >= n_target_lines:
        for i in range(len(head_lines_norm) - n_target_lines + 1):
            w = " ".join(head_lines_norm[i:i + n_target_lines])
            candidates.append(set(w.split()))

    max_j = 0.0
    for c_tok in candidates:
        if not c_tok:
            continue
        inter = len(t_tokens & c_tok)
        if inter == 0:
            continue
        j = inter / len(t_tokens | c_tok)
        if j > max_j:
            max_j = j

    # Also check per-line max Jaccard when target is multi-line and >=4 tokens on a key line
    if max_j < JACCARD_THRESHOLD and n_target_lines > 1:
        key_lines = [k.strip() for k in (target_key or "").split("|") if len(k.strip().split()) >= 4]
        for kl in key_lines:
            kl_tok = set(kl.split())
            for ln in head_lines_norm:
                l_tok = set(ln.split())
                if not l_tok:
                    continue
                inter = len(kl_tok & l_tok)
                if inter:
                    j = inter / len(kl_tok | l_tok)
                    if j > max_j:
                        max_j = j

    if max_j >= JACCARD_THRESHOLD and (len(t_tokens) >= 2 or max_j == 1.0):
        return True, "jaccard", round(max_j, 4)

    # Fallback: check raw file normalized substring (in case comment syntax changed slightly, e.g. docstring)
    if len(norm_target) >= 20 and norm_target in norm(source_text):
        return True, "raw_file_substring", 1.0

    return False, "none", round(max_j, 4)


def r(x, n=4):
    if x is None:
        return None
    if isinstance(x, (list, tuple, np.ndarray)):
        return [r(i, n) for i in x]
    x = float(x)
    if not np.isfinite(x):
        return None
    return float(f"{x:.{n}g}")


def wilson_ci(k: int, n: int, z: float = 1.959963984540054):
    if n == 0:
        return [None, None]
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)
    return [r(max(0.0, 100.0 * (center - half))), r(min(100.0, 100.0 * (center + half)))]


def two_by_two(a_pos: int, a_tot: int, b_pos: int, b_tot: int):
    t = np.array([[a_pos, a_tot - a_pos], [b_pos, b_tot - b_pos]], dtype=float)
    T = Table2x2(t)
    chi = stats.chi2_contingency(t)
    fish_or, fish_p = stats.fisher_exact(t.astype(int))
    return {
        "g1_survived": int(a_pos),
        "g1_total": int(a_tot),
        "g1_pct": r(100.0 * a_pos / a_tot) if a_tot else None,
        "g1_ci": wilson_ci(a_pos, a_tot),
        "g2_survived": int(b_pos),
        "g2_total": int(b_tot),
        "g2_pct": r(100.0 * b_pos / b_tot) if b_tot else None,
        "g2_ci": wilson_ci(b_pos, b_tot),
        "or": r(T.oddsratio),
        "ci": r(T.oddsratio_confint()),
        "fisher_or": r(fish_or),
        "fisher_p": r(fish_p),
        "chi2": r(chi[0]),
        "chi2_p": r(chi[1]),
    }


def gh_api_json(endpoint: str, max_retries: int = 3):
    """Run `gh api <endpoint>` without shell; return (http_ok, status_code, json_obj_or_err)."""
    for attempt in range(max_retries):
        proc = subprocess.run(
            ["gh", "api", endpoint],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if proc.returncode == 0:
            try:
                return True, 200, json.loads(proc.stdout)
            except Exception as exc:
                return False, 200, str(exc)
        err = (proc.stderr or "") + " " + (proc.stdout or "")
        m = re.search(r"HTTP\s+(\d{3})", err)
        code = int(m.group(1)) if m else 0
        if code in (429, 500, 502, 503, 504) or "secondary rate limit" in err.lower():
            time.sleep(2.0 * (attempt + 1))
            continue
        return False, code, err[:200].strip()
    return False, 429, "rate_limited_after_retries"


def fetch_rate_limit():
    ok, _, obj = gh_api_json("rate_limit")
    if ok and isinstance(obj, dict):
        return obj.get("resources", {}).get("core", {})
    return {}


def sample_capped(df: pd.DataFrame, target: int, max_per_repo: int, repo_counts: dict[str, int], rng: np.random.Generator):
    """Deterministically sample up to `target` rows respecting global per-repo cap."""
    idx = rng.permutation(len(df))
    picked = []
    for i in idx:
        row = df.iloc[i]
        rp = row["repo"]
        if repo_counts.get(rp, 0) >= max_per_repo:
            continue
        picked.append(row)
        repo_counts[rp] = repo_counts.get(rp, 0) + 1
        if len(picked) >= target:
            break
    return pd.DataFrame(picked) if picked else df.iloc[0:0].copy()


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    rl_before = fetch_rate_limit()
    print(f"[04] GitHub core API rate limit before run: {rl_before}", flush=True)
    if rl_before and rl_before.get("remaining", 9999) < 400:
        raise RuntimeError(f"Insufficient GitHub API quota: {rl_before}")

    print("[04] Loading satd_ext, deleted_ext, pr_order_ext to identify merged SATD surviving to merge...", flush=True)
    S = pd.read_parquet(PROC / "satd_ext.parquet")
    D = pd.read_parquet(PROC / "deleted_ext.parquet")
    O = pd.read_parquet(PROC / "pr_order_ext.parquet")

    # Determine which SATD items were deleted in a later commit of the SAME PR (pre-merge removal)
    O_nm = O[~O["merge"]].sort_values(["pr_id", "idx"]).copy()
    O_nm["pos"] = O_nm.groupby("pr_id").cumcount()
    D_ord = D.merge(O_nm[["sha", "pr_id", "pos"]], on="sha", how="inner")
    dels: dict[tuple[int, str], set[int]] = {}
    for k, pid, pos in zip(D_ord.key, D_ord.pr_id, D_ord.pos):
        dels.setdefault((pid, k), set()).add(pos)

    S_clean = S[
        (~S["moved"])
        & (S["pr_merged"] == True)
        & (S["atype"].isin(["ai", "human"]))
        & (S["commit_added"] > 0)
        & (S["commit_added"] <= MAX_ADDED)
        & (S["strict"] | S["implicit"])
        & (S["repo"].notna())
        & (S["file"].notna())
    ].copy()

    # Attach pos in PR for pre-merge removal check
    sha_pos = O_nm.drop_duplicates(["pr_id", "sha"]).set_index(["pr_id", "sha"])["pos"].to_dict()
    S_clean["pos"] = [sha_pos.get((p, s), 0) for p, s in zip(S_clean.pr_id, S_clean.sha)]

    # Check whether item was deleted at a strictly later commit in the same PR
    readd: dict[tuple[int, str], set[int]] = {}
    for key, pid, pos in zip(S_clean.key, S_clean.pr_id, S_clean.pos):
        for k in key.split("|"):
            readd.setdefault((pid, k), set()).add(pos)

    removed_premerge = []
    for key, pid, pos in zip(S_clean.key, S_clean.pr_id, S_clean.pos):
        rem = False
        for k in key.split("|"):
            for p2 in dels.get((pid, k), ()):
                if p2 > pos and p2 not in readd.get((pid, k), ()):
                    rem = True
                    break
            if rem:
                break
        removed_premerge.append(rem)

    S_clean["removed_premerge"] = removed_premerge
    n_premerge_removed = int(S_clean["removed_premerge"].sum())
    S_merged = S_clean[~S_clean["removed_premerge"]].copy()
    S_merged["kind"] = np.where(S_merged["strict"], "explicit", "implicit")
    S_merged["group"] = np.where(
        S_merged["atype"] == "ai",
        np.where(S_merged["strict"], "ai_explicit", "ai_implicit"),
        "human",
    )
    # Deduplicate by (repo, file, key) so the exact same comment is not sampled twice
    S_merged = S_merged.sort_values(["pr_id", "sha", "file", "key"]).drop_duplicates(["repo", "file", "key"]).reset_index(drop=True)

    print(
        f"[04] Eligible merged SATD surviving to merge (excluded {n_premerge_removed} pre-merge removed): "
        f"total={len(S_merged):,} breakdown={S_merged.groupby(['atype', 'kind']).size().to_dict()}",
        flush=True,
    )

    # Stratified sampling (seed=42, max 3 per repo)
    rng = np.random.default_rng(SEED)
    repo_counts: dict[str, int] = {}

    # 1. Human: prioritize all eligible merged human implicit first, then human explicit to reach 100
    h_imp_pool = S_merged[(S_merged.atype == "human") & (S_merged.kind == "implicit")]
    h_exp_pool = S_merged[(S_merged.atype == "human") & (S_merged.kind == "explicit")]
    s_h_imp = sample_capped(h_imp_pool, min(100, len(h_imp_pool)), 3, repo_counts, rng)
    need_h_exp = 100 - len(s_h_imp)
    s_h_exp = sample_capped(h_exp_pool, need_h_exp, 3, repo_counts, rng)
    # If repo cap=3 left human <100, relax cap slightly for remaining human items only
    if len(s_h_imp) + len(s_h_exp) < 100:
        picked_keys = set(zip(s_h_exp.repo, s_h_exp.file, s_h_exp.key))
        rem_h = h_exp_pool[~h_exp_pool.apply(lambda x: (x.repo, x.file, x.key) in picked_keys, axis=1)]
        extra_h = sample_capped(rem_h, 100 - len(s_h_imp) - len(s_h_exp), 6, repo_counts, rng)
        s_h_exp = pd.concat([s_h_exp, extra_h], ignore_index=True)

    # 2. AI Explicit (100) and AI Implicit (100) with max 3 per repo
    ai_exp_pool = S_merged[(S_merged.atype == "ai") & (S_merged.kind == "explicit")]
    ai_imp_pool = S_merged[(S_merged.atype == "ai") & (S_merged.kind == "implicit")]
    s_ai_exp = sample_capped(ai_exp_pool, 100, 3, repo_counts, rng)
    s_ai_imp = sample_capped(ai_imp_pool, 100, 3, repo_counts, rng)

    sample = pd.concat([s_ai_exp, s_ai_imp, s_h_imp, s_h_exp], ignore_index=True)
    sample["merged_dt"] = pd.to_datetime(sample["merged_at"], utc=True)
    sample["days_since_merge"] = (AS_OF_DATE - sample["merged_dt"]).dt.total_seconds() / 86400.0
    sample["sample_id"] = np.arange(1, len(sample) + 1)

    print(
        f"[04] Sampled n={len(sample)} comments across {sample.repo.nunique()} unique repos "
        f"(max/repo={sample.repo.value_counts().max()}): "
        f"groups={sample.groupby(['group', 'kind']).size().to_dict()}",
        flush=True,
    )

    # Concurrent HEAD lookup via gh api
    repo_cache: dict[str, tuple[bool, int]] = {}
    cache_lock = threading.Lock()

    def check_repo_available(repo: str) -> tuple[bool, int]:
        with cache_lock:
            if repo in repo_cache:
                return repo_cache[repo]
        time.sleep(0.08)
        ok, code, _ = gh_api_json(f"repos/{repo}")
        with cache_lock:
            repo_cache[repo] = (ok, code)
        return ok, code

    def check_one(row_dict: dict) -> dict:
        repo = row_dict["repo"]
        path = row_dict["file"]
        quoted_path = urllib.parse.quote(path, safe="/")
        time.sleep(0.08)
        ok, code, obj = gh_api_json(f"repos/{repo}/contents/{quoted_path}")

        status = None
        match_method = "none"
        max_jaccard = 0.0
        note = ""

        if ok and isinstance(obj, dict):
            raw_content = None
            b64 = obj.get("content")
            if b64:
                try:
                    raw_content = base64.b64decode(b64).decode("utf-8", errors="replace")
                except Exception as exc:
                    note = f"b64_decode_err:{exc}"
            elif obj.get("sha"):
                # Large file (>1MB) fallback via git/blobs
                time.sleep(0.08)
                ok_b, _, obj_b = gh_api_json(f"repos/{repo}/git/blobs/{obj['sha']}")
                if ok_b and isinstance(obj_b, dict) and obj_b.get("content"):
                    raw_content = base64.b64decode(obj_b["content"]).decode("utf-8", errors="replace")
            if raw_content is not None:
                surv, method, mj = match_comment_in_head(row_dict["text"], row_dict["key"], raw_content, path)
                status = "SURVIVED" if surv else "REMOVED_FILE_EXISTS"
                match_method = method
                max_jaccard = mj
            else:
                status = "REPO_UNAVAILABLE"
                note = f"empty_or_dir_content:{note}"
        else:
            # Distinguish FILE_DELETED_OR_RENAMED vs REPO_UNAVAILABLE via repos/{repo}
            repo_ok, repo_code = check_repo_available(repo)
            if repo_ok:
                status = "FILE_DELETED_OR_RENAMED"
                note = f"file_http_{code}"
            else:
                status = "REPO_UNAVAILABLE"
                note = f"repo_http_{repo_code}"

        return {
            "sample_id": int(row_dict["sample_id"]),
            "group": row_dict["group"],
            "author_type": row_dict["atype"],
            "agent": row_dict["agent"] if pd.notna(row_dict["agent"]) else "Human",
            "pr_agent": row_dict["pr_agent"],
            "kind": row_dict["kind"],
            "repo": repo,
            "repo_id": int(row_dict["repo_id"]),
            "stars": int(row_dict["stars"]) if pd.notna(row_dict["stars"]) else 0,
            "pr_id": int(row_dict["pr_id"]),
            "sha": row_dict["sha"],
            "file": path,
            "lang": row_dict["lang"],
            "file_is_test": bool(row_dict["file_is_test"]),
            "ctx_any_shortcut": bool(row_dict["ctx_any_shortcut"]),
            "merged_at": row_dict["merged_at"],
            "days_since_merge": round(float(row_dict["days_since_merge"]), 2),
            "status": status,
            "match_method": match_method,
            "max_jaccard": max_jaccard,
            "note": note,
            "text": row_dict["text"],
        }

    print(f"[04] Querying GitHub HEAD for {len(sample)} items with {THREADS} threads...", flush=True)
    t0 = time.time()
    records = sample.to_dict(orient="records")
    results_list = []
    with ThreadPoolExecutor(max_workers=THREADS) as ex:
        futs = [ex.submit(check_one, rec) for rec in records]
        for done_i, fut in enumerate(as_completed(futs), 1):
            results_list.append(fut.result())
            if done_i % 50 == 0 or done_i == len(records):
                print(f"[04] Checked {done_i}/{len(records)} ({time.time()-t0:.1f}s)", flush=True)

    df_res = pd.DataFrame(results_list).sort_values("sample_id").reset_index(drop=True)
    csv_path = PROC / "postmerge_survival.csv"
    df_res.to_csv(csv_path, index=False)
    print(f"[04] Saved {csv_path}", flush=True)

    # ---------------------------------------------------------------- Statistics
    rl_after = fetch_rate_limit()
    out = {
        "as_of_date": "2026-12-29",
        "seed": SEED,
        "jaccard_threshold": JACCARD_THRESHOLD,
        "sample_design": {
            "total_sampled": int(len(df_res)),
            "unique_repos": int(df_res["repo"].nunique()),
            "max_items_per_repo": int(df_res["repo"].value_counts().max()),
            "excluded_premerge_removed_from_pool": n_premerge_removed,
            "group_counts": {k: int(v) for k, v in df_res["group"].value_counts().items()},
            "human_kind_breakdown": {
                k: int(v) for k, v in df_res[df_res.author_type == "human"]["kind"].value_counts().items()
            },
            "median_days_since_merge": {
                k: r(v) for k, v in df_res.groupby("group")["days_since_merge"].median().items()
            },
        },
        "gh_rate_limit": {"before": rl_before, "after": rl_after},
        "status_breakdown": {},
        "match_methods_among_survived": {
            k: int(v) for k, v in df_res[df_res.status == "SURVIVED"]["match_method"].value_counts().items()
        },
    }

    for grp in ["ai_explicit", "ai_implicit", "human"]:
        g = df_res[df_res["group"] == grp]
        st = {s: int((g["status"] == s).sum()) for s in ["SURVIVED", "REMOVED_FILE_EXISTS", "FILE_DELETED_OR_RENAMED", "REPO_UNAVAILABLE"]}
        out["status_breakdown"][grp] = st

    # Survival percentages + Wilson 95% CIs (conditional on file_exists AND unconditional over repo_available)
    def summarize_survival(df_sub: pd.DataFrame, label: str):
        groups = ["ai_explicit", "ai_implicit", "human"]
        rates = {}
        for grp in groups:
            g = df_sub[df_sub["group"] == grp]
            n = len(g)
            k = int((g["status"] == "SURVIVED").sum())
            g_prod = g[~g["file_is_test"]]
            g_test = g[g["file_is_test"]]
            rates[grp] = {
                "survived": k,
                "total": int(n),
                "survival_pct": r(100.0 * k / n) if n else None,
                "wilson_ci": wilson_ci(k, n),
                "prod_only": {
                    "survived": int((g_prod["status"] == "SURVIVED").sum()),
                    "total": int(len(g_prod)),
                    "survival_pct": r(100.0 * (g_prod["status"] == "SURVIVED").mean()) if len(g_prod) else None,
                    "wilson_ci": wilson_ci(int((g_prod["status"] == "SURVIVED").sum()), len(g_prod)),
                },
                "test_only": {
                    "survived": int((g_test["status"] == "SURVIVED").sum()),
                    "total": int(len(g_test)),
                    "survival_pct": r(100.0 * (g_test["status"] == "SURVIVED").mean()) if len(g_test) else None,
                    "wilson_ci": wilson_ci(int((g_test["status"] == "SURVIVED").sum()), len(g_test)),
                },
            }

        # Also split human into human_explicit vs human_implicit
        for hk in ["explicit", "implicit"]:
            gh = df_sub[(df_sub["author_type"] == "human") & (df_sub["kind"] == hk)]
            k = int((gh["status"] == "SURVIVED").sum())
            rates[f"human_{hk}"] = {
                "survived": k,
                "total": int(len(gh)),
                "survival_pct": r(100.0 * k / len(gh)) if len(gh) else None,
                "wilson_ci": wilson_ci(k, len(gh)),
            }

        # Pairwise Fisher / chi2 comparisons
        pairs = {
            "ai_implicit_vs_ai_explicit": two_by_two(
                rates["ai_implicit"]["survived"], rates["ai_implicit"]["total"],
                rates["ai_explicit"]["survived"], rates["ai_explicit"]["total"],
            ),
            "ai_implicit_vs_human": two_by_two(
                rates["ai_implicit"]["survived"], rates["ai_implicit"]["total"],
                rates["human"]["survived"], rates["human"]["total"],
            ),
            "ai_explicit_vs_human": two_by_two(
                rates["ai_explicit"]["survived"], rates["ai_explicit"]["total"],
                rates["human"]["survived"], rates["human"]["total"],
            ),
        }

        # Adjusted logistic regression controlling for days_since_merge, file_is_test, log_stars
        d_reg = df_sub.copy()
        d_reg["survived_bin"] = (d_reg["status"] == "SURVIVED").astype(int)
        d_reg["file_is_test_int"] = d_reg["file_is_test"].astype(int)
        d_reg["log_stars"] = np.log1p(d_reg["stars"].clip(lower=0))
        d_reg["days_100"] = d_reg["days_since_merge"] / 100.0

        def fit_adj(ref_grp: str):
            formula = f"survived_bin ~ C(group, Treatment('{ref_grp}')) + days_100 + file_is_test_int + log_stars"
            try:
                fit = smf.glm(formula, d_reg, family=sm.families.Binomial()).fit(
                    cov_type="cluster", cov_kwds={"groups": d_reg["repo_id"].values}
                )
            except Exception:
                fit = smf.glm(formula, d_reg, family=sm.families.Binomial()).fit(cov_type="HC1")
            res_terms = {}
            for nm in fit.params.index:
                if nm == "Intercept":
                    continue
                lo, hi = fit.conf_int().loc[nm]
                key = nm.split("[T.")[1][:-1] if "[T." in nm else nm
                res_terms[key] = {
                    "or": r(np.exp(fit.params[nm])),
                    "ci": r([np.exp(lo), np.exp(hi)]),
                    "p": r(fit.pvalues[nm]),
                    "n": int(fit.nobs),
                }
            return res_terms

        return {
            "scope": label,
            "n_total": int(len(df_sub)),
            "rates": rates,
            "pairwise_tests": pairs,
            "adjusted_logit_ref_ai_explicit": fit_adj("ai_explicit"),
            "adjusted_logit_ref_human": fit_adj("human"),
        }

    df_file_exists = df_res[df_res["status"].isin(["SURVIVED", "REMOVED_FILE_EXISTS"])].copy()
    df_repo_avail = df_res[df_res["status"] != "REPO_UNAVAILABLE"].copy()

    out["conditional_file_exists"] = summarize_survival(df_file_exists, "conditional_on_file_exists")
    out["unconditional_repo_available"] = summarize_survival(df_repo_avail, "unconditional_over_repo_available")

    # Pooled implicit vs explicit (AI + Human) conditional on file still existing at HEAD
    fe_imp = df_file_exists[df_file_exists["kind"] == "implicit"]
    fe_exp = df_file_exists[df_file_exists["kind"] == "explicit"]
    d_pool = df_file_exists.copy()
    d_pool["survived_bin"] = (d_pool["status"] == "SURVIVED").astype(int)
    d_pool["is_implicit"] = (d_pool["kind"] == "implicit").astype(int)
    d_pool["is_ai"] = (d_pool["author_type"] == "ai").astype(int)
    d_pool["file_is_test_int"] = d_pool["file_is_test"].astype(int)
    d_pool["log_stars"] = np.log1p(d_pool["stars"].clip(lower=0))
    d_pool["days_100"] = d_pool["days_since_merge"] / 100.0
    fit_pool = smf.glm(
        "survived_bin ~ is_implicit + is_ai + days_100 + file_is_test_int + log_stars",
        d_pool,
        family=sm.families.Binomial(),
    ).fit(cov_type="cluster", cov_kwds={"groups": d_pool["repo_id"].values})
    lo_p, hi_p = fit_pool.conf_int().loc["is_implicit"]

    # File deletion / rename comparison (AI implicit vs AI explicit, repo available)
    ra_ai_imp = df_repo_avail[df_repo_avail["group"] == "ai_implicit"]
    ra_ai_exp = df_repo_avail[df_repo_avail["group"] == "ai_explicit"]
    ra_hu = df_repo_avail[df_repo_avail["group"] == "human"]

    out["pooled_marker_effect_file_exists"] = {
        "crude_implicit_vs_explicit": two_by_two(
            int((fe_imp["status"] == "SURVIVED").sum()), len(fe_imp),
            int((fe_exp["status"] == "SURVIVED").sum()), len(fe_exp),
        ),
        "adjusted_logit_is_implicit": {
            "or": r(np.exp(fit_pool.params["is_implicit"])),
            "ci": r([np.exp(lo_p), np.exp(hi_p)]),
            "p": r(fit_pool.pvalues["is_implicit"]),
            "n": int(fit_pool.nobs),
        },
    }
    out["file_deleted_or_renamed_rates"] = {
        "ai_implicit_vs_ai_explicit": two_by_two(
            int((ra_ai_imp["status"] == "FILE_DELETED_OR_RENAMED").sum()), len(ra_ai_imp),
            int((ra_ai_exp["status"] == "FILE_DELETED_OR_RENAMED").sum()), len(ra_ai_exp),
        ),
        "ai_implicit_vs_human": two_by_two(
            int((ra_ai_imp["status"] == "FILE_DELETED_OR_RENAMED").sum()), len(ra_ai_imp),
            int((ra_hu["status"] == "FILE_DELETED_OR_RENAMED").sum()), len(ra_hu),
        ),
    }

    out_path = RESULTS / "postmerge_survival.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[04] Wrote {out_path}", flush=True)


def recompute_from_csv():
    """Recompute postmerge_survival.json from existing data/processed/postmerge_survival.csv without API calls."""
    csv_path = PROC / "postmerge_survival.csv"
    df_res = pd.read_csv(csv_path)
    existing = {}
    out_path = RESULTS / "postmerge_survival.json"
    if out_path.exists():
        existing = json.loads(out_path.read_text(encoding="utf-8"))

    df_file_exists = df_res[df_res["status"].isin(["SURVIVED", "REMOVED_FILE_EXISTS"])].copy()
    df_repo_avail = df_res[df_res["status"] != "REPO_UNAVAILABLE"].copy()

    fe_imp = df_file_exists[df_file_exists["kind"] == "implicit"]
    fe_exp = df_file_exists[df_file_exists["kind"] == "explicit"]
    d_pool = df_file_exists.copy()
    d_pool["survived_bin"] = (d_pool["status"] == "SURVIVED").astype(int)
    d_pool["is_implicit"] = (d_pool["kind"] == "implicit").astype(int)
    d_pool["is_ai"] = (d_pool["author_type"] == "ai").astype(int)
    d_pool["file_is_test_int"] = d_pool["file_is_test"].astype(int)
    d_pool["log_stars"] = np.log1p(d_pool["stars"].clip(lower=0))
    d_pool["days_100"] = d_pool["days_since_merge"] / 100.0
    fit_pool = smf.glm(
        "survived_bin ~ is_implicit + is_ai + days_100 + file_is_test_int + log_stars",
        d_pool,
        family=sm.families.Binomial(),
    ).fit(cov_type="cluster", cov_kwds={"groups": d_pool["repo_id"].values})
    lo_p, hi_p = fit_pool.conf_int().loc["is_implicit"]

    ra_ai_imp = df_repo_avail[df_repo_avail["group"] == "ai_implicit"]
    ra_ai_exp = df_repo_avail[df_repo_avail["group"] == "ai_explicit"]
    ra_hu = df_repo_avail[df_repo_avail["group"] == "human"]

    existing["pooled_marker_effect_file_exists"] = {
        "crude_implicit_vs_explicit": two_by_two(
            int((fe_imp["status"] == "SURVIVED").sum()), len(fe_imp),
            int((fe_exp["status"] == "SURVIVED").sum()), len(fe_exp),
        ),
        "adjusted_logit_is_implicit": {
            "or": r(np.exp(fit_pool.params["is_implicit"])),
            "ci": r([np.exp(lo_p), np.exp(hi_p)]),
            "p": r(fit_pool.pvalues["is_implicit"]),
            "n": int(fit_pool.nobs),
        },
    }
    existing["file_deleted_or_renamed_rates"] = {
        "ai_implicit_vs_ai_explicit": two_by_two(
            int((ra_ai_imp["status"] == "FILE_DELETED_OR_RENAMED").sum()), len(ra_ai_imp),
            int((ra_ai_exp["status"] == "FILE_DELETED_OR_RENAMED").sum()), len(ra_ai_exp),
        ),
        "ai_implicit_vs_human": two_by_two(
            int((ra_ai_imp["status"] == "FILE_DELETED_OR_RENAMED").sum()), len(ra_ai_imp),
            int((ra_hu["status"] == "FILE_DELETED_OR_RENAMED").sum()), len(ra_hu),
        ),
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(existing, f, indent=2)
    print(f"[04] Enriched {out_path} from {csv_path}", flush=True)


if __name__ == "__main__":
    import sys
    recompute_from_csv() if "--from-csv" in sys.argv else main()
