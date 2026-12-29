"""Mine self-admitted technical debt (SATD) from AIDev v4 commit patches.

Input : AIDev v4 parquet tables (downloaded if missing), Xiao et al. keyword list
Output: <WORK>/commits.parquet  one row per commit (author type, size, SATD counts)
        <WORK>/satd.parquet     one row per SATD comment line block added
        <WORK>/deleted.parquet  SATD-looking comment lines deleted, for tracking

Run on a cloud machine (4+ cores, ~10 GB disk):  python 01_mine_aidev.py
Smoke test without any download:                 python 01_mine_aidev.py --selftest
"""
import os
import re
import sys
import urllib.request
from multiprocessing import Pool

import pandas as pd

WORK = os.environ.get("WORK", "work")
RAW = os.environ.get("RAW", WORK)          # where the AIDev tables live
LIMIT = int(os.environ.get("LIMIT", 0))   # stop after N batches (smoke test only)
WORKERS = int(os.environ.get("WORKERS", os.cpu_count() or 2))
BASE = "https://huggingface.co/datasets/hao-li/AIDev/resolve/v4/"
KEYWORDS_URL = ("https://raw.githubusercontent.com/NAIST-SE/SATDinBuildSystems/"
                "master/Dataset/keywords_list.txt")
TABLES = ["pr_commit_details", "pr_commits", "pull_request", "repository"]

# ---------------------------------------------------------------- authorship
AGENT_LOGINS = {
    "copilot": "Copilot", "copilot-swe-agent[bot]": "Copilot",
    "copilot-swe-agent": "Copilot", "devin-ai-integration[bot]": "Devin",
    "cursoragent": "Cursor", "cursor[bot]": "Cursor",
    "google-labs-jules[bot]": "Jules", "claude": "Claude", "claude[bot]": "Claude",
}
RX_CLAUDE = re.compile(r"co-authored-by:\s*claude", re.I)
RX_CURSOR = re.compile(r"co-authored-by:\s*cursor", re.I)
RX_AI_ANY = re.compile(r"co-authored-by:[^\n]*(claude|cursor|copilot|devin|codex|jules|gemini)"
                       r"|generated with \[?claude|chatgpt\.com/codex", re.I)
RX_MERGE = re.compile(r"^\s*merge (branch|remote|pull|main|master|upstream|commit|tag)\b", re.I)
# Agents that commit through their own account: a commit by a person in these PRs
# is attributable to that person. (Codex, Cursor and Claude Code can commit under
# the developer's own login, so "human" commits there are ambiguous.)
OWN_ACCOUNT_PRS = {"Copilot", "Devin", "Google_Jules"}


def author_type(author, message, pr_agent):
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
C_EXT = set("js jsx ts tsx mjs cjs java kt kts scala c h cc cpp hpp cxx cs go rs swift "
            "php dart m mm scss less groovy proto sol vue svelte".split())
HASH_EXT = set("py rb sh bash yml yaml toml tf r pl ex exs jl cmake nix ps1".split())
LANG = {"js": "JS/TS", "jsx": "JS/TS", "ts": "JS/TS", "tsx": "JS/TS", "mjs": "JS/TS",
        "cjs": "JS/TS", "vue": "JS/TS", "svelte": "JS/TS", "py": "Python", "java": "JVM",
        "kt": "JVM", "kts": "JVM", "scala": "JVM", "groovy": "JVM", "c": "C/C++",
        "h": "C/C++", "cc": "C/C++", "cpp": "C/C++", "hpp": "C/C++", "cxx": "C/C++",
        "cs": "C#", "go": "Go", "rs": "Rust", "yml": "Config/Shell", "yaml": "Config/Shell",
        "toml": "Config/Shell", "tf": "Config/Shell", "sh": "Config/Shell",
        "bash": "Config/Shell", "ps1": "Config/Shell", "cmake": "Config/Shell"}
RX_VENDOR = re.compile(r"(^|/)(vendor|node_modules|dist|build|out|target|bin|third[_-]?party|"
                       r"godeps|bundle|generated|__generated__|\.venv|venv|site-packages)/"
                       r"|\.min\.|_pb2|\.pb\.|\.g\.dart|\.lock$|-lock\.|\.designer\.cs$", re.I)


def file_style(name):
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


def comment_of(line, style, in_block):
    """Return (comment text or None, new in_block) for one source line."""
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
    m = RX_STAR.match(line)           # hunk that starts inside a block comment
    return (m.group(1).strip() if m else None), False


def norm(s):
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


# ---------------------------------------------------------------- SATD lexicons
def paper_regex(path):
    kws = [k.strip() for k in open(path, encoding="utf-8").read().split(", ") if k.strip()]
    parts = []
    for k in kws:                      # same construction as the authors' script
        if k == "broken":
            parts.append(r"\bbroken\b(?!\s+down\b)")
            continue
        e = re.sub(r"(\\ |\s)+", r"\\s+", re.escape(k)).replace("’", "(?:'|’)")
        parts.append(rf"\b{e}\b")
    return re.compile("(?is)(" + "|".join(parts) + ")")


RX_STRICT = re.compile(
    r"\b(?:todo|fixme|kludge|workarounds?|work-around|hack|hacky|technical debt|tech debt)\b"
    r"|\b(?-i:XXX)\b"                 # upper case only: 'xxx' is often a filler string
    r"|\btemporary (?:fix|solution|hack|workaround|implementation)\b"
    r"|\b(?:quick|dirty) (?:fix|hack)\b|\bshould be (?:refactored|removed|replaced)\b"
    r"|\bneeds? (?:refactoring|cleanup|to be (?:refactored|fixed|implemented))\b", re.I)
# Exploratory: debt stated without the classic markers.
RX_IMPLICIT = re.compile(
    r"\bfor now\b|\bplaceholder (?:implementation|for|until|value|logic)\b"
    r"|\bin a (?:real|production|full)[ -](?:implementation|app|application|world|scenario|system|environment)\b"
    r"|\bsimplified (?:version|implementation|approach|logic)\b|\bnot (?:yet )?(?:implemented|supported yet)\b"
    r"|\b(?:mock|stub|dummy|basic|naive) implementation\b|\bin production,? (?:this|you|we|use)\b", re.I)
RX_PAPER = None


def init(path):
    global RX_PAPER
    RX_PAPER = paper_regex(path)


def scan(job):
    """Parse one patch. Returns counts plus SATD blocks added and SATD lines deleted."""
    sha, fname, patch = job
    style, lang = file_style(fname)
    added, blocks, cur, deleted = 0, [], [], []
    block_new = block_old = False
    for line in patch.split("\n"):
        tag, body = line[:1], line[1:]
        if line.startswith("@@"):
            block_new = block_old = False
            if cur:
                blocks.append(cur); cur = []
            continue
        if tag == "-":
            c, block_old = comment_of(body, style, block_old)
            if c and (RX_STRICT.search(c) or RX_IMPLICIT.search(c) or RX_PAPER.search(c)):
                deleted.append(norm(c))
            continue
        c, block_new = comment_of(body, style, block_new)
        if tag == "+":
            added += 1 if body.strip() else 0
            if c:
                cur.append(c)
                continue
        else:
            _, block_old = comment_of(body, style, block_old)
        if cur:
            blocks.append(cur); cur = []
    if cur:
        blocks.append(cur)
    satd = []
    for b in blocks:
        text = "\n".join(b)
        s, i, p = RX_STRICT.search(text), RX_IMPLICIT.search(text), RX_PAPER.search(text)
        if s or i or p:
            key = [norm(x) for x in b if (RX_STRICT if s else RX_IMPLICIT if i else RX_PAPER).search(x)]
            satd.append((text[:600], "|".join(k for k in key if k) or norm(text)[:200],
                         bool(s), bool(i), bool(p)))
    return sha, fname, lang, added, len(blocks), satd, deleted


# ---------------------------------------------------------------- driver
def fetch():
    os.makedirs(WORK, exist_ok=True)
    for t in TABLES:
        p = f"{RAW}/{t}.parquet"
        if not os.path.exists(p):
            urllib.request.urlretrieve(BASE + t + ".parquet", p + ".part")
            os.replace(p + ".part", p)
    p = f"{WORK}/keywords_list.txt"
    if not os.path.exists(p):
        urllib.request.urlretrieve(KEYWORDS_URL, p)
    return p


def main():
    import pyarrow.parquet as pq
    kw = fetch()
    pr = pd.read_parquet(f"{RAW}/pull_request.parquet",
                         columns=["id", "agent", "state", "created_at", "closed_at", "merged_at", "repo_id"])
    pc = pd.read_parquet(f"{RAW}/pr_commits.parquet")
    pc[["author", "message"]] = pc[["author", "message"]].fillna("")
    pc["idx"] = pc.groupby("pr_id").cumcount()
    pc = pc.merge(pr[["id", "agent", "repo_id"]].rename(columns={"id": "pr_id", "agent": "pr_agent"}), on="pr_id")
    t = [author_type(a, m, g) for a, m, g in zip(pc.author, pc.message, pc.pr_agent)]
    pc["atype"], pc["agent"] = zip(*t)
    pc["merge"] = pc.message.fillna("").str.match(RX_MERGE)
    pc = pc.drop(columns=["message", "committer"])
    print("commit rows", len(pc), pc.groupby(["atype", "merge"]).size().to_dict(), flush=True)

    files, sat, dele = [], [], []
    want = set(pc.sha[~pc["merge"]])
    seen = set()
    f = pq.ParquetFile(f"{RAW}/pr_commit_details.parquet", buffer_size=1 << 20, pre_buffer=False)
    with Pool(WORKERS, init, (kw,)) as pool:
        for b, rb in enumerate(f.iter_batches(8000, columns=["sha", "filename", "patch"], use_threads=False)):
            if LIMIT and b >= LIMIT:
                break
            jobs = []
            for sha, fn, patch in zip(*[c.to_pylist() for c in rb.columns]):
                if not patch or not fn or sha not in want or hash((sha, fn)) in seen:
                    continue
                if RX_VENDOR.search(fn) or file_style(fn)[0] is None:
                    continue
                seen.add(hash((sha, fn))); jobs.append((sha, fn, patch))
            for sha, fn, lang, add, nb, ss, dd in pool.imap_unordered(scan, jobs, chunksize=200):
                files.append((sha, lang, add, nb))
                sat += [(sha, fn, lang, *s) for s in ss]
                dele += [(sha, d) for d in dd]
            if b % 25 == 0:
                print("batch", b, "files", len(files), "satd", len(sat), flush=True)

    F = pd.DataFrame(files, columns=["sha", "lang", "added", "comments"])
    S = pd.DataFrame(sat, columns=["sha", "file", "lang", "text", "key", "strict", "implicit", "paper"])
    D = pd.DataFrame(dele, columns=["sha", "key"]).drop_duplicates()
    # "moved": the same normalised SATD line is deleted in the same commit
    gone = D.groupby("sha").key.agg(set).to_dict()
    S["moved"] = [any(k in gone.get(s, ()) for k in key.split("|")) for s, key in zip(S.sha, S.key)]
    C = F.groupby("sha").agg(files=("added", "size"), added=("added", "sum"), comments=("comments", "sum"),
                             lang=("lang", lambda x: x.value_counts().index[0])).reset_index()
    new = S[~S.moved]
    for col, sub in {"n_strict_all": S[S.strict], "n_strict": new[new.strict], "n_paper": new[new.paper],
                     "n_paper_all": S[S.paper], "n_implicit": new[new.implicit & ~new.strict]}.items():
        C[col] = C.sha.map(sub.groupby("sha").size()).fillna(0).astype(int)
    # a sha can sit in several PRs: keep the first occurrence for commit-level work
    C = C.merge(pc.drop_duplicates("sha"), on="sha")
    C.to_parquet(f"{WORK}/commits.parquet"); S.to_parquet(f"{WORK}/satd.parquet")
    D.to_parquet(f"{WORK}/deleted.parquet"); pc.to_parquet(f"{WORK}/pr_order.parquet")
    print("commits", len(C), C.atype.value_counts().to_dict(), "satd", len(S), "moved", float(S.moved.mean()))


def selftest():
    here = os.path.dirname(os.path.abspath(__file__))
    init(os.path.join(here, "..", "external", "keywords", "xiao_keywords_list.txt"))
    patch = ("@@ -1,4 +1,9 @@\n ctx\n-// TODO: old thing\n+// TODO: old thing\n+int a = 1; // plain\n"
             "+/* FIXME broken\n+ * second line\n+ */\n+url = \"http://x.y/todo\";\n+// For now, return a dummy\n")
    _, _, lang, add, nb, ss, dd = scan(("s", "a/b.ts", patch))
    assert lang == "JS/TS" and add == 7, (lang, add)
    assert dd == ["todo old thing"], dd
    texts = [s[0] for s in ss]
    assert any("FIXME" in t for t in texts) and any("For now" in t for t in texts), texts
    assert not any("http" in t for t in texts), texts
    _, _, _, _, nb, ss, _ = scan(("s", "x.py", "@@ -0,0 +1,3 @@\n+#!/bin/x\n+a = 1  # hack around bug\n+# fine\n"))
    assert len(ss) == 1 and ss[0][2] and ss[0][4], ss
    assert file_style("a/lock.json")[0] is None and RX_VENDOR.search("x/vendor/y.go")
    assert author_type("Copilot", "", "Copilot") == ("ai", "Copilot")
    assert author_type("bob", "x\nCo-Authored-By: Claude <n>", "Claude_Code") == ("ai", "Claude")
    assert author_type("bob", "x", "Copilot")[0] == "human"
    assert author_type("bob", "x", "OpenAI_Codex")[0] == "ambiguous"
    assert author_type("bob", "x\nCo-authored-by: Copilot <c>", "Copilot")[0] == "ambiguous"
    assert RX_PAPER.search("this doesn't look right") and RX_MERGE.match("Merge branch 'main'")
    print("selftest OK")


if __name__ == "__main__":
    selftest() if "--selftest" in sys.argv else main()
