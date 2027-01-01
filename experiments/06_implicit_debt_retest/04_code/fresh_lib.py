"""Verbatim copy of 01_mine_aidev.py (experiments/05_ai_agent_satd/scripts), section "files" to end of scan().
Generated with sed, not retyped; lexicons, comment parser and file filters are unchanged."""
import re

RX_MERGE = re.compile(r"^\s*merge (branch|remote|pull|main|master|upstream|commit|tag)\b", re.I)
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


