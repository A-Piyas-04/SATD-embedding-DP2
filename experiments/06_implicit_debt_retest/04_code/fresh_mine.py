"""Mine 2026 (and 2020-06..2021-12) commits by git clone and count SATD. See fresh2026/PROTOCOL.md.
  python -I fresh_mine.py --selftest | python fresh_mine.py [minutes]
No author name or e-mail is written to disk; code in the clones is never executed.
"""
import csv, gzip, json, os, random, re, shutil, subprocess, sys, tempfile, time
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fresh_lib as L

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "03_data", "fresh2026")
TMP = os.environ.get("CLONES", "/home/claude/clones")
FRAME = "/home/claude/a-piyas-04/satd-embedding-dp2/experiments/05_ai_agent_satd/data/processed/satd_ai_vs_human.csv"
CAP, CAP_OLD, MIN_GROUP, MIN_OLD, MAX_ADDED = 400, 400, 5, 20, 10_000
ENV = dict(os.environ, GIT_LFS_SKIP_SMUDGE="1", GIT_TERMINAL_PROMPT="0")
L.init(os.path.join(OUT, "xiao_keywords_list.txt"))

# ---------------------------------------------------------------- authorship
IDENT = [(a, re.compile(p, re.I)) for a, p in [
    ("Claude", r"noreply@anthropic|^claude\[bot\]|\+claude(\[bot\])?@users|^claude[ -]+(code|opus|sonnet|haiku|fable|agent|ai\b|bot|\(|\d)"
               r"|^claude\s*<[^>]*(anthropic|claude|noreply)|^(opus|sonnet|haiku|fable) \d"),
    ("Cursor", r"cursoragent|^cursor( agent| ai|\[bot\]|\s*<)|\+cursor\[bot\]@"),
    ("Copilot", r"^(github )?copilot\b|\+copilot(\[bot\])?@users|copilot-swe-agent"),
    ("Devin", r"devin-ai-integration|^devin ai\b|^devin\s*<[^>]*(devin\.ai|cognition)|@devin\.ai"),
    ("Jules", r"google-labs-jules|jules\.google"),
    ("Gemini", r"^gemini[- ](cli|code|pro|flash|bot|ai|\d)|^gemini\s*<[^>]*(google|gemini|noreply)|gemini-code-assist|gemini-cli"),
    ("Codex", r"^(openai )?codex\b|chatgpt-codex|(noreply|codex)@openai\.com|^(openai )?gpt-?\d"),
    ("Other", r"\baider\b|opencode|openhands|ampcode|^amp\s*<|windsurf|factory-droid|\bkiro\b|^qwen|^glm[- ]\d|^kimi\b"
              r"|^minimax|roo ?code|kilo ?code|^grok\b|^deepseek|@warp\.dev"),
]]
RX_REVIEW = re.compile(r"gemini-code-assist|copilot autofix|copilot-pull-request-review|coderabbit", re.I)
RX_TRAILER = re.compile(r"^\W*(co-authored-by|assisted[- ]by|generated[- ]by|co-developed-by):\s*(.+)$", re.I | re.M)
FOOT = [(a, re.compile(p, re.I | re.M)) for a, p in [
    ("Claude", r"generated (with|by) \[?claude|^\W*claude-session:|claude\.ai/code/session"),
    ("Codex", r"generated (with|by) \[?(openai )?codex|chatgpt\.com/codex"),
    ("Cursor", r"(made|generated) (with|by) \[?cursor\b"), ("Devin", r"app\.devin\.ai/sessions"),
    ("Jules", r"jules\.google\.com/task"), ("Copilot", r"generated (with|by) \[?(github )?copilot"),
    ("Gemini", r"generated (with|by) \[?gemini"),
    ("Other", r"^amp-thread-id:|generated (with|by) \[?(opencode|amp\b|aider|openhands)"),
]]
# a "Co-authored-by: <person>" line must be judged by ident() only, hence the lookbehind
WITH = (r"(?:(?<![-\w])(?:authored|drafted|written|generated|made|coded|assisted)[- ](?:with|by|via|using)|\bco-?authored with)"
        r":?\s[^\n.]{0,50}?")
FOOT += [(a, re.compile(p, re.I | re.M)) for a, p in [      # amendment 1, see PROTOCOL.md
    ("Claude", WITH + r"\bclaude\b"), ("Codex", WITH + r"\bcodex\b"), ("Copilot", WITH + r"\bcopilot\b|^copilot-session:"),
    ("Cursor", r"^\W*made[- ]with:? \[?cursor\b"), ("Gemini", WITH + r"\bgemini\b"),
    ("Other", WITH + r"\bAI[- ](?:assistant|agent|assistance|tool)")]]
RX_BOT = re.compile(r"\[bot\]|[-_ ]bot\b|\bbot[-_ @]|github-actions|web-flow|dependabot|renovate|mergebot|[-_]robot\b"
                    r"|copybara|autoroll|weblate|greenkeeper|snyk|semantic-release|pre-commit-ci|crowdin|transifex", re.I)


def ident(s):
    return next((a for a, rx in IDENT if rx.search(s)), None)


def classify(name, email, msg):
    """-> (ai|bot|other, agent, evidence)"""
    who = f"{name.strip()} <{email.strip()}>"
    a = ident(who)
    if a:
        return "ai", a, "agent_author"
    weak = None
    for m in RX_TRAILER.finditer(msg):
        a = ident(m.group(2).strip().lstrip("[@"))
        if a and RX_REVIEW.search(m.group(2)):
            weak = weak or a
        elif a:
            return "ai", a, "coauthor_trailer" if m.group(1).lower() == "co-authored-by" else "assisted_by_trailer"
    for a, rx in FOOT:
        if rx.search(msg):
            return "ai", a, "message_footer"
    if RX_BOT.search(who):
        return "bot", None, None
    return ("ai", weak, "review_bot_trailer") if weak else ("other", None, None)


# ---------------------------------------------------------------- scanning
def redact(t):
    t = re.sub(r"[\w.+-]+@[\w-]+\.[\w.-]+", "<email>", t)
    t = re.sub(r"(?i)(@author|\bauthors?:|copyright)[^\n]*", r"\1 <name>", t)
    return re.sub(r"\b(TODO|FIXME|XXX|HACK|NOTE)(\s*)\(@?[A-Za-z][\w .-]*\)", r"\1\2(<name>)", t)


def scan_all(job):
    """L.scan plus every comment block and every deleted comment line (same control flow as L.scan)."""
    sha, fname, patch = job
    style, _ = L.file_style(fname)
    blocks, cur, deleted = [], [], []
    bn = bo = False
    for line in patch.split("\n"):
        tag, body = line[:1], line[1:]
        if line.startswith("@@"):
            bn = bo = False
            if cur:
                blocks.append(cur); cur = []
            continue
        if tag == "-":
            c, bo = L.comment_of(body, style, bo)
            if c:
                deleted.append(L.norm(c))
            continue
        c, bn = L.comment_of(body, style, bn)
        if tag == "+":
            if c:
                cur.append(c)
                continue
        else:
            _, bo = L.comment_of(body, style, bo)
        if cur:
            blocks.append(cur); cur = []
    if cur:
        blocks.append(cur)
    return blocks, deleted


def commit_rows(sha, files):
    """files: [(name, patch)] -> dict of counts, satd rows, unmatched rows; None if excluded."""
    langs, added, comments, satd, gone, plain, gone_all = Counter(), 0, 0, [], set(), [], set()
    for fn, patch in files:
        _, _, lang, add, nb, ss, dd = L.scan((sha, fn, patch))
        langs[lang] += 1; added += add; comments += nb; gone |= set(dd)
        satd += [(fn, lang, *s) for s in ss]
        bl, da = scan_all((sha, fn, patch))
        assert len(bl) == nb
        gone_all |= {d for d in da if len(d.split()) >= 3}
        plain += [(fn, lang, b) for b in bl]
    if not files or added == 0:
        return None
    if added > MAX_ADDED:
        return "bulk"
    keep, moved = [], 0
    for fn, lang, text, key, s, i, p in satd:
        if any(k in gone for k in key.split("|")):
            moved += s or i
        elif s or i:
            keep.append((fn, lang, "explicit" if s else "implicit", redact(text)))
    un = []
    for fn, lang, b in plain:
        t = "\n".join(b)
        if len(re.findall(r"[A-Za-z]\w*", t)) < 4 or L.RX_STRICT.search(t) or L.RX_IMPLICIT.search(t):
            continue
        if any(L.norm(x) in gone_all for x in b):
            continue
        un.append((fn, lang, redact(t)[:600], bool(L.RX_PAPER.search(t))))
    k = Counter(x[2] for x in keep)
    return {"lang": langs.most_common(1)[0][0], "files": len(files), "added": added, "comments": comments,
            "n_strict": k["explicit"], "n_implicit": k["implicit"], "moved": moved, "satd": keep, "un": un}


PATHS = [f":(icase)*.{e}" for e in sorted(L.C_EXT | L.HASH_EXT)] + [":(icase)*dockerfile*", ":(icase)*makefile*"]


def stream(gd, shas, deadline):
    """Yield (sha, [(file, patch)] or 'bulk') from git diff-tree, one commit at a time."""
    with tempfile.TemporaryFile() as f:
        f.write(("\n".join(shas) + "\n").encode()); f.seek(0)
        p = subprocess.Popen(["git", "-C", gd, "-c", "core.quotePath=false", "-c", "diff.renameLimit=400", "diff-tree",
                              "--stdin", "-r", "-p", "-M", "--unified=3", "--no-ext-diff", "--no-textconv", "--no-color", "--", *PATHS],
                             stdin=f, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=ENV)
    sha, files, name, old, buf, plus, bulk = None, [], None, None, None, 0, False

    def close():
        if name and buf and not bulk:
            files.append((name, "\n".join(buf)))
    try:
        for raw in p.stdout:
            if time.time() > deadline:
                raise TimeoutError("diff")
            line = raw.decode("utf-8", "replace").rstrip("\n")
            if len(line) == 40 and re.fullmatch(r"[0-9a-f]{40}", line):
                close()
                if sha:
                    yield sha, "bulk" if bulk else files
                sha, files, name, old, buf, plus, bulk = line, [], None, None, None, 0, False
            elif line.startswith("diff --git "):
                close(); name = old = buf = None
            elif buf is None:
                if line.startswith("--- "):
                    old = line[4:].rstrip("\t").strip('"')[2:]
                elif line.startswith("+++ "):
                    n = line[4:].rstrip("\t").strip('"')
                    name = old if n == "/dev/null" else n[2:]
                    if L.RX_VENDOR.search(name) or L.file_style(name)[0] is None:
                        name = None
                elif line.startswith("@@"):
                    buf = [line] if name else []
            elif name and not bulk:
                buf.append(line)
                if line[:1] == "+" and line[1:].strip():
                    plus += 1
                    if plus > MAX_ADDED:
                        bulk, files = True, []
        close()
        if sha:
            yield sha, "bulk" if bulk else files
    finally:
        p.kill(); p.wait(); p.stdout.close()


# ---------------------------------------------------------------- git
def git(args, t, cwd=None):
    r = subprocess.run(["git", *args], capture_output=True, timeout=t, env=ENV, cwd=cwd, start_new_session=True)
    if r.returncode:
        raise RuntimeError(r.stderr.decode("utf-8", "replace")[-160:].replace("\n", " "))
    return r.stdout.decode("utf-8", "replace")


def fetch(url, sha, since, d, t):
    git(["init", "-q", "--bare", d], 20)
    git(["-C", d, "fetch", "-q", "--no-tags", f"--shallow-since={since}", url, sha], t)
    p = os.path.join(d, "shallow")
    return set(open(p).read().split()) if os.path.exists(p) else set()


def metadata(gd, tip, since, until=None):
    a = ["-C", gd, "log", "--no-merges", f"--since={since}", "--format=%H%x1f%cI%x1f%an%x1f%ae%x1f%B%x00"]
    out = {}
    for rec in git(a + ([f"--until={until}"] if until else []) + [tip], 90).split("\0"):
        q = rec.lstrip("\n").split("\x1f", 4)
        if len(q) == 5 and not L.RX_MERGE.match(q[4]):
            out[q[0]] = (q[1][:10], *classify(q[2], q[3], q[4]))
    return out


def pick(repo, group, shas, cap):
    return random.Random(f"2026|{repo}|{group}").sample(sorted(shas), min(cap, len(shas)))


def do_repo(repo, d, log):
    url = f"https://github.com/{repo}"
    m = os.path.join(d, "m")
    git(["clone", "-q", "--bare", "--single-branch", "--filter=tree:0", url, m], 100)
    tip = git(["-C", m, "rev-parse", "HEAD"], 10).strip()
    M = metadata(m, tip, "2026-01-01T00:00:00Z")
    ai, un = [[s for s, v in M.items() if v[1] == t] for t in ("ai", "other")]
    log.update(n_ai=len(ai), n_undisclosed=len(un), n_bot=len(M) - len(ai) - len(un))
    if min(len(ai), len(un)) < MIN_GROUP:
        return "ineligible", [], []
    old_tip = git(["-C", m, "rev-list", "-1", "--before=2022-01-01T00:00:00Z", tip], 30).strip()
    O = metadata(m, old_tip, "2020-06-01T00:00:00Z", "2022-01-01T00:00:00Z") if old_tip else {}
    old = [s for s, v in O.items() if v[1] == "other"]
    log["n_pre2022"] = len(old)
    shutil.rmtree(m)
    commits, sat, unm = [], [], []
    todo = [("new", tip, "2026-01-01", {"ai": pick(repo, "ai", ai, CAP), "undisclosed": pick(repo, "un", un, CAP)}, M, 150)]
    if len(old) >= MIN_OLD:
        todo.append(("old", old_tip, "2020-06-01", {"human_pre2022": pick(repo, "old", old, CAP_OLD)}, O, 100))
    for tag, t, since, groups, meta, to in todo:
        g = os.path.join(d, tag)
        try:
            edge = fetch(url, t, since, g, to)
            who = {s: k for k, v in groups.items() for s in v if s not in edge}
            for sha, files in stream(g, list(who), time.time() + 150):
                x = "bulk" if files == "bulk" else commit_rows(sha, files)
                if x is None or x == "bulk":
                    k = "bulk" if x else "no_code"
                    log[k] = log.get(k, 0) + 1
                    continue
                date, _, agent, ev = meta[sha]
                base = f"https://github.com/{repo}/commit/{sha}"
                commits.append([repo, sha, date, who[sha], agent or "", ev or "", x["lang"], x["added"], x["files"], x["comments"], x["n_strict"], x["n_implicit"], x["moved"]])
                for fn, lang, kind, text in x["satd"]:
                    sat.append([repo, sha, fn, lang, who[sha], agent or "", kind, text, base])
                for fn, lang, text, p in x["un"]:
                    unm.append([repo, sha, fn, lang, who[sha], agent or "", "unmatched", text, base, p])
        except Exception as e:                    # keep whatever is complete; 'new' failing drops the repo
            if tag == "new":
                raise
            log["old_error"] = f"{type(e).__name__} {str(e)[:120]}"
            commits = [c for c in commits if c[3] != "human_pre2022"]
            sat = [c for c in sat if c[4] != "human_pre2022"]
            unm = [c for c in unm if c[4] != "human_pre2022"]
        shutil.rmtree(g, ignore_errors=True)
    return "ok", commits, (sat, unm)


def frame():
    stars = {}
    for r in csv.DictReader(open(FRAME, encoding="utf-8-sig")):
        stars[r["repo"]] = max(stars.get(r["repo"], 0), float(r["stars"] or 0))
    rs = sorted(k for k, v in stars.items() if v >= 500)
    random.Random(2026).shuffle(rs)
    return rs


def main(minutes):
    parts = os.path.join(TMP, "parts"); os.makedirs(parts, exist_ok=True)
    logp = os.path.join(OUT, "repo_log.jsonl")
    done = {json.loads(l)["repo"] for l in open(logp)} if os.path.exists(logp) else set()
    end, seen, tot = time.time() + minutes * 60, set(), Counter()
    for i, repo in enumerate(frame()):
        if repo in done:
            continue
        if time.time() > end:
            break
        t0, log = time.time(), {"i": i, "repo": repo}
        d = tempfile.mkdtemp(dir=TMP, prefix="c_")
        try:
            log["status"], C, extra = do_repo(repo, d, log)
            if C:
                C = [c for c in C if c[1] not in seen]
                seen |= {c[1] for c in C}
                with gzip.open(os.path.join(parts, f"{i:04d}.json.gz"), "wt") as f:
                    json.dump({"commits": C, "satd": extra[0], "un": extra[1]}, f)
                k = Counter(c[3] for c in C); tot += k; log["kept"] = dict(k)
        except subprocess.TimeoutExpired:
            log["status"] = "timeout"
        except Exception as e:
            log["status"], log["error"] = "error", f"{type(e).__name__} {str(e)[:160]}"
            if "429" in str(e):
                time.sleep(60)
        finally:
            shutil.rmtree(d, ignore_errors=True)
        log["sec"] = round(time.time() - t0, 1)
        open(logp, "a").write(json.dumps(log) + "\n")
        print(i, repo, log["status"], log.get("kept"), log["sec"], "TOTAL", sum(1 for _ in os.listdir(parts)), dict(tot), log.get("error", ""), flush=True)
        time.sleep(0.3)
    print("FINISHED", dict(tot))


def selftest():
    c = classify
    assert c("Ann", "a@b.c", "x\n\nCo-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>") == ("ai", "Claude", "coauthor_trailer")
    assert c("Ann", "a@b.c", "x\n\nCo-authored-by: Toni Devine <t@x.y>")[0] == "other"
    assert c("Claude Dupont", "cd@x.fr", "x")[0] == "other" and c("Jules Verne", "jv@x.fr", "x")[0] == "other"
    assert c("copilot-swe-agent[bot]", "1+Copilot@users.noreply.github.com", "x") == ("ai", "Copilot", "agent_author")
    assert c("devin-ai-integration[bot]", "1+devin-ai-integration[bot]@users.noreply.github.com", "x")[1] == "Devin"
    assert c("dependabot[bot]", "x@y", "bump")[0] == "bot" and c("Bob Talbot", "b@t.com", "x")[0] == "other"
    assert c("Ann", "a@b.c", "x\nCo-authored-by: gemini-code-assist[bot] <1+gemini-code-assist[bot]@users.noreply.github.com>")[2] == "review_bot_trailer"
    assert c("Ann", "a@b.c", "Improve claude support and cursor position")[0] == "other"
    assert c("Ann", "a@b.c", "x\n\n🤖 Generated with [Claude Code](https://claude.com)")[2] == "message_footer"
    for t, a in (("Authored with an AI assistant (Claude Code).", "Claude"), ("Made-with: Cursor", "Cursor"), ("Copilot-Session: 1a", "Copilot"),
                 ("authored with codex", "Codex"), ("Co-authored-by: Claude Dupont <c@x.fr>", None), ("Co-authored with Claude", "Claude"), ("Authored with the assistance of an AI agent.", "Other"), ("Add cursor made with SQL", None)):
        assert c("Ann", "a@b.c", "x\n\n" + t)[1] == a, t
    assert redact("TODO(bob): x a@b.com") == "TODO(<name>): x <email>" and "(#12)" in redact("TODO(#12)")
    d = tempfile.mkdtemp()
    r = lambda *a: subprocess.run(["git", "-C", d, "-c", "user.name=t", "-c", "user.email=t@t", *a], check=True, capture_output=True)
    w = lambda n, s: (os.makedirs(os.path.dirname(os.path.join(d, n)) or d, exist_ok=True), open(os.path.join(d, n), "w").write(s))
    r("init", "-q")
    w("a.ts", "// TODO: old\nlet a;\n"); r("add", "."); r("commit", "-qm", "root")
    w("a.ts", "let a;\nfoo();\n// TODO: old\n// FIXME new one\nlet q = 'http://x/todo';\n\n// For now, return a dummy value\nx();\n// This computes the running mean value\ny();\n")
    w("vendor/z.ts", "// TODO vendored\n"); w("n é.py", "x = 1  # in a real implementation we call the API\n-- 1\n"); w("r.md", "TODO")
    r("add", "."); r("commit", "-qm", "two")
    w("big.py", "x = 1\n" * 10001); r("add", "."); r("commit", "-qm", "big")
    w("a.ts", "let a;\n"); r("add", "."); r("commit", "-qm", "del")
    shas = git(["-C", d, "log", "--format=%H", "--reverse"], 9).split()
    got = dict(stream(os.path.join(d, ".git"), shas, time.time() + 20))
    assert shas[0] not in got or got[shas[0]] == [], got.get(shas[0])      # root / boundary commit gives no diff
    assert got[shas[2]] == "bulk" and commit_rows("s", got[shas[3]]) is None
    x = commit_rows("s", got[shas[1]])
    assert (x["files"], x["n_strict"], x["n_implicit"]) == (2, 0, 2) and x["moved"] == 1, x
    print({k: v for k, v in x.items()})
    # git-based patch must give the same scan result as the original parser on the same text
    for fn, p in got[shas[1]]:
        assert L.scan(("s", fn, p))[4] == len(scan_all(("s", fn, p))[0])
    shutil.rmtree(d); print("selftest OK")


if __name__ == "__main__":
    selftest() if "--selftest" in sys.argv else main(float(sys.argv[1]) if len(sys.argv) > 1 else 55)
