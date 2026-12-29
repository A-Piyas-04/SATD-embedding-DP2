"""Builds reports/The_Story_So_Far.pdf (plain-language version for the team).
Charts are drawn from the result files; text is in scripts/story/body.html. Needs Google Chrome or Edge."""
import json, math, os, pathlib, re, subprocess, sys
import fitz
ROOT = pathlib.Path(__file__).resolve().parent.parent
os.chdir(ROOT)
M, V, D = [json.load(open(f"data/processed/{f}.json")) for f in ("measures", "validation", "dataset_summary")]
ML = json.load(open("results/ml_results.json"))
INK, MUT, LINE, AI, HU, HL = "#14212b", "#5b6770", "#d6dbde", "#237ee0", "#f0702b", "#ffe45c"
W = 680  # drawing units for the full 170 mm width, so 4 units = 1 mm


def t(x, y, s, size=13, w=400, fill=INK, a="start"):
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{w}" fill="{fill}" text-anchor="{a}">{s}</text>'


def bar(x, y, w, h, c):
    r = min(4, w / 2)
    return f'<path d="M{x},{y}h{w - r:.1f}q{r},0 {r},{r}v{h - 2 * r}q0,{r} {-r},{r}h{-(w - r):.1f}z" fill="{c}"/>'


def line(x1, y1, x2, y2, c=LINE, w=1, d=""):
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{c}" stroke-width="{w}" stroke-dasharray="{d}"/>'


dot = lambda x, y, c, r=6: f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{c}" stroke="#fff" stroke-width="2"/>'
svg = lambda h, *p: f'<svg viewBox="0 0 {W} {h}">{"".join(p)}</svg>'


def denom():
    P = {"ai": dict(commits=34128, comments=84131, files=153670, n=820), "hu": dict(commits=46847, comments=124204, files=519497, n=1991)}
    o = []
    for i, u in enumerate(["commits", "comments", "files"]):
        x = i * 236
        v = {k: 100 * P[k]["n"] / P[k][u] for k in P}
        mx = max(v.values()); win = max(v, key=v.get)
        o += [t(x, 14, f"Per 100 {u}", 14, 700)]
        for j, (k, nm, c) in enumerate((("hu", "Human", HU), ("ai", "AI", AI))):
            y = 28 + j * 30
            o += [t(x, y + 15, nm, 13), bar(x + 50, y, 100 * v[k] / mx, 21, c), t(x + 56 + 100 * v[k] / mx, y + 15, f"{v[k]:.2f}", 13, 700 if k == win else 400)]
        o += [t(x, 108, "Humans have more" if win == "hu" else "AI has more", 13, 700, "#b84a0e" if win == "hu" else "#1a67bb")]
    return svg(114, *o)


def funnel():
    s = M["sample"]["commits"]; end = s["ai"] + s["human"]
    rows = [(220883, "commit entries in the pull requests"), (140888, "different commits that touch real code, with no merges"),
            (89533, "where we can tell who the author is"), (end, "that add between 1 and 10,000 lines: our dataset")]
    o = []
    for i, (n, l) in enumerate(rows):
        w = 330 * n / rows[0][0]; y = i * 36
        o += [bar(0, y, w, 26, INK if i == 3 else "#aab4bb"), t(w + 10, y + 18, f'<tspan font-weight="700">{n:,}</tspan>  {l}', 13)]
    return svg(138, *o)


def flip():
    a, b = M["M1_odds_ratio"]["strict"], M["M1_odds_ratio"]["implicit"]; o = []
    for i, (m, h, sub) in enumerate(((a, "Explicit: the famous words", "TODO, FIXME, hack, workaround"), (b, "Implicit: the quiet words", "“for now”, “in a real implementation”"))):
        x = i * 350; o += [t(x, 15, h, 16, 700), t(x, 33, sub, 12, 400, MUT)]
        for j, (nm, v, c) in enumerate((("Human", m["human_pct"] * 10, HU), ("AI", m["ai_pct"] * 10, AI))):
            y = 46 + j * 40; w = 215 * v / 28
            o += [t(x, y + 20, nm, 14), bar(x + 54, y, w, 30, c), t(x + 62 + w, y + 21, f"{v:.1f}", 17, 700)]
    return svg(120, *o)


lx = lambda v, x0, x1, lo=.33, hi=6.5: x0 + (x1 - x0) * (math.log(v) - math.log(lo)) / (math.log(hi) - math.log(lo))


def ruler():
    X = lambda v: lx(v, 40, 640, .25, 4); o = [line(40, 52, 640, 52, INK, 2)]
    for v, l in ((.25, "0.25"), (.5, "0.5"), (1, "1"), (2, "2"), (4, "4")):
        o += [line(X(v), 45, X(v), 59, INK, 2), t(X(v), 78, l, 14, 700, INK, "middle")]
    o += [t(X(1), 30, "same odds", 13, 700, INK, "middle"), t(X(.5), 30, "AI has half the odds", 13, 700, "#1a67bb", "middle"), t(X(2), 30, "AI has twice the odds", 13, 700, "#1a67bb", "middle"),
          t(40, 100, "◀  AI does it less", 12.5, 400, MUT), t(640, 100, "AI does it more  ▶", 12.5, 400, MUT, "end")]
    return svg(106, *o)


def checks():
    L, Q, C, K = M["M3_logit"], M["M1_odds_ratio"], M["M1c_within_pr"], V["dedup"]
    rows = []
    for k, h in (("strict", "Explicit debt"), ("implicit", "Implicit debt")):
        rows += [(h,), ("Same size, language, position", L[k]["size_lang_pos"]["ratio"], L[k]["size_lang_pos"]["ci"]),
                 ("Same project", Q[k]["mh_within_repo_or"], Q[k]["mh_ci"]), ("Same pull request", C[k]["or"], C[k]["ci"]), ("Repeats counted once", K[k]["or"], K[k]["ci"])]
    e = K["explicit_or_implicit"]; rows += [("Both together",), ("Repeats counted once", e["or"], e["ci"])]
    X = lambda v: lx(v, 215, 590); y = 24; o = []; H = 18.5 * len(rows) + 14
    o += [line(X(1), 24, X(1), H + 14, INK, 1.5), t(X(1) - 10, 12, "AI less", 12, 700, MUT, "end"), t(X(1), 12, "1", 12, 700, INK, "middle"), t(X(1) + 10, 12, "AI more", 12, 700, MUT)]
    for r in rows:
        y += 18.5
        if len(r) == 1: o.append(t(0, y, r[0], 13.5, 700)); continue
        o += [t(12, y, r[0], 12.5), line(X(r[2][0]), y - 4, X(r[2][1]), y - 4, AI, 3), dot(X(r[1]), y - 4, AI, 5.5), t(680, y, f"{r[1] - 1e-9:.2f}", 13, 700, INK, "end")]
    return svg(H + 18, *o)


def waffle():
    P = D["paper_list_finds_all_pct"]; o = []
    for i, (k, nm, c) in enumerate((("human", "Human debt comments", HU), ("ai", "AI debt comments", AI))):
        x = i * 350; n = round(P[k]); o += [t(x, 15, nm, 14, 700)]
        for j in range(100):
            cx, cy = x + (j % 20) * 15.2, 28 + (j // 20) * 15.2
            o.append(f'<rect x="{cx:.1f}" y="{cy:.1f}" width="12.6" height="12.6" rx="1.5" fill="{c if j < n else "#fff"}" stroke="{c if j < n else "#9aa6ad"}" stroke-width="1"/>')
        o += [t(x, 126, f'<tspan font-weight="700" font-size="17">{n}</tspan> caught by the standard list, <tspan font-weight="700" font-size="17">{100 - n}</tspan> missed', 13)]
    return svg(134, *o)


def surv():
    K = M["M4_repayment"]["km_survival"]; X = lambda c: 34 + 24 * c; Y = lambda v: 14 + 140 * (1 - v); o = []
    for v in (0, .5, 1): o += [line(34, Y(v), X(20), Y(v)), t(26, Y(v) + 4, f"{100 * v:.0f}", 12, 400, MUT, "end")]
    for c in (0, 1, 2, 3, 5, 10, 15, 20): o.append(t(X(c), 172, c, 12, 400, MUT, "middle"))
    for k, c, nm, dy in (("human", HU, "written by people", 0), ("ai", AI, "written by AI", 0)):
        p = [(0, 1.0)] + [(int(a), b) for a, b in K[k].items()]
        o += [f'<polyline points="{" ".join(f"{X(a):.1f},{Y(b):.1f}" for a, b in p)}" fill="none" stroke="{c}" stroke-width="3" stroke-linejoin="round"/>', *[dot(X(a), Y(b), c, 5) for a, b in p],
              t(X(20) + 14, Y(p[-1][1]) + 5, f'<tspan font-weight="700" font-size="17">{100 * p[-1][1]:.0f}</tspan> {nm}', 13)]
    return svg(196, *o, t(X(10), 191, "more commits in the same pull request", 12, 400, MUT, "middle"))


def leak():
    N = {"code_comments": "Code comments", "issues": "Issues", "commit-messages": "Commit messages", "pull-requests": "Pull requests"}
    X = lambda v: 150 + 500 * (v - .4) / .6; o = [t(X(.681), 16, "Strict way", 13, 700, INK, "middle"), t(X(.956), 16, "Usual way", 13, 700, INK, "middle")]
    for i, k in enumerate(N):
        r = ML["A"][k]["type"]["svm"]; a, b = r["grouped_originals"][0], r["random_all"][0]; y = 42 + i * 32
        o += [t(0, y + 5, N[k], 13), line(X(a), y, X(b), y, LINE, 5), dot(X(a), y, INK, 8), f'<circle cx="{X(b):.1f}" cy="{y}" r="7" fill="#fff" stroke="{INK}" stroke-width="2.5"/>',
              t(X(a) - 14, y + 5, f"{a:.2f}", 15, 700, INK, "end"), t(X(b) + 14, y + 5, f"{b:.2f}", 15, 400)]
    return svg(154, *o)


def detect():
    r = ML["B_ident"]["svm_ai"]; o = []
    for i, (l, v) in enumerate((("With a famous word", r["recall_with_marker"]), ("Without one", r["recall_without_marker"]))):
        y = i * 42; o += [t(0, y + 21, l, 13.5), f'<rect x="150" y="{y}" width="440" height="31" rx="4" fill="#e9edf0"/>', bar(150, y, 440 * v, 31, AI), t(602, y + 22, f"{100 * v:.0f}%", 18, 700)]
    return svg(76, *o)


def agents():
    A = M["raw_by_agent"]; o = []
    for i, k in enumerate(sorted(A, key=lambda k: -A[k]["pct_implicit"])):
        v = 10 * A[k]["pct_implicit"]; y = i * 28
        o += [t(0, y + 16, k, 13.5, 700 if k == "Human" else 400), bar(70, y, 480 * v / 48, 21, HU if k == "Human" else AI), t(78 + 480 * v / 48, y + 16, f"{v:.1f}", 15, 700)]
    return svg(166, *o)


def copies():
    import pandas as pd
    d = pd.read_csv("external/sutoyo/code_comments.csv", sep=";", on_bad_lines="skip").dropna(subset=["text", "classification"])
    n = d.assign(o=d.status.eq("ori")).groupby(["classification", "o"]).size().unstack(fill_value=0)
    o = [f'<rect x="170" y="0" width="13" height="13" rx="2" fill="{INK}"/>', t(189, 11, "real comments", 12.5), f'<rect x="300" y="0" width="13" height="13" rx="2" fill="#b3bdc4"/>', t(319, 11, "machine-made copies", 12.5)]
    for i, (k, l) in enumerate((("code/design_debt", "Code and design debt"), ("requirement_debt", "Requirement debt"), ("test_debt", "Test debt"), ("documentation_debt", "Documentation debt"))):
        a, c = n.loc[k, True], n.loc[k, False]; y = 26 + i * 30; w = 380 * a / 2750; z = 380 * c / 2750
        o += [t(0, y + 16, l, 13), f'<rect x="170" y="{y}" width="{w:.1f}" height="22" fill="{INK}"/>', bar(172 + w, y, z, 22, "#b3bdc4") if c else "",
              t(182 + w + z, y + 16, f'<tspan font-weight="700">{a:,}</tspan> real' + (f", {c:,} copies" if c else ", no copies"), 13)]
    return svg(142, *o)


exec(open("scripts/story/pages.py", encoding="utf-8").read())
toc = "".join(f'<li><b>{n}</b><a href="#c{i}">{h}</a><span class="e" style="text-align:right">{e}</span><span>{pg}</span></li>' for i, n, h, e, pg in TOC)
body = "\n".join(PAGES).replace("{{toc}}", toc)
for f in (denom, funnel, flip, agents, ruler, checks, waffle, surv, copies, leak, detect):
    assert body.count("{{%s}}" % f.__name__) == 1, f.__name__
    body = body.replace("{{%s}}" % f.__name__, f())
body = re.sub(r"\{\{p:(\w+)\}\}", lambda m: str(MARK[m[1]]), body)
assert "{{" not in body
exe = next(p for p in (r"C:\Program Files\Google\Chrome\Application\chrome.exe", r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe") if os.path.exists(p))
tmp, pdf = ROOT / ".cache/story.html", ROOT / "reports/The_Story_So_Far.pdf"
css = open("scripts/story/style.css", encoding="utf-8").read()
tmp.write_text(f'<!doctype html><html lang="en"><meta charset="utf-8"><title>The debt that never says TODO</title><style>{css}</style><body>{body}</body></html>', encoding="utf-8")
subprocess.run([exe, "--headless=new", "--disable-gpu", f"--user-data-dir={ROOT / '.cache/chrome'}", "--no-pdf-header-footer", f"--print-to-pdf={pdf}", tmp.as_uri()], check=True, capture_output=True, timeout=120)
d = fitz.open(pdf)
# how far down each page the content reaches (footer excluded), in % of the usable height
fill = [round(100 * (max(b[3] for b in p.get_text("blocks") if b[3] < 790) - 54) / 734) for p in d]
print(len(d), "pages for", len(PAGES), "sections; fill %", fill)
flat = lambda s: re.sub(r"\W+", "", re.sub("<.*?>", "", s))
if len(d) != len(PAGES):
    for k, p in enumerate(d): print(k + 1, p.get_text()[:60].replace("\n", " | "))
    sys.exit("A section does not fit on its page")
for i, n, h, e, pg in TOC: assert flat(h) in flat(d[pg - 1].get_text()), (h, pg)
