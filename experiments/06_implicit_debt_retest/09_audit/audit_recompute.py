"""Independent recomputation for the audit. Read-only on the project; prints everything.
Run from anywhere:  OMP_NUM_THREADS=1 python3 audit_recompute.py"""
import os, re, sys, json, glob
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import fisher_exact, rankdata
ROOT = Path(__file__).resolve().parents[1]; B = ROOT / "03_data/blind_labels"; F = ROOT / "03_data/fresh2026"
norm = lambda s: re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip()
AUTH = ["ai", "undisclosed", "human_pre2022"]; NB = 4000

# ---------- Q2 ----------
print("== Q2 missed share")
K = pd.read_csv(B / "KEY_both_rounds_do_not_show_raters.csv").merge(pd.read_csv(B / "labels_both_rounds.csv").drop(columns="round"), on="id", validate="1:1")
T = json.load(open(F / "unmatched_totals.json"))["groups"]
M = pd.read_csv(F / "satd_comments.csv"); U = pd.read_csv(F / "unmatched_comments_sample.csv")
# stratum population sizes, rebuilt from frame totals (not from the stored per-row weights)
share = {"A_top2": .02, "B_2to10": .08, "C_rest": .90}
def pop(a, src, st, k):
    if src != "unmatched": return int(((M.author_type == a) & (M.kind == src)).sum())
    w = k[(k.source == "unmatched")].drop_duplicates("stratum").set_index("stratum")
    tot = sum(k[(k.source == "unmatched") & (k.stratum == s)].weight.sum() for s in share)
    assert abs(tot - T[a]["total_blocks"]) < 1, (a, tot)
    return k[(k.source == "unmatched") & (k.stratum == st)].weight.sum()
for t in ("text",):
    mult = pd.concat([M[["author_type", t]], U[["author_type", t]]]).assign(n=lambda d: d[t].map(norm)).groupby(["author_type", "n"]).size()
K["mult"] = [mult.get((a, norm(t)), 1) for a, t in zip(K.author_type, K.text)]
K["azure"] = K.repo.str.startswith("Azure/")

def estimate(k, a, label="final", mode="base", boot=True, seed=1):
    k = k[k.author_type == a].copy(); y = k[label].eq("YES").astype(float)
    if mode == "drop_azure": y = y * ~k.azure                       # domain estimator: Azure debt removed from every total
    if mode == "per_unique_comment": y = y / k["mult"]              # a comment repeated m times counts once
    k["y"] = y
    N = {g: pop(a, g[0], g[1], k) for g, _ in k.groupby(["source", "stratum"])}
    rc, repos = pd.factorize(k.repo); rng = np.random.default_rng(seed)
    def share_(m):
        tot = {}
        for g, idx in groups.items():
            d = m[idx].sum(); p = (m[idx] * yy[idx]).sum() / d if d else 0.0
            tot[g[0]] = tot.get(g[0], 0) + N[g] * p
        s = sum(tot.values()); return tot.get("unmatched", 0) / s if s else np.nan
    groups = {g: np.asarray(v) for g, v in k.reset_index(drop=True).groupby(["source", "stratum"]).indices.items()}
    yy = k.y.values; point = share_(np.ones(len(k)))
    if not boot: return point
    bs = [share_(np.bincount(rng.integers(0, len(repos), len(repos)), minlength=len(repos))[rc].astype(float)) for _ in range(NB)]
    return tuple(round(float(x), 3) for x in (point, *np.nanpercentile(bs, [2.5, 97.5])))

R = json.load(open(ROOT / "05_results/q2_missed_debt.json"))["final"]
for a in AUTH:
    print(a, "reported", R[a]["missed_share_of_all_SATD"], "| mine, repo-cluster bootstrap", estimate(K, a))
    print("   drop Azure/*", estimate(K, a, mode="drop_azure"), "| per unique comment", estimate(K, a, mode="per_unique_comment"))
    for lab in ("A", "B"): print("   labeller", lab, "only", estimate(K, a, lab))
    r1 = K[~((K.stratum == "C_rest") & (K["round"] == 2))].copy(); r2 = K[~((K.stratum == "C_rest") & (K["round"] == 1))].copy()
    for nm, d in (("C_rest round 1 only", r1), ("C_rest round 2 only", r2)):
        m = (d.author_type == a) & (d.stratum == "C_rest"); d.loc[m, "weight"] = K[(K.author_type == a) & (K.stratum == "C_rest")].weight.sum() / m.sum()
        print("  ", nm, estimate(d, a))
    c = K[(K.author_type == a) & (K.stratum == "C_rest")]
    t = [[int((c[c["round"] == r].final == "YES").sum()), int((c[c["round"] == r].final != "YES").sum())] for r in (1, 2)]
    print("   C_rest yes/no round1,round2:", t, "Fisher p =", round(fisher_exact(t)[1], 4))
    n1 = K[(K.author_type == a) & (K.stratum == "C_rest") & (K.final == "YES")]
    print("   C_rest debt items:", len(n1), "each stands for", round(c.weight.iloc[0]), "blocks")
print("labelled rows in Azure repos:", int(K.azure.sum()), "| repeated-text rows (mult>1):", int((K['mult'] > 1).sum()))

# ---------- fresh replication ----------
print("\n== Fresh replication")
import statsmodels.formula.api as smf, statsmodels.api as sm
D = pd.read_csv(F / "commits.csv.gz", keep_default_na=False)
D["la"], D["lf"] = np.log1p(D.added), np.log1p(D.files); D["lang2"] = D.lang.where(D.lang.map(D.lang.value_counts()) >= 300, "Other")
g = M.groupby(["sha", "kind"]).size().unstack(fill_value=0)
for kind, col in (("explicit", "n_strict"), ("implicit", "n_implicit")):
    print(kind, "commit counts disagree with satd_comments.csv:", int((D[col].values != g.reindex(D.sha).fillna(0)[kind].values).sum()))
def aor(d, y, b):
    d = d[d.author_type.isin(["ai", b])]; d = d[d.groupby("repo").author_type.transform("nunique") == 2].copy(); d["x"] = (d.author_type == "ai").astype(int)
    m = smf.glm(f"{y} ~ x + la + lf + C(lang2)", d, family=sm.families.Binomial()).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d.repo)[0]})
    return [round(float(v), 3) for v in (np.exp(m.params['x']), *np.exp(m.conf_int().loc['x']))] + [int(d[y].sum())]
boiler = M.text.map(norm).str.contains("placeholder for future (?:optional parameters|response values)")
print("boilerplate share of implicit matches by group:", M[M.kind == "implicit"].assign(b=boiler).groupby("author_type").b.mean().round(3).to_dict())
S2 = M[~boiler & (M.kind == "implicit")].sha.unique(); D["explicit"] = (D.n_strict > 0).astype(int); D["implicit"] = (D.n_implicit > 0).astype(int)
D["implicit_nb"] = D.sha.isin(S2).astype(int)
for b in ("undisclosed", "human_pre2022"):
    for y in ("explicit", "implicit", "implicit_nb"):
        print(b, y, "[OR, lo, hi, events]", aor(D, y, b))
    print(b, "implicit, no Azure/*", aor(D[~D.repo.str.startswith("Azure/")], "implicit", b))

# ---------- Q1 ----------
print("\n== Q1")
sys.path.insert(0, str(ROOT / "04_code")); import common as C
AD, trig = C.load_aidev(); y = AD.y.values
ov = lambda col: len(set(AD[col][(AD.half == 0)].str.lower()) & set(AD[col][(AD.half == 1)].str.lower()))
print("repos in both halves:", len(set(AD.repo[AD.half == 0]) & set(AD.repo[AD.half == 1])), "| identical raw / masked texts across halves:", ov("t"), "/", ov("masked"))
print("repos: pos", AD[y == 1].repo.nunique(), "neg", AD[y == 0].repo.nunique(), "shared", len(set(AD[y == 1].repo) & set(AD[y == 0].repo)))
print("positives still matching a trigger after masking:", int(AD.masked[y == 1].str.contains(C.ANY_RX).sum()),
      "| negatives with explicit markers:", int(AD.t[y == 0].str.contains(C.MARK_STRIP).sum()), "of", int((y == 0).sum()),
      "| positives with explicit markers:", int(AD.t[y == 1].str.contains(C.MARK_STRIP).sum()), "of", int(y.sum()))
ih = sum(C.INTENT[i][1].search(t) is not None and 0 for i in range(0) for t in [])
hit = lambda s: AD[s].map(lambda t: any(rx.search(t) for _, rx in C.INTENT))
print("intent-pattern hit rate, masked positives vs masked negatives:", round(hit("masked")[y == 1].mean(), 3), round(hit("masked")[y == 0].mean(), 3))
def auc(y, s, w):                      # weighted Mann-Whitney, ties count one half
    o = np.argsort(s, kind="stable"); s, y, w = s[o], y[o], w[o]
    u, st = np.unique(s, return_index=True); p = np.add.reduceat(w * y, st); n = np.add.reduceat(w * (1 - y), st)
    return float((p * (np.cumsum(n) - n / 2)).sum() / (p.sum() * n.sum()))
S = pd.read_csv(ROOT / "05_results/q1_scores_light.csv", keep_default_na=False); Sm = pd.read_csv(ROOT / "05_results/q1_summary.csv", keep_default_na=False)
for (m, sc, co), g_ in S.groupby(["model", "scene", "cond"]):
    if sc == "heldout": continue
    d = g_.reset_index(drop=True); yy = y[d.i]; z = d.s.values.astype(float).copy()
    if sc != "human":
        for h in (0, 1):
            k = d.half.values == h; neg = np.sort(z[k & (yy == 0)]); z[k] = np.searchsorted(neg, z[k], side="right") / len(neg)
    w = C.len_weights(AD.t.values[d.i], yy)
    thr = np.quantile(z[yy == 0], .95); fpr = (z[yy == 0] > thr).mean()
    lthr = None
    o = np.argsort(z[yy == 0]); cw = np.cumsum(w[yy == 0][o]) / w[yy == 0].sum(); lthr = z[yy == 0][o][np.searchsorted(cw, .95)]
    rep = Sm[(Sm.model == m) & (Sm.scene == sc) & (Sm.cond == co) & (Sm.family == "all")].iloc[0]
    print(f"{m:11s}{sc:6s}{co:7s} auc mine {auc(yy, z, w):.4f} rep {float(rep.auc):.4f} | recall {(z[yy==1]>thr).mean():.3f} rep {float(rep.recall_at_5fpr):.3f} trueFPR {fpr:.3f} | recall at length-matched 5% {(z[yy==1]>lthr).mean():.3f}")
for f in glob.glob(str(ROOT / "05_results/q1_scores_ft*.csv")):
    x = pd.read_csv(f, keep_default_na=False); print(os.path.basename(f), x.groupby(["scene", "cond", "half"]).heldout.nunique().to_dict())

# ---------- Q3 ----------
print("\n== Q3")
Un = K[K.source == "unmatched"]; pos_r = set(AD.repo)
print("unmatched test rows from a repo also in AIDev training:", round(Un.repo.isin(pos_r).mean(), 3), "| debt rows:", int(Un[Un.final == 'YES'].repo.isin(pos_r).sum()), "/", int((Un.final == 'YES').sum()),
      "| identical cleaned text in training:", int(Un.text.map(C.clean).str.lower().isin(set(AD.t.str.lower())).sum()))

# ---------- Q5 ----------
print("\n== Q5")
for f in sorted(glob.glob(str(ROOT / "05_results/q5_preds_*.csv"))):
    x = pd.read_csv(f); print(os.path.basename(f), x.groupby(["model", "split", "aug"]).fold.nunique().to_dict())
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold
for name in ("commit-messages", "pull-requests"):
    d = C.load_sutoyo(name); d = d[d.y != "Not"].reset_index(drop=True)
    V = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit_transform(d.t); best = np.zeros(len(d))
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=C.SEED).split(d.t, d.y, d.fam):
        best[te] = (V[te] @ V[tr].T).toarray().max(1)
    b = best[d.ori.values]; print(name, "grouped split, test originals with a train near-duplicate: cos>0.9", int((b > .9).sum()), "cos>0.7", int((b > .7).sum()), "of", len(b))

# ---------- privacy ----------
print("\n== email-like strings")
rx = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)*\.[A-Za-z]{2,}")
for p in sorted((ROOT).rglob("*")):
    if p.is_file() and "09_audit" not in str(p) and re.search(r"\.(csv|gz|json|jsonl|md|txt|log)$", p.name):
        import gzip
        t = (gzip.open if p.suffix == ".gz" else open)(p, "rt", errors="replace").read(); h = sorted(set(rx.findall(t)))
        if h: print(p.relative_to(ROOT), len(h), h[:12])

# ---------- Q1: is authorship a confound? ----------
print("\n== Q1 authorship mix (share AI) pos/neg:", round((AD.author_type[y == 1] == "ai").mean(), 3), round((AD.author_type[y == 0] == "ai").mean(), 3))
for (m, sc, co), g_ in S.groupby(["model", "scene", "cond"]):
    if sc == "heldout": continue
    d = g_.reset_index(drop=True); yy = y[d.i]; z = d.s.values.astype(float).copy()
    if sc != "human":
        for h in (0, 1):
            k = d.half.values == h; neg = np.sort(z[k & (yy == 0)]); z[k] = np.searchsorted(neg, z[k], side="right") / len(neg)
    a = AD.author_type.values[d.i] == "ai"; w = C.len_weights(AD.t.values[d.i][a], yy[a])
    nn = (yy == 0)
    print(f"{m:11s}{sc:6s}{co:7s} AUC AI-only rows {auc(yy[a], z[a], w):.3f} | AUC AI vs human among NEGATIVES {auc(a[nn].astype(int), z[nn], np.ones(nn.sum())):.3f}")

# ---------- Q3 repo-clustered CI ----------
print("\n== Q3 AUC with repo-cluster bootstrap")
q = pd.read_csv(ROOT / "05_results/q3_scores.csv"); rc, u_ = pd.factorize(q.repo); rng = np.random.default_rng(1)
cols = [c for c in q.columns if "__" in c]; bs = {c: [] for c in cols}
for _ in range(1000):
    mm = np.bincount(rng.integers(0, len(u_), len(u_)), minlength=len(u_))[rc].astype(float)
    if (mm * q.y).sum() == 0: continue
    for c in cols: bs[c].append(auc(q.y.values, q[c].values.astype(float), q.weight.values * mm))
for c in cols: print(c, round(auc(q.y.values, q[c].values.astype(float), q.weight.values), 3), np.percentile(bs[c], [2.5, 97.5]).round(3))

print("\n== names/handles left in comment text")
for f in ["fresh2026/satd_comments.csv", "fresh2026/unmatched_comments_sample.csv", "blind_labels/blind_sheet.csv", "blind_labels/blind_sheet_round2.csv"]:
    d = pd.read_csv(ROOT / "03_data" / f); t = d["text" if "text" in d else "comment"].astype(str)
    h = t.str.extractall(r"((?i:note|todo|fixme)\((?![<#])[A-Za-z][\w.-]*\)|@cssuh|\(Martin,[^)]*\))")[0]
    print(f, sorted(h.unique())[:15])
