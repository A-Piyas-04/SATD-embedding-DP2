"""Q2/Q3. Agreement, precision of the lists, missed debt (weighted), and detectors tested on labels no phrase list produced.
python 05_evaluate_labels.py [ft]   ('ft' also trains the fine-tuned models)"""
import json, sys
from sklearn.metrics import cohen_kappa_score, average_precision_score
from common import *
O = ROOT / "03_data/blind_labels"
K = pd.read_csv(O / "KEY_both_rounds_do_not_show_raters.csv").merge(pd.read_csv(O / "labels_both_rounds.csv").drop(columns="round"), on="id", validate="1:1")
assert K[["A", "B", "final"]].notna().all().all() and len(K) == 2700
R = {"n": len(K), "kappa_yes_vs_rest": round(cohen_kappa_score(K.A == "YES", K.B == "YES"), 3), "raw_agreement": round(float(((K.A == "YES") == (K.B == "YES")).mean()), 3),
     "A_yes": int((K.A == "YES").sum()), "B_yes": int((K.B == "YES").sum()), "both_yes": int(((K.A == "YES") & (K.B == "YES")).sum())}
R["kappa_unmatched_only"] = round(cohen_kappa_score(*[(K[K.source == "unmatched"][c] == "YES") for c in "AB"]), 3)
defs = {"both_say_yes": (K.A == "YES") & (K.B == "YES"), "either_says_yes": (K.A == "YES") | (K.B == "YES"), "A": K.A == "YES", "B": K.B == "YES"}
if "final" in K: defs = {"final": K.final == "YES", **defs}
tot = json.load(open(ROOT / "03_data/fresh2026/unmatched_totals.json"))["groups"]
rng = np.random.default_rng(SEED)
def cluster_ci(k, y, B=3000):
    """Interval for the missed share from resampling whole repositories (audit fix: comments in one repository are alike)."""
    k = k.assign(y=y.astype(float)); c, u = pd.factorize(k.repo); r = np.random.default_rng(SEED); out = []
    lam = k.groupby(["source", "stratum"]).weight.transform("sum").values; g, _ = pd.factorize(k.source + k.stratum); G = g.max() + 1
    un = (k.source == "unmatched").values; Nst = np.array([lam[g == j][0] for j in range(G)]); isu = np.array([un[g == j][0] for j in range(G)])
    for _ in range(B):
        m = np.bincount(r.integers(0, len(u), len(u)), minlength=len(u))[c]; n = np.bincount(g, m, G); s = np.bincount(g, m * k.y.values, G)
        T = Nst * (s / np.maximum(n, 1)); out.append(T[isu].sum() / T.sum() if T.sum() else np.nan)
    return [round(float(v), 4) for v in np.nanpercentile(out, [2.5, 97.5])]
def est(k, y, B=4000):
    """Weighted totals with a stratified bootstrap; Jeffreys draws inside strata, so zero counts keep uncertainty."""
    parts = {}
    for (src, st), g in k.assign(y=y).groupby(["source", "stratum"]):
        n, s, N = len(g), g.y.sum(), g.weight.sum(); parts[(src, st)] = (N * s / n, N * rng.beta(s + .5, n - s + .5, B), s, n)
    f = lambda src: (sum(v[0] for k, v in parts.items() if k[0] == src), sum(v[1] for k, v in parts.items() if k[0] == src))
    E, I, U = f("explicit"), f("implicit"), f("unmatched"); c = lambda p, b: [round(float(p), 4), *[round(float(q), 4) for q in np.percentile(b, [2.5, 97.5])]]
    a = k.author_type.iloc[0]; blocks = tot[a]["all_comment_blocks"]; T, TB = E[0] + I[0] + U[0], E[1] + I[1] + U[1]
    return {"missed_share_of_all_SATD": c(U[0] / T, U[1] / TB), "missed_share_repo_clustered_interval": cluster_ci(k, y), "found_by_explicit_only": c(E[0] / T, E[1] / TB), "found_by_implicit": c(I[0] / T, I[1] / TB),
            "SATD_per_1000_comment_blocks": c(1000 * T / blocks, 1000 * TB / blocks), "unmarked_SATD_per_1000_blocks": c(1000 * (U[0] + I[0]) / blocks, 1000 * (U[1] + I[1]) / blocks),
            "counts": {"/".join(k): [int(v[2]), int(v[3])] for k, v in parts.items()}}
draws = {}
for nm, y in defs.items(): R[nm] = {a: est(K[K.author_type == a], y[K.author_type == a]) for a in ("ai", "undisclosed", "human_pre2022")}
# paper keywords on the unmatched part
Y = list(defs.values())[0].astype(int).values; R["main_definition"] = list(defs)[0]
u = K.source == "unmatched"; R["missed_SATD_that_64_keywords_would_catch"] = [int((Y[u] == 1)[K.paper_kw[u].fillna(False).astype(bool)].sum()), int((Y[u] == 1).sum())]
json.dump(R, open(ROOT / "05_results/q2_missed_debt.json", "w"), indent=1); print(json.dumps(R, indent=1)[:6000])
# ---- Q3: detectors on the unmatched comments (neither list fired), weighted ----
D, _ = load_aidev(); D = D[~D.repo.isin(K.repo)].reset_index(drop=True); print("AIDev training rows from other repositories:", len(D), D.y.sum())   # audit fix
H = load_sutoyo(); H = H[H.ori].drop_duplicates("key"); h, hy = H.t.map(strip_markers), (H.y != "Not").astype(int)
T = K[u].reset_index(drop=True); y = Y[u.values]; T["t"] = T.text.map(clean); S = {}
hs = pd.concat([H[H.y != "Not"], H[H.y == "Not"].sample(4000, random_state=SEED)])   # smaller negative set for the slow encoders
for k in ["tfidf", "intent"] + (["emb", "emb+intent"] if "ft" in sys.argv else []):
    a, b = (hs.t.map(strip_markers), (hs.y != "Not").astype(int)) if "emb" in k else (h, hy)
    S[f"{k} | human comments"] = Light(k).fit(a, b).score(T.t)
    S[f"{k} | AIDev, phrases visible"] = Light(k).fit(D.t, D.y).score(T.t); S[f"{k} | AIDev, phrases hidden"] = Light(k).fit(D.masked, D.y).score(T.t)
if "ft" in sys.argv:
    for nm, a, b in [("human comments", hs.t.map(strip_markers), (hs.y != "Not").astype(int)), ("AIDev, phrases visible", D.t, D.y), ("AIDev, phrases hidden", D.masked, D.y)]:
        m = FT().fit(a, b); S[f"ft | {nm}"] = m.score(T.t); print("ft", nm, flush=True)
        if nm != "AIDev, phrases visible":
            import torch; p = ROOT / "06_models" / ("roberta_" + ("human" if "human" in nm else "aidev_masked") + ".pt")
            torch.save({"note": "top 4 layers + head, trained on top of RoBERTa-base (spaCy weights); fp16; see common.FT", "top": {k: v.half() for k, v in m.top.state_dict().items()}, "head": m.head.state_dict()}, p)
S["length only"] = np.array([len(x.split()) for x in T.t], float); rows = []
def wq(s, w, q): o = np.argsort(s); c = np.cumsum(w[o]) / w.sum(); return s[o][np.searchsorted(c, q)]
w = T.weight.values; st = (T.author_type + T.stratum).values; idx = [np.flatnonzero(st == q) for q in np.unique(st)]
for nm, s in S.items():
    s = np.asarray(s, float); r = np.random.default_rng(SEED); B = []; Br = []
    def rec(i): n = i[y[i] == 0]; p = i[y[i] == 1]; return np.average(s[p] > wq(s[n], w[n], .95), weights=w[p])
    for _ in range(500):
        i = np.concatenate([r.choice(q, len(q)) for q in idx]); B.append(roc_auc_score(y[i], s[i], sample_weight=w[i])); Br.append(rec(i))
    a = np.arange(len(y)); rows.append(dict(model=nm.split(" | ")[0], trained_on=nm.split(" | ")[-1], n_debt=int(y.sum()), auc=roc_auc_score(y, s, sample_weight=w), lo=np.percentile(B, 2.5), hi=np.percentile(B, 97.5),
        auc_unweighted=roc_auc_score(y, s), avg_precision=average_precision_score(y, s, sample_weight=w), recall_at_5fpr=rec(a), r_lo=np.percentile(Br, 2.5), r_hi=np.percentile(Br, 97.5)))
Q = pd.DataFrame(rows).round(3); Q.to_csv(ROOT / f"05_results/q3_blind_test{'_with_ft' if 'ft' in sys.argv else ''}.csv", index=False); print(Q.to_string())
T.assign(y=y, **{k.replace(" | ", "__"): v for k, v in S.items()}).drop(columns=["text", "t"]).to_csv(ROOT / "05_results/q3_scores.csv", index=False)
