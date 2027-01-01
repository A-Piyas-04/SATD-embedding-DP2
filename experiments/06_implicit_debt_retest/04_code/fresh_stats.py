"""Assemble the per-repo parts written by fresh_mine.py and test the experiment-05 claims on them.
  python fresh_stats.py assemble | python fresh_stats.py stats
"""
import csv, glob, gzip, json, os, random, re, sys, warnings
from collections import Counter
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import fresh_lib as L
OUT = os.path.join(HERE, "..", "03_data", "fresh2026"); RES = os.path.join(HERE, "..", "05_results")
PARTS = os.environ.get("CLONES", "/home/claude/clones") + "/parts"
OLD = "/home/claude/a-piyas-04/satd-embedding-dp2/experiments/05_ai_agent_satd/data/processed/measures.json"
NEED = {"ai": 9000, "undisclosed": 4500, "human_pre2022": 3000}
CC = "repo sha date author_type agent evidence lang added files comments n_strict n_implicit n_moved".split()
SC = "repo sha file language author_type agent kind text commit_url".split()


def assemble():
    rng, tot, res = random.Random(2026), Counter(), {k: [] for k in NEED}
    C, S, seen = [], [], set()
    for p in sorted(glob.glob(PARTS + "/*.json.gz")):
        j = json.load(gzip.open(p, "rt"))
        new = [c for c in j["commits"] if c[1] not in seen]
        ok = {c[1] for c in new}
        if not {"ai", "undisclosed"} <= {c[3] for c in new}:   # within-repo design needs both groups
            continue
        seen |= ok; C += new; S += [s for s in j["satd"] if s[1] in ok]
        for u in j["un"]:
            if u[1] not in ok:
                continue
            g = u[4]; tot[g] += 1; r = res[g]
            if len(r) < NEED[g]:
                r.append(u)
            else:
                i = rng.randrange(tot[g])
                if i < NEED[g]:
                    r[i] = u
    C = pd.DataFrame(C, columns=CC); S = pd.DataFrame(S, columns=SC)
    U = pd.DataFrame([u for r in res.values() for u in r], columns=SC + ["paper_kw"])
    C.to_csv(f"{OUT}/commits.csv.gz", index=False)
    S.to_csv(f"{OUT}/satd_comments.csv", index=False); U.to_csv(f"{OUT}/unmatched_comments_sample.csv", index=False)
    com = C.groupby("author_type").comments.sum()
    json.dump({"rule": "added comment blocks, >=4 words, matching neither RX_STRICT nor RX_IMPLICIT, not moved; one-pass reservoir, seed 2026",
               "groups": {g: {"total_blocks": tot[g], "sampled": len(res[g]), "weight": tot[g] / max(1, len(res[g])), "all_comment_blocks": int(com.get(g, 0))} for g in NEED}},
              open(f"{OUT}/unmatched_totals.json", "w"), indent=1)
    print(len(C), C.repo.nunique(), C.author_type.value_counts().to_dict(), len(S), dict(tot))


def main():
    import statsmodels.api as sm, statsmodels.formula.api as smf
    from statsmodels.stats.contingency_tables import StratifiedTable, Table2x2
    B, rng = sm.families.Binomial(), np.random.default_rng(42)
    r = lambda x: [r(i) for i in x] if np.ndim(x) else float(f"{float(x):.4g}")
    D = pd.read_csv(f"{OUT}/commits.csv.gz", keep_default_na=False)
    S = pd.read_csv(f"{OUT}/satd_comments.csv", keep_default_na=False)
    log = [json.loads(l) for l in open(f"{OUT}/repo_log.jsonl")]
    D["log_added"], D["log_files"], D["log_comments"] = np.log1p(D.added), np.log1p(D.files), np.log1p(D.comments)
    D["lang2"] = D.lang.where(D.lang.map(D.lang.value_counts()) >= 300, "Other")
    D["explicit"], D["implicit"] = (D.n_strict > 0).astype(int), (D.n_implicit > 0).astype(int)
    D["kloc"] = D.added / 1000
    F = "{} ~ is_ai + log_added + log_files + C(lang2)"

    def fit(d, y, f=F, name="is_ai"):
        m = smf.glm(f.format(y), d, family=B).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d.repo)[0]})
        lo, hi = m.conf_int().loc[name]
        return {"or": r(np.exp(m.params[name])), "ci": r([np.exp(lo), np.exp(hi)]), "p": r(m.pvalues[name]), "n": len(d), "repos": int(d.repo.nunique())}

    def contrast(d, a, b, full=True):
        d = d[d.author_type.isin([a, b])]
        d = d[d.groupby("repo").author_type.transform("nunique") == 2].copy()
        d["is_ai"] = (d.author_type == a).astype(int)
        o = {"groups": [a, b], "repos": int(d.repo.nunique()), "commits": d.author_type.value_counts().to_dict()}
        for y, n in (("explicit", "n_strict"), ("implicit", "n_implicit")):
            t = pd.crosstab(d.is_ai, d[y]).reindex(index=[1, 0], columns=[1, 0], fill_value=0).values
            T = Table2x2(t)
            g = d.groupby("repo").apply(lambda x: pd.Series({"a": ((x.is_ai == 1) & (x[y] == 1)).sum(), "b": ((x.is_ai == 1) & (x[y] == 0)).sum(),
                                                            "c": ((x.is_ai == 0) & (x[y] == 1)).sum(), "d": ((x.is_ai == 0) & (x[y] == 0)).sum()}))
            N = g.sum(axis=1); R, Q = g.a * g.d / N, g.b * g.c / N
            inf = g[(g.a + g.c) > 0]
            mh = StratifiedTable([x.values.reshape(2, 2) for _, x in inf.iterrows()])
            pickd = rng.integers(0, len(g), (2000, len(g)))
            bs = R.values[pickd].sum(1) / Q.values[pickd].sum(1)
            loo = (R.sum() - R) / (Q.sum() - Q)
            far = (np.log(loo) - np.log(R.sum() / Q.sum())).abs().idxmax()
            e = {"pct": {a: r(100 * t[0, 0] / t[0].sum()), b: r(100 * t[1, 0] / t[1].sum())}, "events": {a: int(t[0, 0]), b: int(t[1, 0])},
                 "per_kloc": {k: r(x[n].sum() / x.kloc.sum()) for k, x in d.groupby("author_type")},
                 "per_1000_comments": {k: r(1000 * x[n].sum() / x.comments.sum()) for k, x in d.groupby("author_type")},
                 "crude_or": r(T.oddsratio), "crude_ci": r(T.oddsratio_confint()),
                 "mh_or": r(mh.oddsratio_pooled), "mh_ci": r(mh.oddsratio_pooled_confint()), "mh_ci_repo_bootstrap": r(np.percentile(bs, [2.5, 97.5])), "mh_repos": len(inf),
                 "adjusted": fit(d, y), "leave_one_repo_out_mh_range": r([loo.min(), loo.max()]), "most_influential_repo": [far, r(loo[far])]}
            if full:
                e["adjusted_plus_comments"] = fit(d, y, F + " + log_comments")
                big = d.repo.value_counts().index[:5]
                ev = d.groupby("repo")[y].sum().nlargest(10).index
                e["adjusted_without_5_largest_repos"] = fit(d[~d.repo.isin(big)], y)
                l1 = {x: fit(d[d.repo != x], y)["or"] for x in ev}
                e["adjusted_leave_one_out_top10_event_repos"] = [min(l1.values()), max(l1.values())]
                e["adjusted_without_top10_event_repos"] = fit(d[~d.repo.isin(ev)], y)
            o[y] = e
        return o

    out = {"n_repos_tried": len(log), "status": Counter(l["status"] for l in log), "bulk_excluded": sum(l.get("bulk", 0) for l in log),
           "commits": D.author_type.value_counts().to_dict(), "repos": int(D.repo.nunique()), "agents": D[D.author_type == "ai"].agent.value_counts().to_dict(),
           "evidence": D[D.author_type == "ai"].evidence.value_counts().to_dict(), "date_range": {k: [x.date.min(), x.date.max()] for k, x in D.groupby("author_type")},
           "median_added": {k: r(x.added.median()) for k, x in D.groupby("author_type")},
           "comments_per_added_line": {k: r(x.comments.sum() / x.added.sum()) for k, x in D.groupby("author_type")}}
    out["ai_vs_undisclosed_2026"] = contrast(D, "ai", "undisclosed")
    out["ai_vs_human_pre2022"] = contrast(D, "ai", "human_pre2022")
    out["undisclosed_2026_vs_human_pre2022"] = contrast(D, "undisclosed", "human_pre2022", False)
    N = D[D.evidence != "review_bot_trailer"]
    X = N[N.author_type.isin(["ai", "undisclosed"])].copy(); X["is_ai"] = (X.author_type == "ai").astype(int)
    out["sensitivity_no_review_bot"] = {y: fit(X, y) for y in ("explicit", "implicit")}
    X = D[(D.author_type == "undisclosed") | (D.evidence == "agent_author")].copy(); X["is_ai"] = (X.author_type == "ai").astype(int)
    out["sensitivity_agent_is_author_only"] = {y: fit(X, y) for y in ("explicit", "implicit")}
    A = D[D.author_type != "human_pre2022"].copy(); A["who"] = A.agent.where(A.author_type == "ai", "Undisclosed")
    out["posthoc_without_azure_sdk_for_go"] = {}       # its generated code repeats "placeholder for future optional parameters"
    for b in ("undisclosed", "human_pre2022"):
        c = contrast(D[D.repo != "Azure/azure-sdk-for-go"], "ai", b, False)
        out["posthoc_without_azure_sdk_for_go"][b] = {y: {k: c[y][k] for k in ("pct", "events", "mh_or", "mh_ci", "mh_ci_repo_bootstrap", "adjusted")} for y in ("explicit", "implicit")}
    out["by_agent"] = {}
    for w, x in A.groupby("who"):
        e = {"commits": len(x), "repos": int(x.repo.nunique()), "pct_explicit": r(100 * x.explicit.mean()), "pct_implicit": r(100 * x.implicit.mean())}
        if w != "Undisclosed" and len(x) >= 200:
            z = A[A.who.isin([w, "Undisclosed"]) & A.repo.isin(x.repo)].copy(); z["is_ai"] = (z.who == w).astype(int)
            for y in ("explicit", "implicit"):
                e["adj_" + y] = fit(z, y) if x[y].sum() >= 5 else None
        out["by_agent"][w] = e
    terms = {}
    for kind, rx in (("explicit", L.RX_STRICT), ("implicit", L.RX_IMPLICIT)):
        for g, x in S[S.kind == kind].groupby("author_type"):
            c = Counter(re.sub(r"\s+", " ", m.group(0).lower()) for m in (rx.search(t) for t in x.text) if m)
            terms[f"{kind}|{g}"] = c.most_common(8)
    out["top_terms"] = terms
    o = json.load(open(OLD)); out["earlier"] = {k: {"pct": [o["M1_odds_ratio"][s]["ai_pct"], o["M1_odds_ratio"][s]["human_pct"]], "crude_or": o["M1_odds_ratio"][s]["or"], "crude_ci": o["M1_odds_ratio"][s]["ci"],
        "mh_or": o["M1_odds_ratio"][s]["mh_within_repo_or"], "mh_ci": o["M1_odds_ratio"][s]["mh_ci"], "adjusted": o["M3_logit"][s]["size_lang_pos"], "adjusted_size_only": o["M3_logit"][s]["size"]} for k, s in (("explicit", "strict"), ("implicit", "implicit"))}
    p = out["ai_vs_undisclosed_2026"]
    out["replicated"] = {"explicit": p["explicit"]["adjusted"]["ci"][1] < 1, "implicit": p["implicit"]["adjusted"]["ci"][0] > 1}
    json.dump(out, open(f"{RES}/fresh_replication.json", "w"), indent=1)
    print(json.dumps(out))


if __name__ == "__main__":
    assemble() if sys.argv[1] == "assemble" else main()
