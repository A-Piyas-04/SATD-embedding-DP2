"""ML experiments on public SATD data (runs in the cloud; CPU only, no Hugging Face).

A  Does splitting pre-augmented data at random inflate SATD scores?
B  Does a detector / type classifier trained on human SATD transfer to AI-written SATD?
C  Can AI-written and human-written SATD be told apart from the text?
D  Re-analysis of the published counts and the published fix-tracking file.
Usage: python 03_ml_experiments.py A code_comments [ident|type] [svm|xgb] | B | C | D
"""
import io
import json
import re
import sys
import urllib.parse
import urllib.request
import warnings

import numpy as np
import pandas as pd
from scipy import sparse, stats
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold, StratifiedKFold
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
SUT = "https://raw.githubusercontent.com/edisutoyo/satd-augmentation/main/data-augmentation-"
BRA = "https://raw.githubusercontent.com/Zakibrahmi/SATD_MSR-2026/main/"
RNG = np.random.default_rng(42)
MARK = re.compile(r"\b(todo|fixme|xxx|hack|workaround)\b[:\s]*", re.I)
MAP = {"code/design_debt": "C/D", "code_debt": "C/D", "design_debt": "C/D", "documentation_debt": "DOC",
       "requirement_debt": "REQ", "test_debt": "TES", "non_debt": "Not"}


def get(url):
    return urllib.request.urlopen(urllib.parse.quote(url, safe=":/")).read()


def show(tag, obj):
    print("RESULT", tag, json.dumps(obj, separators=(",", ":"), default=lambda x: round(float(x), 4)), flush=True)


def rd(x):
    return round(float(x), 4)


def clean(s):
    return re.sub(r"\s+", " ", re.sub(r"[/*#]+", " ", str(s))).strip()


def sutoyo(name):
    d = pd.read_csv(io.BytesIO(get(SUT + name + ".csv")), sep=";", on_bad_lines="skip").dropna(subset=["text", "classification"])
    d["y"] = d.classification.map(MAP)
    d["ori"] = d.status.eq("ori")
    d["t"] = d.text.map(clean)
    d = d[d.t.str.split().str.len() > 2].dropna(subset=["y"]).reset_index(drop=True)
    d["key"] = d.t.str.lower().str.replace(r"\W+", " ", regex=True).str.strip()
    # family = nearest original of the same class (augmented rows), merged over exact duplicates
    fam = pd.Series(d.key.values, index=d.index)
    sims = []
    for y, g in d.groupby("y"):
        aug, o = g[~g.ori], g[g.ori]
        if len(aug) == 0:
            continue
        v = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), sublinear_tf=True).fit(g.t)
        s = (v.transform(aug.t) @ v.transform(o.t).T).toarray()
        fam.loc[aug.index] = o.key.values[s.argmax(1)]
        sims += list(s.max(1))
    d["fam"] = pd.factorize(fam)[0]
    # the same text must never sit in two families
    first = d.groupby("key").fam.transform("min")
    d["fam"] = first
    return d, float(np.mean(sims)) if sims else None


class Model:
    """svm: word+char TF-IDF + linear SVM.  xgb: 256-d dense SVD + XGBoost (200 trees, depth 6)."""

    def __init__(self, kind):
        self.kind = kind

    def fit(self, t, y):
        self.w = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=60000)
        self.c = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True, max_features=80000)
        X = sparse.hstack([self.w.fit_transform(t), self.c.fit_transform(t)]).tocsr()
        self.lab, yi = np.unique(y, return_inverse=True)
        if self.kind == "svm":
            self.m = LinearSVC(C=0.5, class_weight="balanced").fit(X, yi)
        else:
            self.s = TruncatedSVD(min(256, X.shape[1] - 1), random_state=42)
            self.m = XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, n_jobs=2, tree_method="hist",
                                   random_state=42).fit(self.s.fit_transform(X), yi)
        return self

    def X(self, t):
        X = sparse.hstack([self.w.transform(t), self.c.transform(t)]).tocsr()
        return X if self.kind == "svm" else self.s.transform(X)

    def predict(self, t):
        return self.lab[self.m.predict(self.X(t))]

    def score(self, t):
        return self.m.decision_function(self.X(t)) if self.kind == "svm" else self.m.predict_proba(self.X(t))[:, 1]


def ci_f1(y, p, g, n=300):
    """Macro F1 with a 95% CI from resampling whole groups."""
    y, p = np.asarray(y), np.asarray(p)
    labs = np.unique(y)
    codes, u = pd.factorize(np.asarray(g))
    k = len(labs)
    yi, pi = np.searchsorted(labs, y), np.array([{l: i for i, l in enumerate(labs)}.get(x, k) for x in p])
    cell = np.zeros((len(u), k * (k + 1)))
    np.add.at(cell, (codes, yi * (k + 1) + pi), 1)

    def f1(v):
        M = v.reshape(k, k + 1)
        tp = np.diag(M[:, :k])
        d = M.sum(1) + M[:, :k].sum(0)
        return np.mean(np.where(d > 0, 2 * tp / np.maximum(d, 1), 0))
    b = [f1(cell[RNG.integers(0, len(u), len(u))].sum(0)) for _ in range(n)]
    return [rd(f1(cell.sum(0))), rd(np.percentile(b, 2.5)), rd(np.percentile(b, 97.5))]


def oof(d, y, splits, kind, train_mask=None):
    p = np.empty(len(d), dtype=object)
    for tr, te in splits:
        if train_mask is not None:
            tr = tr[train_mask[tr]]
        p[te] = Model(kind).fit(d.t.values[tr], y[tr]).predict(d.t.values[te])
    return p


def exp_a(name, tasks="ident,type", kinds="svm,xgb"):
    d, sim = sutoyo(name)
    base = {"rows": len(d), "augmented_pct": rd(100 * (~d.ori).mean()), "exact_dup_pct": rd(100 * d.key.duplicated().mean()),
            "mean_sim_aug_to_source": sim, "originals": d[d.ori].y.value_counts().to_dict(),
            "unique_originals": d[d.ori].groupby("y").key.nunique().to_dict()}
    for task in tasks.split(","):
        e = d if task == "ident" else d[d.y != "Not"].reset_index(drop=True)
        y = np.where(e.y == "Not", "Not", "SATD") if task == "ident" else e.y.values
        rand = list(StratifiedKFold(5, shuffle=True, random_state=42).split(e.t, y))
        grp = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(e.t, y, e.fam))
        tr, te = rand[0]
        leak = np.isin(e.fam.values[te], e.fam.values[tr])
        res = {"test_rows_with_sibling_in_train_pct": rd(100 * leak.mean()),
               "same_for_SATD_rows": rd(100 * leak[y[te] != "Not"].mean())}
        o = e.ori.values
        for kind in kinds.split(","):
            pr, pg = oof(e, y, rand, kind), oof(e, y, grp, kind)
            pn = oof(e, y, grp, kind, o)
            res[kind] = {"random_all": ci_f1(y, pr, e.fam), "random_originals": ci_f1(y[o], pr[o], e.fam[o]),
                         "grouped_originals": ci_f1(y[o], pg[o], e.fam[o]),
                         "grouped_originals_no_aug": ci_f1(y[o], pn[o], e.fam[o]),
                         "per_class_grouped": dict(zip(np.unique(y), [rd(v) for v in f1_score(y[o], pg[o], average=None, labels=np.unique(y))])),
                         "per_class_random_all": dict(zip(np.unique(y), [rd(v) for v in f1_score(y, pr, average=None, labels=np.unique(y))]))}
            if "projectname" in e:
                pp = oof(e, y, list(GroupKFold(10).split(e.t, y, e.projectname)), kind)
                res[kind]["cross_project_originals"] = ci_f1(y[o], pp[o], e.fam[o])
        base[task] = res
    show("_".join(["A", name, tasks, kinds]), base)


def brahmi():
    f = lambda p, s=0: pd.read_excel(io.BytesIO(get(BRA + p)), sheet_name=s)
    ai, hu = f("RQ1/SATD/Final_Agent_SATDs_2025-12-05.xlsx", "SATD"), f("RQ1/SATD/SATD_Human.xlsx")
    ty = f("RQ3/Final_Agent_SATDs_Classification_12-28-2025.xlsx")
    for x in (ai, hu, ty):
        x["t"] = x.comment.map(clean)
        x["repo"] = x.url.str.extract(r"github\.com/([^/]+/[^/]+)/")[0]
        x["path"] = x.url.str.replace("%2F", "/").str.extract(r"/blob/[0-9a-f]+/([^#]+)")[0]
        x["vendored"] = x.path.fillna("").str.contains(r"(?:^|/)(?:vendor|node_modules|dist|build|third_party|bundle)/")
    return ai, hu, ty


def exp_b():
    ai, hu, ty = brahmi()
    topic = ty.Topic.str.strip().str.lower().map({"requirement": "REQ", "code": "C/D", "design": "C/D", "test": "TES", "documentation": "DOC"})
    res = {"ai_topics_outside_4class_pct": rd(100 * topic.isna().mean()),
           "outside_topics": ty.Topic.str.strip().str.capitalize()[topic.isna()].value_counts().to_dict(),
           "mapped_counts": topic.value_counts().to_dict()}
    d, _ = sutoyo("code_comments")
    alld = pd.concat([d] + [sutoyo(n)[0] for n in ["issues", "commit-messages", "pull-requests"]])
    k = topic.notna().values
    yt, tt, rp = topic[k].values, ty.t[k].values, ty.repo[k].values
    maj = pd.Series(yt).value_counts().index[0]
    res["type_majority_baseline"] = rd(f1_score(yt, [maj] * len(yt), average="macro"))
    for nm, tr in {"comments": d, "all4": alld}.items():
        s = tr[tr.y != "Not"]
        for kind in ["svm", "xgb"]:
            m = Model(kind).fit(s.t.values, s.y.values)
            p = m.predict(tt)
            res[f"type_{nm}_{kind}"] = {"macro_f1": ci_f1(yt, p, rp), "acc": rd((p == yt).mean()),
                                        "per_class": dict(zip(np.unique(yt), [rd(v) for v in f1_score(yt, p, average=None, labels=np.unique(yt))]))}
            if nm == "all4":
                pa, ph = m.predict(ai.t[~ai.vendored].drop_duplicates()), m.predict(hu.t[~hu.vendored].drop_duplicates())
                tab = pd.crosstab(np.r_[["ai"] * len(pa), ["human"] * len(ph)], np.r_[pa, ph])
                c = stats.chi2_contingency(tab)
                res[f"predicted_mix_{kind}"] = {**{i: (100 * tab.loc[i] / tab.loc[i].sum()).round(1).to_dict() for i in tab.index},
                                                "chi2_p": float(f"{c[1]:.3g}"), "cramers_v": rd(np.sqrt(c[0] / tab.values.sum()))}
    # within-AI upper reference: train on AI labels, repo-grouped CV
    p = np.empty(len(yt), dtype=object)
    for a, b in StratifiedGroupKFold(5, shuffle=True, random_state=42).split(tt, yt, rp):
        p[b] = Model("svm").fit(tt[a], yt[a]).predict(tt[b])
    res["type_trained_on_ai_repo_cv"] = ci_f1(yt, p, rp)
    show("B_type", res)
    # identification recall on validated SATD (only positives are available)
    yb = np.where(d.y == "Not", "Not", "SATD")
    mask = lambda s: MARK.sub(" ", s)
    out = {}
    for kind in ["svm", "xgb"]:
        m, mm = Model(kind).fit(d.t.values, yb), Model(kind).fit(np.array([mask(x) for x in d.t]), yb)
        for nm, x in {"ai": ai, "human": hu}.items():
            x = x.drop_duplicates("t")
            q = x.t.values
            hit = m.predict(q) == "SATD"
            hm = m.predict(np.array([mask(v) for v in q])) == "SATD"
            hb = mm.predict(np.array([mask(v) for v in q])) == "SATD"
            hasm = np.array([bool(MARK.search(v)) for v in q])
            codes, u = pd.factorize(x.repo)
            bs = []
            for _ in range(500):
                w = np.bincount(RNG.integers(0, len(u), len(u)), minlength=len(u))[codes]
                bs.append((hit * w).sum() / w.sum())
            out[f"{kind}_{nm}"] = {"n": len(x), "recall": rd(hit.mean()), "ci": [rd(v) for v in np.percentile(bs, [2.5, 97.5])],
                                   "has_marker_pct": rd(100 * hasm.mean()), "recall_with_marker": rd(hit[hasm].mean()),
                                   "recall_without_marker": rd(hit[~hasm].mean()), "recall_marker_removed": rd(hm.mean()),
                                   "recall_trained_without_markers": rd(hb.mean())}
    show("B_ident", out)


def exp_c():
    ai, hu, _ = brahmi()
    z = pd.concat([ai.assign(a=1), hu.assign(a=0)])
    z = z[~z.vendored].drop_duplicates("t").reset_index(drop=True)
    res = {"n": z.a.value_counts().to_dict(), "repos": int(z.repo.nunique())}
    L = z.t.str.split().str.len()
    u = stats.mannwhitneyu(L[z.a == 1], L[z.a == 0])
    res["words"] = {"median_ai": rd(L[z.a == 1].median()), "median_human": rd(L[z.a == 0].median()), "p": float(f"{u.pvalue:.3g}"),
                    "cliffs_delta": rd(2 * u.statistic / ((z.a == 1).sum() * (z.a == 0).sum()) - 1)}
    person = z.t.str.contains(r"(?:todo|fixme|xxx)\s*[\(\[@]\s*@?[\w-]+", case=False)
    res["names_a_person_or_ticket_pct"] = {"ai": rd(100 * person[z.a == 1].mean()), "human": rd(100 * person[z.a == 0].mean())}
    for nm, q in {"all": z, "repos_with_both": z[z.groupby("repo").a.transform("nunique") == 2].reset_index(drop=True)}.items():
        for cv, sp in {"random": StratifiedKFold(5, shuffle=True, random_state=42).split(q.t, q.a),
                       "by_repo": StratifiedGroupKFold(5, shuffle=True, random_state=42).split(q.t, q.a, q.repo)}.items():
            s = np.zeros(len(q))
            for tr, te in sp:
                s[te] = Model("svm").fit(q.t.values[tr], q.a.values[tr]).score(q.t.values[te])
            codes, uu = pd.factorize(q.repo)
            bs = []
            for _ in range(500):
                w = np.bincount(RNG.integers(0, len(uu), len(uu)), minlength=len(uu))[codes]
                if len(np.unique(q.a.values[w > 0])) == 2:
                    bs.append(roc_auc_score(q.a, s, sample_weight=w))
            res[f"auc_{nm}_{cv}"] = [rd(roc_auc_score(q.a, s)), *[rd(v) for v in np.percentile(bs, [2.5, 97.5])], len(q)]
    show("C_authorship", res)


def exp_d():
    ai, hu, _ = brahmi()
    pub = {"ai": dict(commits=34128, files=153670, comments=84131, satd=820), "human": dict(commits=46847, files=519497, comments=124204, satd=1991)}
    res = {"published": {}}
    for u in ["commits", "files", "comments"]:
        a, h = pub["ai"], pub["human"]
        rr = (a["satd"] / a[u]) / (h["satd"] / h[u])
        se = np.sqrt(1 / a["satd"] + 1 / h["satd"])
        res["published"][u] = {"ai_pct": rd(100 * a["satd"] / a[u]), "human_pct": rd(100 * h["satd"] / h[u]),
                               "rate_ratio": rd(rr), "naive_ci": [rd(rr * np.exp(-1.96 * se)), rd(rr * np.exp(1.96 * se))]}
    res["distinct_commits_with_satd_in_package"] = {"ai": int(ai.sha.nunique()), "human": int(hu.sha.nunique()),
                                                    "ai_rows": len(ai), "human_rows": len(hu)}
    A, H = ai.sha.nunique(), hu.sha.nunique()
    o = (A / (34128 - A)) / (H / (46847 - H))
    se = np.sqrt(1 / A + 1 / (34128 - A) + 1 / H + 1 / (46847 - H))
    res["commit_level_from_package"] = {"ai_pct": rd(100 * A / 34128), "human_pct": rd(100 * H / 46847), "or": rd(o),
                                        "ci": [rd(o * np.exp(-1.96 * se)), rd(o * np.exp(1.96 * se))]}
    res["vendored_pct"] = {"ai": rd(100 * ai.vendored.mean()), "human": rd(100 * hu.vendored.mean())}
    t = pd.read_excel(io.BytesIO(get(BRA + "RQ2/Track/satd_Track_Agent.xlsx")), sheet_name="Sheet1")
    t["h"] = (pd.to_datetime(t.fix_date) - pd.to_datetime(t.date)).dt.total_seconds() / 3600
    t["rm"] = t.status.eq("removed")
    f = t[t.rm & t.h.notna()]
    res["tracking"] = {"n": len(t), "removed_pct": rd(100 * t.rm.mean()), "negative_durations": int((f.h < 0).sum()),
                       "fixed_within_1h_pct": rd(100 * (f.h.between(0, 1)).mean()), "within_24h_pct": rd(100 * (f.h.between(0, 24)).mean()),
                       "median_hours": rd(f.h[f.h >= 0].median()), "distinct_fix_commits": int(f.fix_commit.nunique()),
                       "removed_rows": len(f), "largest_fix_commit_rows": int(f.fix_commit.value_counts().iloc[0]),
                       "by_agent": {k: [int(v), rd(100 * m)] for k, v, m in t.groupby("author").rm.agg(["size", "mean"]).itertuples()}}
    show("D_reanalysis", res)


if __name__ == "__main__":
    {"A": lambda: exp_a(*sys.argv[2:]), "B": exp_b, "C": exp_c, "D": exp_d}[sys.argv[1]]()
