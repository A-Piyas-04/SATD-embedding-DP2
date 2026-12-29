"""Export the mined SATD comments as a readable dataset, plus keyword-list coverage."""
import json, os
import pandas as pd
W, RAW = os.environ.get("WORK", "data/processed"), os.environ.get("RAW", "data/raw/aidev_v4")
E = pd.read_parquet(f"{W}/commits.parquet"); S = pd.read_parquet(f"{W}/satd.parquet")
E = E[E.atype.isin(["ai", "human"]) & ~E["merge"] & E.added.between(1, 10000)]
R = pd.read_parquet(f"{RAW}/repository.parquet", columns=["id", "full_name", "stars"]).rename(columns={"id": "repo_id"})
P = pd.read_parquet(f"{RAW}/pull_request.parquet", columns=["id", "html_url", "merged_at"]).rename(columns={"id": "pr_id"})
D = S[(S.strict | S.implicit) & ~S.moved].merge(E[["sha", "repo_id", "pr_id", "idx", "atype", "agent", "added"]], on="sha")
D = D.sort_values(["pr_id", "idx"], kind="stable").drop_duplicates(["repo_id", "key"]).merge(R, on="repo_id", how="left").merge(P, on="pr_id", how="left")
D["kind"] = D.strict.map({True: "explicit", False: "implicit"}); D["pr_merged"] = D.merged_at.notna()
D["commit_url"] = "https://github.com/" + D.full_name + "/commit/" + D.sha
cols = ["atype", "agent", "kind", "text", "file", "lang", "full_name", "stars", "commit_url", "html_url", "pr_merged"]
X = D[cols].rename(columns={"atype": "author_type", "full_name": "repo", "html_url": "pr_url", "lang": "language"})
X.to_csv(f"{W}/satd_ai_vs_human.csv", index=False, encoding="utf-8-sig")
c = {"rows": len(X), "by": {f"{a}_{k}": int(n) for (a, k), n in X.groupby(["author_type", "kind"]).size().items()}, "repos": int(X.repo.nunique()),
     "paper_list_finds_pct": {f"{a}_{k}": round(100 * float(v), 1) for (a, k), v in D.groupby(["atype", "kind"]).paper.mean().items()},
     "paper_list_finds_all_pct": {a: round(100 * float(v), 1) for a, v in D.groupby("atype").paper.mean().items()},
     "paper_hits_only_noisy_words_pct": round(100 * float((~S[S.paper].strict & ~S[S.paper].implicit).mean()), 1),
     "implicit_share_by_agent": {a: [round(100 * float(g.kind.eq("implicit").mean()), 1), len(g)] for a, g in D[D.atype == "ai"].groupby("agent")},
     "top_phrases": {a: g.text.str.lower().str.extract(r"(for now|placeholder|in a real|in production|simplified|not (?:yet )?implemented|(?:mock|stub|dummy|basic|naive) implementation)")[0].value_counts(normalize=True).mul(100).round(1).head(7).to_dict() for a, g in D[D.kind == "implicit"].groupby("atype")}}
json.dump(c, open(f"{W}/dataset_summary.json", "w"), indent=1); print(json.dumps(c))
