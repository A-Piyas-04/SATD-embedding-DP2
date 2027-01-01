"""Q2/Q3. Draw a stratified sample with known probabilities. Unmatched comments: strata by a cheap risk score, so rare debt is
over-sampled and re-weighted later. Matched comments (either list) are sampled to measure precision."""
from common import *
F = ROOT / "03_data/fresh2026"; O = ROOT / "03_data/blind_labels"
u = pd.read_csv(F / "unmatched_comments_sample.csv"); u["t"] = u.text.map(clean)
W = {k: v["weight"] for k, v in json.load(open(F / "unmatched_totals.json"))["groups"].items()} if (json := __import__("json")) else {}
D, _ = load_aidev(); H = load_sutoyo(); H = H[H.ori].drop_duplicates("key"); h, hy = H.t.map(strip_markers), (H.y != "Not").astype(int)
R = pd.DataFrame({"tfidf_human": Light("tfidf").fit(h, hy).score(u.t), "intent_human": Light("intent").fit(h, hy).score(u.t),
                  "tfidf_aidev_masked": Light("tfidf").fit(D.masked, D.y).score(u.t)})
u["risk"] = R.rank(pct=True).max(axis=1).values
N = {"ai": (110, 130, 260), "undisclosed": (50, 60, 120), "human_pre2022": (50, 60, 120)}; out = []
for a, ns in N.items():
    g = u[u.author_type == a]; q = g.risk.rank(pct=True); st = np.where(q > .98, "A_top2", np.where(q > .90, "B_2to10", "C_rest"))
    for s, n in zip(("A_top2", "B_2to10", "C_rest"), ns):
        x = g[st == s]; out.append(x.sample(n, random_state=SEED).assign(stratum=s, source="unmatched", weight=W[a] * len(x) / n))
m = pd.read_csv(F / "satd_comments.csv"); m["t"] = m.text.map(clean)
for a, k, n in [("ai", "implicit", 80), ("ai", "explicit", 40), ("undisclosed", "implicit", 40), ("undisclosed", "explicit", 20), ("human_pre2022", "implicit", 40), ("human_pre2022", "explicit", 20)]:
    x = m[(m.author_type == a) & (m.kind == k)]; out.append(x.sample(n, random_state=SEED).assign(stratum="matched", source=k, weight=len(x) / n))
S = pd.concat(out, ignore_index=True).sample(frac=1, random_state=7).reset_index(drop=True); S["id"] = [f"C{i:04d}" for i in range(len(S))]
S["is_test"] = S.file.str.contains(r"(?:^|/)(?:tests?|__tests__|spec|e2e)(?:/|$)|[._-](?:test|spec)\.|_test\.|test_", case=False, regex=True)
S.to_csv(O / "KEY_do_not_show_raters.csv", index=False)
b = S[["id", "language", "is_test"]].assign(comment=S.text.str.slice(0, 450).str.replace(r"\s*\n\s*", " / ", regex=True))
b.to_csv(O / "blind_sheet.csv", index=False)
for i in range(4): b[i * 300:(i + 1) * 300].to_csv(O / f"blind_part{i + 1}.csv", index=False)
print(len(S), S.groupby(["author_type", "source", "stratum"]).weight.agg(["size", "first"]).round(1).to_string()); print(b.sample(8, random_state=3).to_string(max_colwidth=140))
