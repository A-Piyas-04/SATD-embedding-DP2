"""Second labelling round: more simple-random draws from the big low-risk stratum (C_rest), where a few hits move the estimate most.
Sizes fixed before drawing. Weights for C_rest are then recomputed over both rounds."""
from common import *
F = ROOT / "03_data/fresh2026"; O = ROOT / "03_data/blind_labels"
K = pd.read_csv(O / "KEY_do_not_show_raters.csv"); u = pd.read_csv(F / "unmatched_comments_sample.csv"); u["t"] = u.text.map(clean)
D, _ = load_aidev(); H = load_sutoyo(); H = H[H.ori].drop_duplicates("key"); h, hy = H.t.map(strip_markers), (H.y != "Not").astype(int)
R = pd.DataFrame({"a": Light("tfidf").fit(h, hy).score(u.t), "b": Light("intent").fit(h, hy).score(u.t), "c": Light("tfidf").fit(D.masked, D.y).score(u.t)})
u["risk"] = R.rank(pct=True).max(axis=1).values; N1 = {"ai": 260, "undisclosed": 120, "human_pre2022": 120}; out = []
for a, n in {"ai": 700, "undisclosed": 400, "human_pre2022": 400}.items():
    g = u[u.author_type == a]; x = g[g.risk.rank(pct=True) <= .90]; first = x.sample(N1[a], random_state=SEED)
    assert set(first.text) == set(K[(K.author_type == a) & (K.stratum == "C_rest")].text)       # same frame as round 1
    k = (K.author_type == a) & (K.stratum == "C_rest"); newW = K.loc[k, "weight"].iloc[0] * N1[a] / (N1[a] + n); K.loc[k, "weight"] = newW
    out.append(x.drop(first.index).sample(n, random_state=SEED).assign(stratum="C_rest", source="unmatched", weight=newW))
S = pd.concat(out, ignore_index=True).sample(frac=1, random_state=8).reset_index(drop=True); S["id"] = [f"D{i:04d}" for i in range(len(S))]
S["is_test"] = S.file.str.contains(r"(?:^|/)(?:tests?|__tests__|spec|e2e)(?:/|$)|[._-](?:test|spec)\.|_test\.|test_", case=False, regex=True)
pd.concat([K.assign(round=1), S.assign(round=2)], ignore_index=True).to_csv(O / "KEY_both_rounds_do_not_show_raters.csv", index=False)
b = S[["id", "language", "is_test"]].assign(comment=S.text.str.slice(0, 450).str.replace(r"\s*\n\s*", " / ", regex=True))
b.to_csv(O / "blind_sheet_round2.csv", index=False)
for i in range(5): b[i * 300:(i + 1) * 300].to_csv(O / f"round2_part{i + 1}.csv", index=False)
print(len(S))
