"""Figures for the report."""
import json, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common import *
G = ROOT / "07_figures"; R = ROOT / "05_results"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False, "savefig.dpi": 200, "savefig.bbox": "tight"})
BL, OR, GR = "#2a6fbb", "#d9722e", "#8a8f98"; NM = {"tfidf": "Word features", "intent": "MIDE's hand-made\nfeatures only", "emb": "RoBERTa\nembedding", "emb+intent": "MIDE-style\n(embedding + features)", "ft": "Fine-tuned\nRoBERTa"}
# 1 circularity
q = pd.read_csv(R / "q1_summary.csv"); q = q[(q.family == "all") & (q.scene == "human")].pivot(index="model", columns="cond", values="recall_at_5fpr") * 100
o = [m for m in NM if m in q.index]; q = q.loc[o]; f, a = plt.subplots(figsize=(10.5, 4.4)); x = np.arange(len(q))
for d, c, k, l in ((-.19, BL, "raw", "Defining phrase visible"), (.19, OR, "masked", "Defining phrase hidden")):
    b = a.bar(x + d, q[k], .36, color=c, label=l); a.bar_label(b, fmt="%.0f%%", padding=2)
a.set_xticks(x, [NM[m] for m in o]); a.set_ylabel("Implicit debt found (%)"); a.set_ylim(0, 62); a.legend(frameon=False, loc="upper right"); a.set_title("Hiding the defining phrases removes much of the detection\n(trained on human comments, 5% of length-matched controls flagged)", loc="left", fontsize=12); f.savefig(G / "fig1_circularity.png"); plt.close(f)
# 2 missed debt
z = json.load(open(R / "q2_missed_debt.json"))["final"]; f, a = plt.subplots(figsize=(8, 3.2)); L = ["AI-disclosed commits, 2026", "Other commits, 2026", "Human commits, 2020-21"]
for i, k in enumerate(("ai", "undisclosed", "human_pre2022")):
    v = [100 * z[k]["missed_share_of_all_SATD"][0], *[100 * t for t in z[k]["missed_share_repo_clustered_interval"]]]; a.plot(v[1:], [i, i], color=(OR if i == 0 else GR), lw=4, solid_capstyle="round"); a.plot(v[0], i, "o", ms=10, color=(OR if i == 0 else GR)); a.text(v[0], i - .22, f"{v[0]:.0f}%", ha="center")
a.set_yticks(range(3), L); a.invert_yaxis(); a.set_xlim(0, 100); a.set_ylim(2.5, -.6); a.set_xlabel("Share of all debt comments that NEITHER phrase list finds (%, 95% interval)"); a.set_title("Both lists miss most of the debt in AI code (AI-labelled, provisional)", loc="left", fontsize=12); f.savefig(G / "fig2_missed_debt.png"); plt.close(f)
# 3 replication
E = [("Explicit, AIDev 2025", .50, .40, .62, GR), ("Explicit, fresh 2026", .69, .52, .91, BL), ("Implicit, AIDev 2025", 2.45, 1.91, 3.14, GR), ("Implicit, fresh 2026", 1.09, .73, 1.65, OR)]
f, a = plt.subplots(figsize=(8, 3)); a.axvline(1, color="#444", lw=1)
for i, (l, m, lo, hi, c) in enumerate(E): a.plot([lo, hi], [i, i], color=c, lw=3); a.plot(m, i, "o", ms=9, color=c); a.text(4.2, i, f"{m:.2f} [{lo:.2f}, {hi:.2f}]", va="center")
a.set_yticks(range(4), [e[0] for e in E]); a.invert_yaxis(); a.set_xscale("log"); a.set_xticks([.5, 1, 2, 3], ["0.5", "1", "2", "3"]); a.minorticks_off(); a.set_xlim(.35, 4); a.set_xlabel("Adjusted odds ratio, AI vs other commits (1 = no difference)"); a.set_title("The 'more implicit debt' result does not repeat on fresh commits", loc="left", fontsize=12); f.savefig(G / "fig3_replication.png"); plt.close(f)
# 4 leakage
s = pd.read_csv(R / "q5_summary.csv"); s = s[s.train_aug]; f, ax = plt.subplots(1, s.artifact.nunique(), figsize=(9, 3.6), sharey=True); MM = {"tfidf": "Word features", "emb": "RoBERTa embedding + LR", "emb_xgb": "RoBERTa embedding + XGBoost", "ft": "Fine-tuned RoBERTa"}
for a, (n, g) in zip(np.atleast_1d(ax), s.groupby("artifact")):
    for i, (m, l) in enumerate(MM.items()):
        u = g[g.model == m]
        if not len(u): continue
        r0 = u[(u.split == "random") & (u.scored_on == "all rows")].macro_f1; r1 = u[(u.split == "grouped") & (u.scored_on == "originals only")].macro_f1
        if len(r0) and len(r1): r0, r1 = r0.iloc[0], r1.iloc[0]; a.plot([r1, r0], [i, i], color="#cfd3d8", lw=4, zorder=1); a.plot(r0, i, "o", ms=9, color=GR); a.plot(r1, i, "o", ms=9, color=OR); a.text(r0, i - .24, f"{r0:.2f}", ha="center"); a.text(r1, i - .24, f"{r1:.2f}", ha="center")
    a.set_title(n.replace("-", " ").capitalize(), loc="left", fontsize=11); a.set_xlim(.15, 1.05); a.set_xlabel("Macro F1, type of debt"); a.set_ylim(3.5, -.6)
np.atleast_1d(ax)[0].set_yticks(range(4), MM.values()); f.suptitle("Scores with leaked paraphrases (grey) and without (orange)", x=.02, ha="left", fontsize=12); f.tight_layout(); f.savefig(G / "fig4_leakage.png"); plt.close(f)
# 5 blind test
b = pd.read_csv(R / "q3_blind_test_with_ft.csv"); b = b[b.model != "length only"]; f, a = plt.subplots(figsize=(8, 5.2)); C = {"human comments": GR, "AIDev, phrases visible": BL, "AIDev, phrases hidden": OR}; y0 = 0; T = []
for m in NM:
    for t, c in C.items():
        r = b[(b.model == m) & (b.trained_on == t)].iloc[0]; a.plot([r.lo, r.hi], [y0, y0], color=c, lw=3); a.plot(r.auc, y0, "o", color=c, ms=8, label=("Trained on " + t) if m == "tfidf" else None); y0 += 1
    T.append(y0 - 2); y0 += 1
a.set_yticks(T, [NM[m] for m in NM]); a.invert_yaxis(); a.axvline(.5, color="#444", lw=1); a.text(.5, -1.1, "guessing", ha="center", fontsize=9); a.set_xlim(.45, .92); a.set_xlabel("ROC-AUC on debt that no phrase list found (36 debt comments, 95% interval)"); a.legend(frameon=False, loc="upper center", bbox_to_anchor=(.45, -.13), ncol=3, fontsize=9)
a.set_title("On debt outside the lists, every detector is weak and none clearly wins", loc="left", fontsize=12, pad=16); f.savefig(G / "fig5_blind_test.png"); plt.close(f)
