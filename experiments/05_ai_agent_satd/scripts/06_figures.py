"""Static figures for the report (light surface, print)."""
import json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
W, O = "data/processed", "results/figures"; os.makedirs(O, exist_ok=True)
M, V, D = [json.load(open(f"{W}/{f}.json")) for f in ("measures", "validation", "dataset_summary")]
AI, HU, INK, MUT, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e4e4e4"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK, "axes.labelcolor": MUT, "xtick.color": MUT, "ytick.color": INK,
                     "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.titlelocation": "left"})
def save(f, n): f.savefig(f"{O}/{n}.png", dpi=200, bbox_inches="tight", facecolor="white"); plt.close(f)

# 1 rates by author
raw = M["raw_by_agent"]; order = ["Human", "Claude", "Jules", "Copilot", "Cursor", "Devin"]
f, ax = plt.subplots(1, 2, figsize=(6.9, 2.5), sharey=True)
for a, k, t in zip(ax, ["pct_strict", "pct_implicit"], ["Explicit: TODO, FIXME, hack, workaround", "Implicit: “for now”, “placeholder”, …"]):
    v = [raw[o][k] for o in order]
    a.barh(order, v, color=[HU if o == "Human" else AI for o in order], height=.62)
    for i, x in enumerate(v): a.text(x + .08, i, f"{x:.1f}%", va="center", color=INK, fontsize=8.5)
    a.set_title(t); a.set_xlim(0, 5.6); a.invert_yaxis() if a is ax[0] else None
    a.set_xlabel("% of commits that add at least one"); a.tick_params(length=0); a.spines["left"].set_visible(False)
f.tight_layout(w_pad=2); save(f, "fig1_rates")

# 2 adjusted odds ratios
S = M["M3_sensitivity"]; DD = V["dedup"]
rows = [("Explicit SATD", None), ("Adjusted (size, files, language, position)", M["M3_logit"]["strict"]["size_lang_pos"]),
        ("Same repository only (Mantel–Haenszel)", {"ratio": M["M1_odds_ratio"]["strict"]["mh_within_repo_or"], "ci": M["M1_odds_ratio"]["strict"]["mh_ci"]}),
        ("Same pull request only", {"ratio": M["M1c_within_pr"]["strict"]["or"], "ci": M["M1c_within_pr"]["strict"]["ci"]}),
        ("Duplicates counted once", {"ratio": DD["strict"]["or"], "ci": DD["strict"]["ci"]}),
        ("Implicit SATD", None), ("Adjusted (size, files, language, position)", M["M3_logit"]["implicit"]["size_lang_pos"]),
        ("Same repository only (Mantel–Haenszel)", {"ratio": M["M1_odds_ratio"]["implicit"]["mh_within_repo_or"], "ci": M["M1_odds_ratio"]["implicit"]["mh_ci"]}),
        ("Same pull request only", {"ratio": M["M1c_within_pr"]["implicit"]["or"], "ci": M["M1c_within_pr"]["implicit"]["ci"]}),
        ("Duplicates counted once", {"ratio": DD["implicit"]["or"], "ci": DD["implicit"]["ci"]}),
        ("Explicit or implicit", None), ("Adjusted, duplicates counted once", {"ratio": DD["explicit_or_implicit"]["or"], "ci": DD["explicit_or_implicit"]["ci"]})]
f, a = plt.subplots(figsize=(6.9, 3.5)); n = len(rows)
for i, (t, r) in enumerate(rows):
    y = n - i
    if r is None: a.text(.0063, y, t, fontweight="bold", va="center"); continue
    a.text(.0075, y, t, va="center", fontsize=8.5)
    a.plot(r["ci"], [y, y], color=AI, lw=2, solid_capstyle="round"); a.plot(r["ratio"], y, "o", color=AI, ms=7, mec="white", mew=1)
    a.text(8, y, f"{r['ratio']:.2f}  [{r['ci'][0]:.2f}, {r['ci'][1]:.2f}]", va="center", fontsize=8.5)
a.axvline(1, color=MUT, lw=1); a.set_xscale("log"); a.set_xlim(.006, 40); a.set_ylim(.3, n + .9)
a.set_xticks([.33, .5, 1, 2, 4]); a.set_xticklabels(["0.33", "0.5", "1", "2", "4"]); a.minorticks_off(); a.set_yticks([]); a.spines["left"].set_visible(False)
a.set_xlabel("Odds ratio, AI vs human commits (log scale; above 1 = more likely in AI commits)"); save(f, "fig2_odds")

# 3 coverage of the published keyword list
p = D["paper_list_finds_all_pct"]
f, a = plt.subplots(figsize=(6.9, 1.35))
a.barh(["Human", "AI agents"], [p["human"], p["ai"]], color=[HU, AI], height=.6)
for i, x in enumerate([p["human"], p["ai"]]): a.text(x + 1, i, f"{x:.0f}%", va="center")
a.set_xlim(0, 100); a.invert_yaxis(); a.tick_params(length=0); a.spines["left"].set_visible(False)
a.set_xlabel("% of detected debt comments that the 64-keyword list also finds"); save(f, "fig3_coverage")

# 4 survival inside the PR
km = M["M4_repayment"]["km_survival"]
f, a = plt.subplots(figsize=(6.9, 2.5))
for k, c, n in (("human", HU, "Human-written"), ("ai", AI, "AI-written")):
    x = [0] + [int(t) for t in km[k]]; y = [100] + [100 * v for v in km[k].values()]
    a.plot(x, y, color=c, lw=2, marker="o", ms=5, mec="white"); a.text(20.4, y[-1], f"{n}, {y[-1]:.0f}%", va="center")
a.set_ylim(0, 104); a.set_xlim(0, 25); a.set_xticks([0, 1, 2, 3, 5, 10, 15, 20]); a.grid(axis="y", color=GRID, lw=.8); a.set_axisbelow(True)
a.set_xlabel("Later commits in the same pull request"); a.set_ylabel("% of SATD still present"); save(f, "fig4_survival")

# 5 effect of the split protocol (cloud run)
if "A" in json.load(open("results/ml_results.json")):
    R = json.load(open("results/ml_results.json"))["A"]; nm = {"code_comments": "Code comments", "issues": "Issues", "commit-messages": "Commit messages", "pull-requests": "Pull requests"}
    nm = {k: v for k, v in nm.items() if k in R}
    f, ax = plt.subplots(1, 2, figsize=(6.9, 2.3), sharey=True)
    for a, task, t in zip(ax, ["ident", "type"], ["Is it SATD?", "Which type of SATD?"]):
        for i, k in enumerate(nm):
            r = R[k][task]["svm"]; x0, x1 = r["random_all"][0], r["grouped_originals"][0]
            a.plot([x1, x0], [i, i], color=GRID, lw=3, zorder=1); a.plot(x0, i, "o", color=HU, ms=8, mec="white"); a.plot(x1, i, "o", color=AI, ms=8, mec="white")
            a.text(x0 + .025, i, f"{x0:.2f}", va="center", fontsize=8.5); a.text(x1 - .025, i, f"{x1:.2f}", va="center", ha="right", fontsize=8.5)
        a.set_title(t); a.set_xlim(.2, 1.1); a.set_yticks(range(len(nm))); a.set_yticklabels(nm.values()); a.tick_params(length=0); a.set_xlabel("Macro F1"); a.spines["left"].set_visible(False)
    ax[0].set_ylim(len(nm) - .4, -.6)
    h = [plt.Line2D([], [], marker="o", ls="", color=c, ms=7) for c in (HU, AI)]
    f.legend(h, ["Random split, all rows", "Paraphrases kept together, original rows only"], loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(.5, -.1)); f.tight_layout(w_pad=2); save(f, "fig5_leakage")
print(os.listdir(O))
