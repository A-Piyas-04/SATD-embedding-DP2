"""Generate 5 publication-grade vector (PDF) + 300-DPI PNG figures for IEEEtran paper.

Reads 100% directly from verified JSON/CSV outputs in results/:
  - empirical_results.json
  - reviewer_blindness.json
  - postmerge_survival.json
  - leakage_audit.json
  - ablation_table.csv
  - taxonomy_audit.json
  - diff_context_unseeded.json (if present)

Outputs to results/figures/ (and copies PDFs to paper/figures/ for pdflatex):
  1. fig1_prevalence_inversion.{pdf,png}
  2. fig2_reviewer_and_survival.{pdf,png}
  3. fig3_leakage_collapse.{pdf,png}
  4. fig4_mide_pareto_frontier.{pdf,png}
  5. fig5_taxonomy_and_diffctx.{pdf,png}
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
FIG_DIR = RES / "figures"
PAPER_FIG_DIR = ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
PAPER_FIG_DIR.mkdir(parents=True, exist_ok=True)

# Clean IEEEtran-friendly typography & Okabe-Ito colorblind-safe palette
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
    "font.size": 8.0,
    "axes.titlesize": 8.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "legend.fontsize": 6.8,
    "axes.linewidth": 0.7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_TEAL = "#009E73"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_AMBER = "#E69F00"
C_GRAY = "#555555"
C_LIGHT = "#BBBBBB"


def save_fig(fig: plt.Figure, stem: str) -> None:
    pdf_path = FIG_DIR / f"{stem}.pdf"
    png_path = FIG_DIR / f"{stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.04)
    shutil.copy2(pdf_path, PAPER_FIG_DIR / f"{stem}.pdf")
    plt.close(fig)
    print(f"[09] Saved {pdf_path.name} & {png_path.name}", flush=True)


def make_fig1(emp: dict) -> None:
    """RQ1: Prevalence inversion forest plot + per-agent explicit vs implicit aORs."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.75), gridspec_kw={"width_ratios": [1.18, 1.0]})

    # Panel (a): Forest plot across definitions & estimators
    rows = [
        ("Explicit SATD (M3 Adj.)", emp["M3_logit"]["strict"]["size_lang_pos_test"], C_BLUE),
        ("Explicit SATD (Prod. Only)", emp["production_files_only"]["M3_logit"]["strict"]["adjusted"], C_BLUE),
        ("Explicit (Within-PR MH)", {"ratio": emp["M1c_within_pr"]["strict"]["or"], "ci": emp["M1c_within_pr"]["strict"]["ci"]}, C_SKY),
        ("Linter Suppress (Neg. Ctrl)", emp["M3_logit"]["lint_suppress"]["size_lang_pos_test"], C_GRAY),
        ("Broad Deferral (M3 Adj.)", emp["M3_logit"]["broad_deferral"]["size_lang_pos_test"], C_AMBER),
        ("Implicit SATD (M3 Adj.)", emp["M3_logit"]["implicit"]["size_lang_pos_test"], C_ORANGE),
        ("Implicit SATD (Prod. Only)", emp["production_files_only"]["M3_logit"]["implicit"]["adjusted"], C_ORANGE),
        ("Implicit (Within-PR MH)", {"ratio": emp["M1c_within_pr"]["implicit"]["or"], "ci": emp["M1c_within_pr"]["implicit"]["ci"]}, "#9E2A2B"),
    ]
    y = np.arange(len(rows))[::-1]
    ax1.axvline(1.0, color="#333333", linestyle="--", linewidth=0.8, zorder=1)
    ax1.axvspan(0.25, 1.0, color=C_BLUE, alpha=0.04, zorder=0)
    ax1.axvspan(1.0, 7.2, color=C_ORANGE, alpha=0.04, zorder=0)
    for yi, (lbl, item, col) in zip(y, rows):
        val = item["ratio"]
        lo, hi = item["ci"]
        ax1.errorbar(val, yi, xerr=[[val - lo], [hi - val]], fmt="o", color=col,
                     ecolor=col, elinewidth=1.3, capsize=2.5, markersize=4.8, zorder=3)
        ax1.text(hi * 1.06, yi, f"{val:.2f}", va="center", ha="left", fontsize=6.8, color=col, fontweight="bold")
    ax1.set_xscale("log")
    ax1.set_xlim(0.28, 7.8)
    ax1.set_xticks([0.3, 0.5, 1.0, 2.0, 4.0])
    ax1.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.1f"))
    ax1.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax1.set_yticks(y)
    ax1.set_yticklabels([r[0] for r in rows])
    ax1.set_xlabel("Odds Ratio (AI vs. Human, log scale, 95% CI)")
    ax1.set_title("(a) Explicit vs. Implicit SATD Inversion (n=84,418)")
    ax1.text(0.32, 0.15, "← Less in AI", fontsize=6.5, color=C_BLUE, alpha=0.85)
    ax1.text(1.15, 0.15, "More in AI →", fontsize=6.5, color=C_ORANGE, alpha=0.85)

    # Panel (b): Per-agent adjusted ORs (strict vs implicit)
    agents = ["Jules", "Cursor", "Claude", "Copilot", "Devin"]
    y2 = np.arange(len(agents))[::-1]
    off = 0.16
    ax2.axvline(1.0, color="#333333", linestyle="--", linewidth=0.8, zorder=1)
    for idx, ag in enumerate(agents):
        s_it = emp["M3_by_agent"]["strict"][ag]
        i_it = emp["M3_by_agent"]["implicit"][ag]
        yi = y2[idx]
        ax2.errorbar(s_it["ratio"], yi + off,
                     xerr=[[s_it["ratio"] - s_it["ci"][0]], [s_it["ci"][1] - s_it["ratio"]]],
                     fmt="s", color=C_BLUE, ecolor=C_BLUE, elinewidth=1.2, capsize=2.2, markersize=4.4,
                     label="Explicit SATD" if idx == 0 else None, zorder=3)
        ax2.errorbar(i_it["ratio"], yi - off,
                     xerr=[[i_it["ratio"] - i_it["ci"][0]], [i_it["ci"][1] - i_it["ratio"]]],
                     fmt="o", color=C_ORANGE, ecolor=C_ORANGE, elinewidth=1.2, capsize=2.2, markersize=4.8,
                     label="Implicit SATD" if idx == 0 else None, zorder=3)
        ax2.text(i_it["ci"][1] * 1.07, yi - off, f"{i_it['ratio']:.2f}", va="center", ha="left",
                 fontsize=6.5, color=C_ORANGE, fontweight="bold")
    ax2.set_xscale("log")
    ax2.set_xlim(0.18, 9.2)
    ax2.set_xticks([0.25, 0.5, 1.0, 2.0, 4.0])
    ax2.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
    ax2.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax2.set_yticks(y2)
    ax2.set_yticklabels(agents)
    ax2.set_xlabel("Adjusted Odds Ratio vs. Human (M3, 95% CI)")
    ax2.set_title("(b) Agent Heterogeneity (Devin Outlier)")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92)

    fig.tight_layout(w_pad=1.6)
    save_fig(fig, "fig1_prevalence_inversion")


def make_fig2(emp: dict, rb: dict, pm: dict) -> None:
    """RQ2 & RQ3: Reviewer Blindness, In-PR KM Survival, and ~16-Month Live HEAD Fate."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.16, 2.85), gridspec_kw={"width_ratios": [1.08, 1.04, 1.04]})

    # Panel (a): Reviewer Blindness & Actionability
    pa = rb["part_a_pr_level"]["all_ai_agent_prs"]["by_category"]
    pb_prod = rb["part_b_file_level"]["production_files_only"]["crude_implicit_vs_explicit"]["human_debt_strict_on_file"]
    pc_exp = rb["part_c_review_triggers_removal"]["explicit_ai_satd"]["with_followup_commits"]["commented_on_file_vs_not"]
    pc_imp = rb["part_c_review_triggers_removal"]["implicit_ai_satd"]["with_followup_commits"]["commented_on_file_vs_not"]

    cats = ["Human\nReview", "Prod. File\nDebt Flag", "Rem.\n(No Rev.)", "Rem.\n(Rev.)"]
    exp_vals = [pa["explicit_only"]["human_review_pct"], pb_prod["g2_pct"], pc_exp["g2_pct"], pc_exp["g1_pct"]]
    imp_vals = [pa["implicit_only"]["human_review_pct"], pb_prod["g1_pct"], pc_imp["g2_pct"], pc_imp["g1_pct"]]
    x = np.arange(len(cats))
    w = 0.36
    b1 = ax1.bar(x - w/2, exp_vals, width=w, color=C_BLUE, label="AI Explicit")
    b2 = ax1.bar(x + w/2, imp_vals, width=w, color=C_ORANGE, label="AI Implicit")
    for bars, col in [(b1, C_BLUE), (b2, C_ORANGE)]:
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=5.9, color=col, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=6.4)
    ax1.set_ylim(0, 92)
    ax1.set_ylabel("Percentage (%)")
    ax1.set_title("(a) Reviewer Blindness & Lift")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.4)

    # Panel (b): In-PR Kaplan-Meier survival across follow-up commits
    ts = [0, 1, 2, 3, 5, 10, 15, 20]
    def _km_series(d):
        return [1.0] + [d[str(t)] for t in ts[1:]]
    km_ai_exp = _km_series(emp["M4_repayment"]["explicit"]["km_survival"]["ai"])
    km_hu_exp = _km_series(emp["M4_repayment"]["explicit"]["km_survival"]["human"])
    km_ai_imp = _km_series(emp["M4_repayment"]["implicit"]["km_survival"]["ai"])
    ax2.plot(ts, [v*100 for v in km_hu_exp], marker="^", markersize=3.5, lw=1.4, color=C_GRAY, linestyle="--", label="Human Explicit")
    ax2.plot(ts, [v*100 for v in km_ai_imp], marker="o", markersize=3.8, lw=1.6, color=C_ORANGE, label="AI Implicit")
    ax2.plot(ts, [v*100 for v in km_ai_exp], marker="s", markersize=3.6, lw=1.6, color=C_BLUE, label="AI Explicit")
    ax2.set_xlabel("Follow-up Commits in PR")
    ax2.set_ylabel("Unremoved SATD (%)")
    ax2.set_ylim(20, 104)
    ax2.set_xlim(-0.5, 20.8)
    ax2.set_title("(b) In-PR Survival (HR=0.69)")
    ax2.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=6.3)
    ax2.grid(axis="y", linestyle=":", alpha=0.45)

    # Panel (c): ~16-month live GitHub HEAD fate (n=292 reachable repos)
    sb = pm["status_breakdown"]
    grps = ["AI\nExplicit", "AI\nImplicit", "Human\nSATD"]
    keys = ["ai_explicit", "ai_implicit", "human"]
    surv_p, rem_p, del_p, cond_p = [], [], [], []
    for k in keys:
        d = sb[k]
        tot = d["SURVIVED"] + d["REMOVED_FILE_EXISTS"] + d["FILE_DELETED_OR_RENAMED"]
        surv_p.append(100 * d["SURVIVED"] / tot)
        rem_p.append(100 * d["REMOVED_FILE_EXISTS"] / tot)
        del_p.append(100 * d["FILE_DELETED_OR_RENAMED"] / tot)
        cond_p.append(100 * d["SURVIVED"] / (d["SURVIVED"] + d["REMOVED_FILE_EXISTS"]))
    x3 = np.arange(len(grps))
    ax3.bar(x3, surv_p, width=0.52, color=C_ORANGE, label="Survived")
    ax3.bar(x3, rem_p, width=0.52, bottom=surv_p, color=C_TEAL, label="Removed")
    ax3.bar(x3, del_p, width=0.52, bottom=np.array(surv_p)+np.array(rem_p), color=C_LIGHT, label="File Del.")
    for xi, (sp, dp, cp) in enumerate(zip(surv_p, del_p, cond_p)):
        ax3.text(xi, sp/2, f"{sp:.0f}%", ha="center", va="center", fontsize=6.5, color="white", fontweight="bold")
        ax3.text(xi, 100 - dp/2, f"{dp:.0f}%", ha="center", va="center", fontsize=6.3, color="#222222")
        ax3.text(xi, 102.0, f"cond.\n{cp:.1f}%", ha="center", va="bottom", fontsize=5.9, color="#222222", fontweight="bold")
    ax3.set_xticks(x3)
    ax3.set_xticklabels(grps, fontsize=6.8)
    ax3.set_ylim(0, 123)
    ax3.set_ylabel("Share of Merged Items (%)")
    ax3.set_title("(c) Post-Merge HEAD (~16 mo)")
    ax3.legend(loc="upper center", bbox_to_anchor=(0.48, -0.22), ncol=3, columnspacing=0.6, handletextpad=0.3, frameon=False, fontsize=6.0)

    fig.tight_layout(w_pad=1.2)
    save_fig(fig, "fig2_reviewer_and_survival")


def make_fig3(la: dict) -> None:
    """RQ4: 4-Artifact Paraphrase Leakage Collapse (Random vs Grouped+Aug vs Grouped No-Aug)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.65), sharey=True)
    arts = ["code_comments", "issues", "commit-messages", "pull-requests"]
    labels = ["Comments", "Issues", "Commits", "PRs"]
    x = np.arange(len(arts))
    w = 0.25

    for ax, model_key, title in [
        (ax1, "bge_small_xgb", "(a) Frozen BGE-Small + XGBoost (Categorization)"),
        (ax2, "tfidf_svm", "(b) TF-IDF + Linear SVM (Categorization)"),
    ]:
        r_all = [la["artifacts"][a]["tasks"]["categorization"]["models"][model_key]["random_all"]["macro_f1"] for a in arts]
        g_aug = [la["artifacts"][a]["tasks"]["categorization"]["models"][model_key]["grouped_originals"]["macro_f1"] for a in arts]
        g_noa = [la["artifacts"][a]["tasks"]["categorization"]["models"][model_key]["grouped_originals_no_aug"]["macro_f1"] for a in arts]

        b1 = ax.bar(x - w, r_all, width=w, color=C_LIGHT, edgecolor="#666666", linewidth=0.5, label="Random Split (Leaked)")
        b2 = ax.bar(x, g_aug, width=w, color=C_BLUE, label="Family-Grouped + AugGPT")
        b3 = ax.bar(x + w, g_noa, width=w, color=C_TEAL, label="Family-Grouped (No Aug)")
        for bars, fmt_col in [(b1, "#444444"), (b2, C_BLUE), (b3, C_TEAL)]:
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=6.0, color=fmt_col, fontweight="bold")
        for xi, (ra, ga) in enumerate(zip(r_all, g_aug)):
            ax.annotate("", xy=(xi, ga + 0.075), xytext=(xi - w, ra - 0.02),
                        arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=0.9, alpha=0.8))
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylim(0.30, 1.10)
        ax.set_title(title)
        ax.grid(axis="y", linestyle=":", alpha=0.45)

    ax1.set_ylabel("Macro-F1 (5-Fold CV)")
    handles, leg_labels = ax1.get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="lower center", bbox_to_anchor=(0.52, -0.02), ncol=3, frameon=True, framealpha=0.95, fontsize=6.9)
    fig.tight_layout(rect=[0, 0.09, 1, 1], w_pad=1.0)
    save_fig(fig, "fig3_leakage_collapse")


def make_fig4(ab: pd.DataFrame) -> None:
    """RQ5: MIDE Pareto Frontier (FPR vs AI Implicit Recall) + Zero-Shot Benchmark Comparison."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.80), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel (a): FPR vs AIDev AI Implicit Recall Pareto curve
    sub_bge_lr = ab[ab["variant"].isin(["bge_lr_ori_p0.00", "bge_lr_ori_p0.25", "bge_lr_ori_p0.50", "bge_lr_ori_p0.75", "bge_lr_ori_p1.00"])]
    sub_mide = ab[ab["variant"].isin(["mide_np_dense_tri_fpr03", "mide_np_dense_tri_fpr05", "mide_np_dense_tri_fpr08"])].sort_values("sut_fpr")
    base_pts = [
        ("tfidf_svm_ori_p0.00", "TF-IDF SVM", C_GRAY, "s", (6, 1)),
        ("bge_xgb_wit_p0.00", "BGE+XGB", C_SKY, "D", (6, -1)),
        ("minilm_xgb_wit_p0.00", "MiniLM+XGB", C_PURPLE, "^", (6, -9)),
        ("tfidf_svm_wit_p1.00", "TF-IDF (p=1)", C_GRAY, "v", (-26, 7)),
    ]
    ax1.plot(sub_bge_lr["sut_fpr"]*100, sub_bge_lr["aidev_ai_imp_rec"]*100, color=C_AMBER, linestyle="--", marker="o", markersize=4.0, lw=1.2, label="BGE-LR Dropout (p=0→1)")
    ax1.plot(sub_mide["sut_fpr"]*100, sub_mide["aidev_ai_imp_rec"]*100, color=C_ORANGE, marker="*", markersize=8.0, lw=1.8, label="MIDE-Dual Tri (Ours)")
    mide_offsets = [(7, -4), (7, -2), (-10, 8)]
    for (_, r), off in zip(sub_mide.iterrows(), mide_offsets):
        lbl = f"F1={r['sut_macro_f1']:.2f}"
        ax1.annotate(lbl, (r["sut_fpr"]*100, r["aidev_ai_imp_rec"]*100),
                     xytext=off, textcoords="offset points", fontsize=6.2, color=C_ORANGE, fontweight="bold")
    for vname, lbl, col, mk, offset in base_pts:
        row = ab[ab["variant"] == vname].iloc[0]
        ax1.scatter(row["sut_fpr"]*100, row["aidev_ai_imp_rec"]*100, color=col, marker=mk, s=34, zorder=4)
        ax1.annotate(lbl, (row["sut_fpr"]*100, row["aidev_ai_imp_rec"]*100),
                     xytext=offset, textcoords="offset points", fontsize=6.2, color=col)
    ax1.set_xlabel("Human Not-SATD False Positive Rate (%)")
    ax1.set_ylabel("Zero-Shot AI Implicit SATD Recall (%)")
    ax1.set_xlim(0, 19.5)
    ax1.set_ylim(0, 86)
    ax1.set_title("(a) Zero-Shot Pareto Frontier (Sutoyo → AIDev)")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92)
    ax1.grid(linestyle=":", alpha=0.45)

    # Panel (b): Grouped comparison bar chart across 4 slices
    sel = [
        ("tfidf_svm_ori_p0.00", "TF-IDF\nSVM", C_GRAY),
        ("bge_xgb_wit_p0.00", "BGE\n+XGB", C_SKY),
        ("mide_np_dense_tri_fpr03", "MIDE\n(3% FPR)", C_AMBER),
        ("mide_np_dense_tri_fpr05", "MIDE\n(5% FPR)", C_ORANGE),
    ]
    metrics = [
        ("brahmi_ai_no_mark_rec", "Brahmi AI\nNo-Marker"),
        ("aidev_ai_imp_rec", "AIDev AI\nImplicit"),
        ("aidev_ai_exp_rec", "AIDev AI\nExplicit"),
        ("sut_macro_f1", "Sutoyo\nMacro-F1"),
    ]
    x2 = np.arange(len(metrics))
    w2 = 0.19
    for idx, (vname, lbl, col) in enumerate(sel):
        row = ab[ab["variant"] == vname].iloc[0]
        vals = [row[m]*100 for m, _ in metrics]
        bars = ax2.bar(x2 + (idx - 1.5)*w2, vals, width=w2, color=col, label=lbl.replace("\n", " "))
        if idx in (0, 3):
            for bar in bars:
                h = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width()/2, h + 1.5, f"{h:.0f}", ha="center", va="bottom", fontsize=5.8, color=col, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([m[1] for m in metrics], fontsize=6.6)
    ax2.set_ylim(0, 120)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.set_ylabel("Recall / Macro-F1 (×100)")
    ax2.set_title("(b) Baselines vs. MIDE-Dual Tri")
    ax2.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.92, fontsize=6.1)
    ax2.grid(axis="y", linestyle=":", alpha=0.45)

    fig.tight_layout(w_pad=1.2)
    save_fig(fig, "fig4_mide_pareto_frontier")


def make_fig5(tax: dict, emp: dict, dc: dict | None) -> None:
    """RQ1/RQ5: Out-of-Taxonomy AI SATD (Brahmi n=525) & Production Diff-Shortcut Co-occurrence."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.55), gridspec_kw={"width_ratios": [1.12, 1.0]})

    # Panel (a): Brahmi n=525 topic mix (Classic 4-class vs Out-of-4-class)
    cl = tax["brahmi_out_of_taxonomy"]["classic_4class_maldonado_sutoyo"]
    oo = tax["brahmi_out_of_taxonomy"]["out_of_4class_categories"]
    items = [
        ("Code/Design (C/D)", cl["C/D_combined"]["pct"], C_BLUE),
        ("Requirement (REQ)", cl["REQ"]["pct"], C_BLUE),
        ("Test (TES)", cl["TES"]["pct"], C_BLUE),
        ("Documentation (DOC)", cl["DOC"]["pct"], C_BLUE),
        ("Defect*", oo["Defect"]["pct"], C_ORANGE),
        ("Infra & Pipeline*", oo["Infrastructure and Pipeline"]["pct"], C_ORANGE),
        ("Compatibility*", oo["Compatibility"]["pct"], C_ORANGE),
        ("Dependency*", oo["Dependency"]["pct"], C_ORANGE),
        ("Security / Other*", oo["Security"]["pct"] + oo["Unclassified"]["pct"], C_ORANGE),
    ]
    y = np.arange(len(items))[::-1]
    vals = [it[1] for it in items]
    cols = [it[2] for it in items]
    ax1.barh(y, vals, color=cols, height=0.68)
    for yi, v, c in zip(y, vals, cols):
        ax1.text(v + 0.6, yi, f"{v:.1f}%", va="center", ha="left", fontsize=6.5, color=c, fontweight="bold")
    ax1.axhline(4.5, color="#444444", linestyle="--", linewidth=0.8)
    ax1.text(20.5, 5.1, "Classic 4-Class\n(69.9%)", fontsize=6.5, color=C_BLUE, fontweight="bold", ha="center")
    ax1.text(20.5, 1.7, "*Out-of-Taxonomy\n(30.1%)", fontsize=6.5, color=C_ORANGE, fontweight="bold", ha="center")
    ax1.set_yticks(y)
    ax1.set_yticklabels([it[0] for it in items], fontsize=6.8)
    ax1.set_xlim(0, 39)
    ax1.set_xlabel("Share of Hand-Labeled AI SATD (%, n=525)")
    ax1.set_title("(a) AI SATD Taxonomy Gap (Brahmi et al.)")

    # Panel (b): Stripped-code diff shortcut co-occurrence in Production Files
    g = emp["code_diff_shortcut_cooccurrence"]["production_files_only"]["groups"]
    grps = [
        ("Unseeded\nHuman", g["unseeded_human"]),
        ("Unseeded\nAI", g["unseeded_ai"]),
        ("Human\nExplicit", g["human_explicit"]),
        ("AI\nExplicit", g["ai_explicit"]),
        ("AI\nImplicit", g["ai_implicit"]),
    ]
    x = np.arange(len(grps))
    dummy = [d["ctx_dummy_return_pct"] for _, d in grps]
    mock = [d["ctx_mock_hardcode_pct"] for _, d in grps]
    stub = [d["ctx_stub_body_pct"] for _, d in grps]
    tot = [d["ctx_any_shortcut_pct"] for _, d in grps]

    ax2.bar(x, dummy, width=0.55, color=C_ORANGE, label="Dummy Return")
    ax2.bar(x, mock, width=0.55, bottom=dummy, color=C_AMBER, label="Mock / Hardcode")
    ax2.bar(x, stub, width=0.55, bottom=np.array(dummy)+np.array(mock), color=C_PURPLE, label="Stub Body")
    for xi, (t, d_v, m_v, s_v) in enumerate(zip(tot, dummy, mock, stub)):
        top = max(t, d_v + m_v + s_v)
        ax2.text(xi, top + 0.45, f"{t:.1f}%", ha="center", va="bottom", fontsize=6.6,
                 color=C_ORANGE if xi == 4 else "#333333", fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels([it[0] for it in grps], fontsize=6.7)
    ax2.set_ylim(0, 15.8)
    ax2.set_ylabel("Comments Followed by Code Shortcut (%)")
    ax2.set_title("(b) Stripped-Code Shortcuts (Prod. Files)")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.3)
    ax2.grid(axis="y", linestyle=":", alpha=0.45)

    fig.tight_layout(w_pad=1.2)
    save_fig(fig, "fig5_taxonomy_and_diffctx")


def main() -> None:
    emp = json.loads((RES / "empirical_results.json").read_text())
    rb = json.loads((RES / "reviewer_blindness.json").read_text())
    pm = json.loads((RES / "postmerge_survival.json").read_text())
    la = json.loads((RES / "leakage_audit.json").read_text())
    tax = json.loads((RES / "taxonomy_audit.json").read_text())
    ab = pd.read_csv(RES / "ablation_table.csv")
    dc_path = RES / "diff_context_unseeded.json"
    dc = json.loads(dc_path.read_text()) if dc_path.exists() else None

    make_fig1(emp)
    make_fig2(emp, rb, pm)
    make_fig3(la)
    make_fig4(ab)
    make_fig5(tax, emp, dc)
    print("[09] All 5 publication figures generated cleanly!", flush=True)


if __name__ == "__main__":
    main()
