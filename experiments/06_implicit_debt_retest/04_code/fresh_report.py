"""fresh_replication.json -> fresh_replication.md"""
import json, os
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "05_results")
o = json.load(open(f"{R}/fresh_replication.json")); e0 = o["earlier"]
f = lambda v, c: f"{v:.2f} [{c[0]:.2f}, {c[1]:.2f}]"
a, h, u = o["ai_vs_undisclosed_2026"], o["ai_vs_human_pre2022"], o["undisclosed_2026_vs_human_pre2022"]
W = ["# Fresh replication on 2026 commits", "",
     f"{o['repos']} repositories kept of {o['n_repos_tried']} tried ({o['status']}). Commits: {o['commits']}. Agents: {o['agents']}. Bulk commits excluded: {o['bulk_excluded']}.",
     "Rules were fixed first: see `03_data/fresh2026/PROTOCOL.md`, including two authorship-detector amendments made before any SATD count was viewed.",
     "", "Odds ratios above 1 mean the first group adds that kind of SATD more often. Brackets are 95% CIs.", "",
     "| Outcome | Measure | Earlier (AIDev, 2025) | AI vs undisclosed (2026) | AI 2026 vs human pre-2022 | Undisclosed 2026 vs human pre-2022 |", "|---|---|---|---|---|---|"]
for y in ("explicit", "implicit"):
    E = e0[y]; p = lambda c: "% vs ".join(f"{c[y]['pct'][g]:.2f}" for g in c["groups"]) + "%"
    W.append(f"| {y} | commits with >= 1 | {E['pct'][0]:.2f}% vs {E['pct'][1]:.2f}% | {p(a)} | {p(h)} | {p(u)} |")
    W.append(f"| {y} | crude OR | {f(E['crude_or'], E['crude_ci'])} | " + " | ".join(f(c[y]["crude_or"], c[y]["crude_ci"]) for c in (a, h, u)) + " |")
    W.append(f"| {y} | within-repo MH OR | {f(E['mh_or'], E['mh_ci'])} | " + " | ".join(f(c[y]["mh_or"], c[y]["mh_ci"]) for c in (a, h, u)) + " |")
    W.append(f"| {y} | MH OR, repo-bootstrap CI | - | " + " | ".join(f(c[y]["mh_or"], c[y]["mh_ci_repo_bootstrap"]) for c in (a, h, u)) + " |")
    W.append(f"| {y} | **adjusted OR** | {f(E['adjusted']['ratio'], E['adjusted']['ci'])} | " + " | ".join(f"**{f(c[y]['adjusted']['or'], c[y]['adjusted']['ci'])}**" for c in (a, h, u)) + " |")
W += ["", "Adjusted = logistic regression on group, log added lines, log files and language, repo-clustered errors. The earlier model also had position in the PR, which git history does not give.", "",
      f"Verdict by the pre-set criterion (AI vs undisclosed, adjusted CI excludes 1 on the earlier side): explicit **{'replicated' if o['replicated']['explicit'] else 'NOT replicated'}**, implicit **{'replicated' if o['replicated']['implicit'] else 'NOT replicated'}**.", "",
      "## Influence and sensitivity", "", "| Check | explicit | implicit |", "|---|---|---|"]
for n, c in (("vs undisclosed", a), ("vs pre-2022", h)):
    W.append(f"| MH OR range, leave one repo out ({n}) | " + " | ".join(f"{c[y]['leave_one_repo_out_mh_range'][0]:.2f} to {c[y]['leave_one_repo_out_mh_range'][1]:.2f} (most influential: {c[y]['most_influential_repo'][0]})" for y in ("explicit", "implicit")) + " |")
    for k, t in (("adjusted_without_5_largest_repos", "without the 5 largest repos"), ("adjusted_without_top10_event_repos", "without the 10 repos with most SATD commits (post hoc)"), ("adjusted_plus_comments", "also adjusted for number of comments")):
        W.append(f"| Adjusted OR {t} ({n}) | " + " | ".join(f(c[y][k]["or"], c[y][k]["ci"]) for y in ("explicit", "implicit")) + " |")
for k, t in (("sensitivity_no_review_bot", "without review-bot trailers (vs undisclosed)"), ("sensitivity_agent_is_author_only", "agent is the commit author (vs undisclosed)")):
    W.append(f"| Adjusted OR, {t} | " + " | ".join(f(o[k][y]["or"], o[k][y]["ci"]) for y in ("explicit", "implicit")) + " |")
for n, c in (("vs undisclosed", a), ("vs pre-2022", h)):
    W.append(f"| Adjusted OR range, dropping each of the 10 repos with most events in turn ({n}) | " + " | ".join("{:.2f} to {:.2f}".format(*c[y]["adjusted_leave_one_out_top10_event_repos"]) for y in ("explicit", "implicit")) + " |")
z = o["posthoc_without_azure_sdk_for_go"]
for k, n in (("undisclosed", "vs undisclosed"), ("human_pre2022", "vs pre-2022")):
    W.append(f"| Post hoc: adjusted OR without azure-sdk-for-go ({n}) | " + " | ".join(f(z[k][y]["adjusted"]["or"], z[k][y]["adjusted"]["ci"]) for y in ("explicit", "implicit")) + " |")
    W.append(f"| Post hoc: MH OR without azure-sdk-for-go, repo-bootstrap CI ({n}) | " + " | ".join(f(z[k][y]["mh_or"], z[k][y]["mh_ci_repo_bootstrap"]) for y in ("explicit", "implicit")) + " |")
W += ["", "Most 'placeholder for' matches are generated text in azure-sdk-for-go ('placeholder for future optional parameters'), a lexicon false positive. This was found after seeing the results, so the main table keeps that repo and the check above is labelled post hoc."]
W += ["", "## By agent (vs undisclosed commits in the same repos)", "", "| Agent | commits | repos | explicit % | implicit % | explicit aOR | implicit aOR |", "|---|---|---|---|---|---|---|"]
for k, g in sorted(o["by_agent"].items(), key=lambda x: -x[1]["commits"]):
    c = lambda y: f(g["adj_" + y]["or"], g["adj_" + y]["ci"]) if g.get("adj_" + y) else "-"
    W.append(f"| {k} | {g['commits']} | {g['repos']} | {g['pct_explicit']:.2f} | {g['pct_implicit']:.2f} | {c('explicit')} | {c('implicit')} |")
W += ["", "## Density", "", "| Group | explicit per kLOC | implicit per kLOC | median added lines | comment blocks per added line |", "|---|---|---|---|---|"]
for g in ("ai", "undisclosed", "human_pre2022"):
    c = a if g != "human_pre2022" else h
    W.append(f"| {g} | {c['explicit']['per_kloc'][g]:.3f} | {c['implicit']['per_kloc'][g]:.3f} | {o['median_added'][g]:.0f} | {o['comments_per_added_line'][g]:.3f} |")
W += ["", "## Most frequent terms (first match per comment block)", ""] + [f"- {k.replace('|', ', ')}: " + ", ".join(f"{t} {n}" for t, n in v) for k, v in o["top_terms"].items()]
W += ["", "## Limits", "",
      "- `undisclosed` is not a human label. Hidden AI use pulls AI-vs-undisclosed odds ratios toward 1.",
      "- The pre-2022 group is free of agents but differs in era: developers, code age, project stage and comment habits. Era and AI cannot be separated in that comparison.",
      "- The frame holds only repos where experiment 05 found at least one SATD comment, so these are new commits, not new projects.",
      "- Squash merges credit a whole PR to `ai` if any co-author was an agent. Such commits are larger; the size terms only partly correct this.",
      "- AI disclosure wording varies by project; a manual look at 3 repos still found a few free-text disclosures left in `undisclosed` (about 1% in pytorch).",
      "- Default branch only, so SATD fixed before merge is invisible. AIDev looked at PR commits, so the unit differs.",
      "- The lexicons are the earlier ones and no labels were checked by hand here. Precision on 2026 text is unknown.",
      "- Agents differ a lot by repository; per-agent rows are descriptive and have no multiple-testing correction."]
open(f"{R}/fresh_replication.md", "w").write("\n".join(W) + "\n")
