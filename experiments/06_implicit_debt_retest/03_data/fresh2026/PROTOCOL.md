# Fresh 2026 replication: rules fixed before any SATD was counted

1. **Frame**: every repo in `satd_ai_vs_human.csv` (experiment 05) with stars >= 500 (635 repos), sorted by name, then shuffled with `random.Random(2026)`. Repos are processed in that order until the wall-clock budget ends. No repo is picked by hand. Caveat: a repo is in this frame only if experiment 05 found at least one SATD comment in it.
2. **Eligibility** (commit metadata only): at least 5 AI and 5 undisclosed non-merge commits on the default branch with committer date >= 2026-01-01. Failed or timed-out clones are logged and skipped.
3. **Cap**: up to 400 AI and 400 undisclosed commits per repo, seeded random sample. Up to 400 commits from 2020-06-01 to 2021-12-31 (`human_pre2022`) if the repo has at least 20 such commits.
4. **Authorship**: `ai` = agent identity as commit author, agent co-author / assisted-by trailer, or an agent's own footer. Personal names (e.g. a person called Devin or Claude) do not count without an agent e-mail or model name. Other bot authors are dropped. All else in 2026 = `undisclosed`, which is NOT evidence of human authorship.
5. **Exclusions** (as in experiment 05): merge commits, vendored/generated paths, commits with > 10,000 added code lines, commits with no added code line, comments whose matched line is deleted in the same commit (moved). Also dropped: shallow-boundary commits (their diff would show the whole tree) and repeated SHAs.
6. **Measures**: `fresh_lib.py` holds the unchanged lexicons and parser. Outcomes: commit adds >= 1 explicit (RX_STRICT) block; commit adds >= 1 implicit (RX_IMPLICIT, not strict) block.
7. **Models**: crude OR; Mantel-Haenszel OR stratified by repo; logistic regression on AI + log added + log files + language with repo-clustered errors. Position in PR is not available from git history, so that covariate of experiment 05 is omitted.
8. **Primary contrast**: ai vs undisclosed (2026). Secondary: ai vs human_pre2022, same repos.
9. **Robustness**: leave-one-repo-out, without the 5 largest repos, and without commits whose only evidence is a review-bot trailer.
10. **Replication criterion**: adjusted OR on the same side of 1 as before and 95% CI excluding 1.

**Amendment 1** (made after about 10 minutes of mining, from commit-message metadata only, before any SATD count was viewed; mining was restarted from zero). A check of three repos showed AI disclosures in free text that rule 4 missed, e.g. "Authored with Claude", "Made-with: Cursor", "Copilot-Session:". These now count as `ai` with evidence `message_footer`. SATD lexicons, frame, order, caps and models are unchanged.

**Amendment 2** (about 10 minutes later, triggered by a failing self-test, again before any SATD count was viewed). The amendment-1 pattern also matched "Co-authored-by: <person named Claude>" lines and hid the review-bot label. Fixed; mining was restarted from zero a second time.

**Deviations during the run.** Mining stopped after repo index 141 at the time budget; the parser stalled on that last repo (OrchardCMS/OrchardCore), so it was dropped. Two repos timed out while cloning (Expensify/App, mastra-ai/mastra) and one while diffing (wailsapp/wails); very large, active repos are therefore under-represented. The check without Azure/azure-sdk-for-go and the check without the 10 repos with most SATD commits are post hoc.
