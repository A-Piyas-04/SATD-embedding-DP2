# Fresh replication on 2026 commits

98 repositories kept of 142 tried ({'ok': 98, 'ineligible': 40, 'error': 1, 'timeout': 2, 'stalled': 1}). Commits: {'undisclosed': 21065, 'ai': 15199, 'human_pre2022': 11885}. Agents: {'Claude': 8659, 'Copilot': 4248, 'Cursor': 819, 'Devin': 776, 'Codex': 374, 'Other': 274, 'Gemini': 39, 'Jules': 10}. Bulk commits excluded: 212.
Rules were fixed first: see `03_data/fresh2026/PROTOCOL.md`, including two authorship-detector amendments made before any SATD count was viewed.

Odds ratios above 1 mean the first group adds that kind of SATD more often. Brackets are 95% CIs.

| Outcome | Measure | Earlier (AIDev, 2025) | AI vs undisclosed (2026) | AI 2026 vs human pre-2022 | Undisclosed 2026 vs human pre-2022 |
|---|---|---|---|---|---|
| explicit | commits with >= 1 | 1.86% vs 2.77% | 2.12% vs 2.63% | 2.19% vs 5.75% | 2.61% vs 5.75% |
| explicit | crude OR | 0.66 [0.59, 0.74] | 0.80 [0.70, 0.92] | 0.37 [0.31, 0.43] | 0.44 [0.38, 0.50] |
| explicit | within-repo MH OR | 0.62 [0.54, 0.71] | 0.89 [0.77, 1.04] | 0.31 [0.26, 0.37] | 0.44 [0.38, 0.51] |
| explicit | MH OR, repo-bootstrap CI | - | 0.89 [0.67, 1.25] | 0.31 [0.18, 0.53] | 0.44 [0.23, 0.79] |
| explicit | **adjusted OR** | 0.50 [0.40, 0.62] | **0.69 [0.52, 0.91]** | **0.15 [0.08, 0.26]** | **0.24 [0.13, 0.45]** |
| implicit | commits with >= 1 | 2.30% vs 0.65% | 1.03% vs 0.71% | 1.24% vs 0.93% | 0.69% vs 0.93% |
| implicit | crude OR | 3.60 [2.93, 4.42] | 1.47 [1.17, 1.83] | 1.34 [1.03, 1.75] | 0.75 [0.56, 0.99] |
| implicit | within-repo MH OR | 3.30 [2.63, 4.14] | 1.45 [1.13, 1.87] | 0.95 [0.71, 1.28] | 0.81 [0.60, 1.10] |
| implicit | MH OR, repo-bootstrap CI | - | 1.45 [0.90, 2.23] | 0.95 [0.65, 2.43] | 0.81 [0.35, 2.34] |
| implicit | **adjusted OR** | 2.45 [1.91, 3.14] | **1.09 [0.73, 1.65]** | **0.41 [0.24, 0.69]** | **0.34 [0.15, 0.78]** |

Adjusted = logistic regression on group, log added lines, log files and language, repo-clustered errors. The earlier model also had position in the PR, which git history does not give.

Verdict by the pre-set criterion (AI vs undisclosed, adjusted CI excludes 1 on the earlier side): explicit **replicated**, implicit **NOT replicated**.

## Influence and sensitivity

| Check | explicit | implicit |
|---|---|---|
| MH OR range, leave one repo out (vs undisclosed) | 0.85 to 1.01 (most influential: near/nearcore) | 1.20 to 1.59 (most influential: Azure/azure-sdk-for-go) |
| Adjusted OR without the 5 largest repos (vs undisclosed) | 0.68 [0.51, 0.92] | 1.12 [0.74, 1.70] |
| Adjusted OR without the 10 repos with most SATD commits (post hoc) (vs undisclosed) | 0.71 [0.52, 0.98] | 0.74 [0.51, 1.07] |
| Adjusted OR also adjusted for number of comments (vs undisclosed) | 0.62 [0.47, 0.84] | 0.91 [0.67, 1.25] |
| MH OR range, leave one repo out (vs pre-2022) | 0.24 to 0.36 (most influential: near/nearcore) | 0.90 to 1.66 (most influential: Azure/azure-sdk-for-go) |
| Adjusted OR without the 5 largest repos (vs pre-2022) | 0.11 [0.07, 0.19] | 0.36 [0.21, 0.64] |
| Adjusted OR without the 10 repos with most SATD commits (post hoc) (vs pre-2022) | 0.16 [0.10, 0.26] | 0.60 [0.28, 1.26] |
| Adjusted OR also adjusted for number of comments (vs pre-2022) | 0.12 [0.06, 0.23] | 0.40 [0.25, 0.62] |
| Adjusted OR, without review-bot trailers (vs undisclosed) | 0.68 [0.51, 0.90] | 1.10 [0.73, 1.66] |
| Adjusted OR, agent is the commit author (vs undisclosed) | 0.54 [0.26, 1.12] | 0.53 [0.18, 1.53] |
| Adjusted OR range, dropping each of the 10 repos with most events in turn (vs undisclosed) | 0.64 to 0.72 | 0.91 to 1.18 |
| Adjusted OR range, dropping each of the 10 repos with most events in turn (vs pre-2022) | 0.12 to 0.17 | 0.39 to 0.70 |
| Post hoc: adjusted OR without azure-sdk-for-go (vs undisclosed) | 0.71 [0.54, 0.94] | 0.91 [0.65, 1.25] |
| Post hoc: MH OR without azure-sdk-for-go, repo-bootstrap CI (vs undisclosed) | 0.93 [0.70, 1.33] | 1.20 [0.85, 1.68] |
| Post hoc: adjusted OR without azure-sdk-for-go (vs pre-2022) | 0.14 [0.08, 0.24] | 0.70 [0.46, 1.07] |
| Post hoc: MH OR without azure-sdk-for-go, repo-bootstrap CI (vs pre-2022) | 0.32 [0.18, 0.54] | 1.66 [0.97, 2.82] |

Most 'placeholder for' matches are generated text in azure-sdk-for-go ('placeholder for future optional parameters'), a lexicon false positive. This was found after seeing the results, so the main table keeps that repo and the check above is labelled post hoc.

## By agent (vs undisclosed commits in the same repos)

| Agent | commits | repos | explicit % | implicit % | explicit aOR | implicit aOR |
|---|---|---|---|---|---|---|
| Undisclosed | 21065 | 98 | 2.63 | 0.71 | - | - |
| Claude | 8659 | 84 | 2.34 | 0.96 | 0.70 [0.49, 0.98] | 1.04 [0.70, 1.55] |
| Copilot | 4248 | 73 | 1.58 | 1.29 | 0.61 [0.40, 0.94] | 1.32 [0.51, 3.45] |
| Cursor | 819 | 33 | 1.47 | 0.73 | 0.63 [0.29, 1.36] | 0.81 [0.40, 1.68] |
| Devin | 776 | 5 | 1.03 | 1.29 | 0.31 [0.07, 1.36] | 0.53 [0.27, 1.04] |
| Codex | 374 | 16 | 5.35 | 0.53 | 2.36 [1.42, 3.94] | - |
| Other | 274 | 12 | 3.29 | 0.36 | 0.87 [0.53, 1.42] | - |
| Gemini | 39 | 4 | 7.69 | 0.00 | - | - |
| Jules | 10 | 3 | 0.00 | 0.00 | - | - |

## Density

| Group | explicit per kLOC | implicit per kLOC | median added lines | comment blocks per added line |
|---|---|---|---|---|
| ai | 0.109 | 0.084 | 81 | 0.055 |
| undisclosed | 0.291 | 0.040 | 53 | 0.046 |
| human_pre2022 | 0.996 | 0.797 | 17 | 0.072 |

## Most frequent terms (first match per comment block)

- explicit, ai: todo 495, workaround 31, should be removed 23, fixme 10, hack 5, should be replaced 5, workarounds 2, need to be implemented 1
- explicit, human_pre2022: todo 1320, fixme 87, workaround 39, hack 28, should be removed 11, temporary workaround 7, xxx 7, should be replaced 3
- explicit, undisclosed: todo 1385, workaround 49, fixme 40, should be removed 17, hack 11, should be replaced 9, xxx 7, temporary workaround 6
- implicit, ai: placeholder for 284, for now 66, not implemented 34, mock implementation 21, in production this 7, not yet implemented 5, in production, this 5, simplified version 4
- implicit, human_pre2022: placeholder for 1122, for now 65, not implemented 16, not yet implemented 2, dummy implementation 1, placeholder until 1, simplified version 1, not supported yet 1
- implicit, undisclosed: for now 101, not implemented 34, placeholder for 30, mock implementation 9, not yet implemented 4, naive implementation 2, placeholder value 2, in a real scenario 2

## Limits

- `undisclosed` is not a human label. Hidden AI use pulls AI-vs-undisclosed odds ratios toward 1.
- The pre-2022 group is free of agents but differs in era: developers, code age, project stage and comment habits. Era and AI cannot be separated in that comparison.
- The frame holds only repos where experiment 05 found at least one SATD comment, so these are new commits, not new projects.
- Squash merges credit a whole PR to `ai` if any co-author was an agent. Such commits are larger; the size terms only partly correct this.
- AI disclosure wording varies by project; a manual look at 3 repos still found a few free-text disclosures left in `undisclosed` (about 1% in pytorch).
- Default branch only, so SATD fixed before merge is invisible. AIDev looked at PR commits, so the unit differs.
- The lexicons are the earlier ones and no labels were checked by hand here. Precision on 2026 text is unknown.
- Agents differ a lot by repository; per-agent rows are descriptive and have no multiple-testing correction.
