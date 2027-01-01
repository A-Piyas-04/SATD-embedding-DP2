# Audit (31 Dec 2026). Script: audit_recompute.py; its printed output: audit_output.txt

**Independence limit:** the auditor was also Labeller B (both rounds). Label quality is therefore not independently audited.

## What matched
- Q2 point estimates (definition `final`) reproduce exactly from frame totals: AI .739, undisclosed .637, pre-2022 .286. Label files agree; adjudication changed no agreed item.
- Q1 light-model AUC and unweighted-FPR recall reproduce. No repo crosses the halves. TF-IDF and scalers are fit on train only.
- Positives are 95% AI and negatives 51% AI, but AUC on AI-only rows is nearly the same: authorship is not driving Q1.
- Fresh adjusted ORs reproduce (explicit .69 / .15, implicit 1.09 / .41); commit counts agree with satd_comments.csv.
- Q5 grouped splits: at most 2 of 654 (commit messages) test originals have a train near-duplicate (cosine > .9); 0 for pull requests.

## Problems, most serious first
1. **Q2 intervals are too narrow** (05_evaluate_labels.py:21-28 ignores repository clustering). Repo-cluster bootstrap:
   AI [.54, .83] (reported [.61, .84]); undisclosed [.38, .77] ([.51, .76]); pre-2022 [.11, .41] ([.19, .46]). H3 still holds for AI.
2. **AI estimate rests on 4 low-risk hits** (each about 222 blocks). Round 1 found 4/260, round 2 0/700 (Fisher p=.005).
   C_rest from round 1 only gives .87, round 2 only .59. Pooling is valid as sampling (same frame, random without replacement;
   composition looks alike), but the extra sample size was chosen after seeing round 1, and round-2 raters saw an all-low-risk
   batch and were told ordinary comments are very common (possible threshold drift). Two of the 4 hits are the same lint-disable
   line from one repo (C0684, C0834); not counting them gives about .68. Report a range (about .6-.85), not .74 alone.
3. **Q3 is not repo-independent** (05_evaluate_labels.py:42-53; PROTOCOL "Repositories ... never cross a split").
   91% of test rows and 32 of 36 debt rows come from repos in the AIDev training set; 14 test texts are identical to training texts.
   Strata were also built from three of the evaluated models (04_sample_for_labels.py:6-10). Recall thresholds use test negatives
   (line 68), which the change log discloses only for Q1. Only 36 positives: CIs overlap, so no detector ranking is supported.
4. **Fresh implicit counts are mostly generator boilerplate** ("placeholder for future ..."): 61% of AI, 92% of pre-2022 implicit
   matches. Removing it: AI vs pre-2022 implicit OR .41 -> **.64 [.44, .92]**; vs undisclosed 1.09 -> .90 [.66, 1.24].
   Random 60 rows of satd_comments.csv (seed 12345): at least 17 false matches (14 boilerplate, a UI "Placeholder for the search
   input", "In production this is `None`", "EF Core Todo API"). About 16 of 19 implicit rows were false, about 1-2 of 41 explicit.
5. **Q1 recall is not length-matched** although AUC is (03_summarise_q1.py:21; 01b_span_control.py:19,25). At a length-matched
   5% FPR, recall is often much lower, e.g. intent, human-trained: raw .59 -> .43, masked .35 -> .17. State which is meant.
6. **Incomplete runs.** q5_preds_pull-requests_light.csv lacks fold 4 of emb_xgb grouped without augmentation, yet q5_summary.csv
   lists it (folds=4; 0.130/0.253 are not comparable). Fine-tuned Q1/Q5 were still running; H5 and fine-tuned claims are untested.
   PROTOCOL says fine-tuned held-out runs use one half; check this against the final file.
7. **Labels/circularity.** RUBRIC.md gives "for now ..." as a YES example, and matched comments show their trigger words, so list
   precision is not blind to the lists. The sheet cuts at 450 characters: 5 implicit matches had the trigger cut off (none YES).
8. **Masking is partial for intent features:** MIDE patterns still fire on 52% of masked positives vs 17% of masked negatives.
   "Phrases hidden" means only the six list families.
9. **Privacy.** No email-like strings in fresh2026 or blind-label files. 03_data/external/*.csv (third-party SATDAUG) has about 100
   real and example addresses (26/14/47/13 per file): leave these files out of the zip. Names/handles remain in comment text:
   todo(dabayer), todo(mkozuki), todo(zell), note(Lauris), Note(yan), @cssuh, "(Martin, ...)"; redaction misses lower case and
   these forms (fresh_mine.py:82-85). Scrub satd_comments, unmatched sample, blind sheets/parts and KEY files.

## Sensitivity: AI / undisclosed / pre-2022 missed share
| variant | AI | undisclosed | pre-2022 |
|---|---|---|---|
| reported | .739 | .637 | .286 |
| drop Azure/* debt | .739 | .640 | .276 |
| repeated identical comment counts once | .731 | .682 | .342 |
| labeller A / B only | .697 / .777 | .644 / .648 | .276 / .328 |
| C_rest round 1 / round 2 only | .868 / .590 | .588 / .649 | .286 / .286 |

Repetition is measured in the matched population and the 16,500-comment unmatched sample, so unmatched repeats are undercounted.
