# Study protocol (written before any result was seen)

Date: 31 December 2026. Written after reading the repo and before any model in this package was trained.
Later changes are listed at the bottom, with the reason.

## Why this study
The repo claims that (a) AI agents write *implicit* SATD ("for now") that keyword lists miss, and (b) MIDE detects it.
Both rest on the same hand-made phrase list. That list defines the positives, and MIDE's input features contain many of
the same phrases. So nobody yet knows whether a detector learned *debt* or *the list*, or how much debt the list itself misses.

## Questions
- **Q1 Circularity.** How much detection performance is left when the phrases that defined the test set are hidden,
  or when a whole phrase family was never seen in training?
- **Q2 Missed debt.** How much AI-written SATD do BOTH lists (explicit and implicit) miss?
- **Q3 Independent test.** Which detector is best on blind labels that no phrase list produced?
- **Q4 Replication.** Does "less explicit, more implicit" hold on fresh 2026 commits outside AIDev v4?
- **Q5 Leakage.** Does a fine-tuned transformer lose as much as word models when paraphrase families are kept together?

## Data
Sutoyo SATDAUG (GitHub), the repo's `satd_ai_vs_human.csv` and `unseeded_sample.csv`, and commits newly mined from GitHub.

## Models
1. TF-IDF (word 1-2, char 3-5) + logistic regression
2. Intent features only: MIDE's 16 hand-made features + logistic regression
3. Frozen RoBERTa mean embedding + logistic regression
4. Fine-tuned RoBERTa
5. For Q1/Q3 only: MIDE-style = frozen embedding + intent features (a re-build in the same style, NOT the original MIDE)

## Design rules
- Repositories (or paraphrase families) never cross a split.
- Thresholds come from training-side negatives only, at a 5% false-positive target. Never from test data.
- No model is chosen using test results. All models are reported.
- "Masked" = the phrase that triggered the list is deleted. To avoid teaching "damaged text = debt",
  a random span of the same length distribution is deleted from every negative too.
- Implicit comments are longer than ordinary ones, so main AUCs use length-matched negatives.
- Primary metric for Q1: ROC-AUC (unaffected by the made-up class ratio). Secondary: recall at 5% FPR.

## Expectations, with what would prove them wrong
- H1: masking lowers intent-feature AUC by at least 0.10. Wrong if the drop is under 0.05.
- H2: held-out-family AUC is lower than seen-family AUC for every model. Wrong if equal within the confidence interval.
- H3: the lists miss a real share of AI SATD (lower confidence limit of the missed share above 10%).
- H4: fresh data show implicit OR > 1 and explicit OR < 1. Wrong if either interval covers 1.
- H5: fine-tuned RoBERTa's typing score falls by at least 0.15 macro F1 under the grouped split.

## Labels
Two AI labellers work separately, blind to author, source and model score. Agreement is reported as Cohen's kappa.
**These are not human labels.** Every result that uses them is provisional until people relabel the supplied sheet.

## Changes after the start
- After the first Q1 result: added a control that deletes a random non-trigger span from positives (`01b_span_control.py`).
- Q1 recall is reported at the point where exactly 5% of the *test controls* are flagged, instead of a threshold from training
  negatives. This gives every model the same false-alarm rate, but it is a comparison point and not a deployable threshold.
- MIDE-style model: also run without its hand-made features (`emb`), after the literature review showed the overlap.
- Labels: disagreements were settled by a third AI pass (the lead assistant) from the text alone, before joining the key.
- After seeing round 1 (11 debt comments among 500 unmatched AI ones), 1,500 more comments were drawn at random from the large
  low-risk stratum, because the estimate was too imprecise. Sizes were fixed before drawing; nothing was removed.
- Fine-tuned RoBERTa in Q1: held-out families are run in the masked condition only, on one half, to fit a 2-core CPU.
- Q5: commit messages and pull requests with all light models; fine-tuning on commit messages (5 folds).
  Issues and code comments were dropped for time. The repo already covers them with TF-IDF and small encoders.
- Q4 was moved to a separate protocol (`03_data/fresh2026/PROTOCOL.md`), also fixed before counting.
- Fine-tuning setup changed before any fine-tuned result was read: top 4 layers trained (not 6), at most 2,400 training texts in Q1/Q3,
  bfloat16, one CPU thread. Reason: speed on this machine.
- Correction: fine-tuned RoBERTa in Q1 was finally run on BOTH halves (held-out families only with phrases hidden).
- After an independent audit (`09_audit/`): recall now uses length-matched controls; Q2 intervals resample whole repositories;
  Q3 training data excludes every repository in the test sample; one incomplete run was removed from the Q5 table; names in comments were redacted.
  The audit report describes the state BEFORE these fixes.
