---
title: "Does the implicit-debt finding hold? A next-step study of technical debt admitted in AI-written code"
---

31 December 2026 · Follow-up to the SATD-embedding-DP2 project

## The short version

Your project says AI agents admit technical debt in quiet words ("for now", "in a real implementation") that keyword lists miss, and that the MIDE detector finds it. I tested whether those claims survive stricter checks. **Two of them do not yet, and that opens a better thesis question.**

1. **The detector results depend heavily on the phrase list.** With the defining phrases hidden, a MIDE-style detector finds 22% of implicit debt instead of 44%, at the same false-alarm rate.
2. **Both phrase lists miss most of the debt in AI code.** About 74% is missed (plausible range 55–83%), against 29% (11–41%) in human code from 2020–21. AI assistants made these labels, so people must confirm them.
3. **"AI writes more implicit debt" did not repeat** on 36,264 fresh 2026 commits: odds ratio 1.09 [0.73, 1.65], against 2.45 before. "AI writes less explicit debt" did repeat: 0.69 [0.52, 0.91].
4. **No detector is good at finding the missed debt.** The best scores 0.81 AUC. At a 5% false-alarm rate, only about 3 to 8 of every 100 flagged comments would be real debt.
5. **Leakage hits fine-tuned models too.** RoBERTa's score for typing debt falls from 0.93 to 0.53 on commit messages, and from 0.90 to 0.45 on pull requests.

**Suggested new thesis question:** *how much technical debt in AI-written code is invisible to the tools we use, and can we build an honest test for finding it?*

## 1. What other researchers have done

The review covers 41 sources, 22 of them papers I opened. The full version is in `01_literature/`.

- **Keyword lists miss debt in human code too, but nobody agrees how much.** The MAT keyword tool found 61% of debt in a random sample of test code ([TEST-SATD](https://arxiv.org/abs/2510.22409)). [CppSATD](https://arxiv.org/abs/2505.01136) found just 25 debt comments among 16,125 that its 677 patterns had skipped.
- **Good scores on phrase-picked data can mislead.** [KL-SATD](https://arxiv.org/abs/2008.05159) hid the keywords during training and reached 0.88 AUC. When its authors checked 100 confident finds without keywords, both raters agreed on only 10.
- **AI-code studies mostly share one dataset, AIDev.** I found no test of the implicit result outside it.

### Gaps found

| Gap | Status | What I did |
|---|---|---|
| How much AI-written debt do *both* lists miss? | No study found. **The strongest gap** | Section 3 |
| Do detectors work on phrases they never saw? | Partly done (KL-SATD, 2020). Holding out whole phrase families appears new | Section 2 |
| Does the AI/human difference hold on 2026 commits outside AIDev? | No study found, moderate confidence | Section 4 |
| Do fine-tuned models suffer from the paraphrase leak? | Open in your repo | Section 6 |

"No study found" means not found in 45 web calls. A 2026 systematic review of SATD detection could not be opened. **Read it before claiming that anything is new.**

## 2. Did the detector learn debt, or the list?

The same phrases that *define* implicit debt also appear in MIDE's input features. I tested 2,516 implicit comments and 3,754 controls from your data, with repositories never shared between training and test.

![](07_figures/fig1_circularity.png)

- **The drop comes from the phrases, not from damaged text.** Deleting a different piece of the same length barely changes word-feature recall (37% to 38%). Deleting the defining phrase cuts it to 21%.
- **Training on masked AI comments helps.** The text-based models (all except the hand-made features alone), trained on your AIDev comments with the phrases hidden, still recognise phrase families they never saw (average AUC 0.80–0.82, against 0.65–0.67 when trained on human comments). So there is some real signal beyond the list.
- **Fine-tuned RoBERTa trained on human comments** did not rely on the phrases, but it was weak either way (9%).

This is a rebuild in MIDE's style, with RoBERTa instead of its three encoders. It is not the original MIDE, which should be run through the same test. Hiding a phrase also removes some meaning, so the drop is an upper limit on how circular the old test was.

## 3. How much debt do both lists miss?

I drew 2,700 comments from fresh commits with known sampling chances. Two AI labellers judged each one without seeing its author or how it was found. They agreed well: κ = 0.89 overall, and 0.75 on comments no list had matched.

![](07_figures/fig2_missed_debt.png)

| Per 1,000 comment blocks | AI-disclosed 2026 | Other 2026 | Human 2020–21 |
|---|---:|---:|---:|
| All debt | 8.4 | 18.7 | 20.4 |
| Debt with an explicit marker | 1.9 | 6.3 | 13.8 |
| Debt without a marker | 6.5 | 12.4 | 6.7 |

**The surprise:** per comment, AI code and older human code hold about the same amount of *unmarked* debt (6.5 and 6.7). AI code simply has far fewer TODO-style markers. So the better claim may be **"AI marks less of its debt"**, not "AI hides more debt".

The implicit phrase list also struggled on new code. Only 16 of 80 AI matches were real debt. Many of the rest were generated text such as "placeholder for future optional parameters".

**Be careful with the 74%.** It rests on 11 debt comments that no list matched. The first labelling round alone gives 87% and the second 59%.

## 4. Does the main finding repeat on new commits?

The new data has 15,199 AI commits, 21,065 other commits from the same period and 11,885 commits from 2020–21, from 98 repositories. The rules were fixed before any counting.

![](07_figures/fig3_replication.png)

The implicit result misses the bar set in advance. Possible reasons:

- **Different unit.** AIDev includes work-in-progress commits inside pull requests. The new data has only merged code, where some debt is already cleaned up.
- **Hidden AI use.** "Other" commits are not proven human, and undisclosed AI use pulls the ratio towards 1.
- **Agents may have changed** since 2025.

This does not prove the AIDev result wrong. It means the paper cannot present it as a general fact about AI agents.

## 5. Can any detector find the missed debt?

This is the fairest test in the project: 2,460 comments that no phrase list matched, 36 of them debt, from repositories no model had trained on.

![](07_figures/fig5_blind_test.png)

- All scores are between 0.62 and 0.81 AUC, and the intervals overlap. **No model clearly wins.**
- MIDE-style features are not useless: that combination has the two highest scores. The earlier *recall figures* were inflated, not necessarily the idea.
- Real debt is about 1% of these comments, so false alarms swamp the finds.

## 6. Does leakage affect fine-tuned models?

![](07_figures/fig4_leakage.png)

Yes, every model drops by 0.36 to 0.54. Without the leak, plain word features beat RoBERTa on both sources, and on real comments they did better *without* the machine-made paraphrases (0.69 against 0.63 on commits). Qwen3, E5 and BGE-M3 still need this test. They could not be downloaded here.

## 7. Old results against new ones

| Earlier claim | Earlier | Now | Verdict |
|---|---|---|---|
| AI writes less explicit debt | OR 0.50 | 0.69 [0.52, 0.91] | **Holds**, but weaker |
| AI writes more implicit debt | OR 2.45 | 1.09 [0.73, 1.65] | **Did not repeat** |
| MIDE finds 56% of implicit AI debt | 56% at 5.3% false alarms | MIDE-style: 44%, or 22% with phrases hidden | **Inflated by the phrase list** |
| Keyword list covers 47% of AI debt | 47% | That total held only list matches; both lists together find about 26% | **Too optimistic** |
| Paraphrase leakage inflates scores | word models, small encoders | also fine-tuned RoBERTa | **Confirmed, wider** |
| Embeddings beat BERT at typing debt | 0.90–0.96 | not re-run; RoBERTa embeddings fall to 0.32–0.44 | **Still unconfirmed** |

I wrote down five predictions first. Three held clearly (circularity, missed debt, leakage). One held only partly: unseen phrase families are harder, but by just 0.01 to 0.03 AUC once phrases are hidden. One half-failed: the implicit part of the replication.

## 8. What to do next

1. **Label by hand first.** Two people fill in `08_for_human_raters/human_rater_sheet.xlsx` (400 comments), then run `07_score_human_labels.py`. Every result in sections 3 and 5 depends on this.
2. **Change the paper's claims.** Present implicit debt as an AIDev result that did not repeat on merged 2026 code. Also change the title: "Hidden in Plain Sight" is already used by [another SATD paper](https://arxiv.org/abs/2511.01529).
3. **Find out why the replication differs.** Compare debt before and after merging in the same pull requests.
4. **Run the original MIDE, Qwen3, E5 and BGE-M3** through the phrase-hidden and leak-free tests on Kaggle.
5. **Build the benchmark.** About 2,000 human-labelled comments chosen *without* any phrase list would be the first of its kind for AI code, as far as I found.

## 9. Limits

- **The labels come from AI models, not people.** One labeller already knew the project's hypothesis. A third AI pass settled the 32 disagreements.
- **Small numbers.** Only 36 debt comments fall outside the lists, so do not rank the detectors.
- **RoBERTa is not the original checkpoint.** It comes from spaCy, which had trained it further on general English. Only its top four layers were fine-tuned, on a CPU.
- **2020–21 is a different era**, not just a time without AI agents.
- **Plans changed along the way**, including a second labelling round after seeing the first. Every change is logged in `02_protocol/PROTOCOL.md`.
- **The audit was partly independent.** The auditor was also labeller B. It described the results before I fixed the problems it found.
