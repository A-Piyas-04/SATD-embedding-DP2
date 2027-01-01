# All experiments, in order

One page that lists every experiment in this project: what we asked, what we did, what came out, and where the files are.
Scores are **macro F1** on held-out data unless stated otherwise (1.00 is perfect).

| # | Experiment | When (2026) | Main result | Folder |
|---|---|---|---|---|
| 1 | [Pipeline A: rebuild from 31 sources](#experiment-1-pipeline-a-rebuild-from-31-sources) | June–July | Typing SATD beats BERT on 3 of 4 artifacts. Finding SATD loses to BiLSTM on all 4 | [`experiments/01_…`](experiments/01_pipeline_a_from_scratch/) |
| 2 | [Pipeline B: the paper's own data](#experiment-2-pipeline-b-the-papers-own-data) | August | Finding SATD becomes competitive, so the data recipe matters more than the encoder | [`experiments/02_…`](experiments/02_pipeline_b_paper_data/) |
| 3 | [BGE-M3 as a third encoder](#experiment-3-bge-m3-as-a-third-encoder) | August | Best overall average (0.926), but only slightly ahead of Qwen3 and E5 | [`experiments/03_…`](experiments/03_bge_m3_extension/) |
| 4 | [Inference on 458,232 real issues](#experiment-4-inference-on-458232-real-issues) | September | 55% of issues flagged as SATD (title + description). No ground truth to check against | [`experiments/04_…`](experiments/04_inference_458k_issues/) |
| 5 | [SATD written by AI coding agents](#experiment-5-satd-written-by-ai-coding-agents) | December | AI agents admit debt in different words, and the standard keyword list misses about half of it | [`experiments/05_…`](experiments/05_ai_agent_satd/) |
| 6 | [Does the implicit-debt finding hold?](#experiment-6-does-the-implicit-debt-finding-hold) | December | Only partly. "Less explicit debt" repeated on new commits, "more implicit debt" did not, and both phrase lists miss most debt in AI code | [`experiments/06_…`](experiments/06_implicit_debt_retest/) |

> **Read this before quoting any score from experiments 1–3.** Experiment 5 found that the training data contains
> machine-made paraphrases of the same comments, and that a random split puts copies of test comments into the training set.
> Simple word-based models drop sharply once this is corrected (for example 0.96 → 0.68). Our embedding models have
> **not** been re-run with the corrected split yet, so their scores are probably too high by an unknown amount.
> See [5.5](#55-are-our-earlier-scores-inflated). Experiment 6 found the same drop in a fine-tuned RoBERTa model ([6.5](#65-does-the-paraphrase-leak-affect-fine-tuned-models)).
>
> **Read this before quoting experiment 5.** Its main finding, that AI writes more implicit debt, did not repeat on new 2026 commits.
> Treat it as a result about the AIDev dataset, not about AI agents in general. See [6.3](#63-does-the-main-finding-repeat-on-new-commits).

**How the experiments connect**

```
1  Pipeline A ──► good at typing SATD, poor at finding it. Is that the encoder or the data?
2  Pipeline B ──► the data. On the paper's files, finding SATD works too
3  BGE-M3 ─────► a third encoder changes little
4  458k issues ► the Pipeline A issue models, used at scale
5  AI agents ──► new question: what about SATD written by AI? Also shows that 1–3 need a corrected re-run
6  Re-test ────► checks experiment 5 and the MIDE detector. Part of the finding holds, part does not
```

**Terms.** *Identification*: is this text SATD or not? *Categorization*: which type is it: code/design (C/D), requirement (REQ),
test (TES) or documentation (DOC)? *Artifact*: code comment, issue, pull request or commit message.
Baselines come from [Sutoyo et al. (2024)](https://arxiv.org/abs/2410.15804): BiLSTM for identification and BERT for categorization.
The commit baselines (0.910 and 0.980) come from the supervisor's replication.

---

## Experiment 1: Pipeline A, rebuild from 31 sources

**Question.** Can frozen embeddings with a light classifier match purpose-trained BiLSTM and BERT models on a dataset we build ourselves?

**Method**
1. Merge 31 SATD files (820,885 rows) and clean them (386,646 rows left).
2. Balance all five classes per artifact: cut Not-SATD down, and paraphrase the rare types with a T5 model.
3. Split 80/10/10 **after** paraphrasing (59,105 / 7,390 / 7,395 rows).
4. Embed with Qwen3-Embedding-0.6B and E5-Large-v2, both frozen.
5. Train XGBoost and logistic regression for each artifact and task: 32 models.

**Results** (XGBoost, which beat logistic regression in all 16 pairs)

| Artifact | Identification: BiLSTM | Qwen3 | E5 | Categorization: BERT | Qwen3 | E5 |
|---|---:|---:|---:|---:|---:|---:|
| Code comments | **0.939** | 0.915 | 0.891 | 0.882 | 0.900 | **0.904** |
| Issues | **0.878** | 0.798 | 0.778 | 0.899 | **0.941** | 0.938 |
| Pull requests | **0.862** | 0.792 | 0.717 | 0.876 | 0.927 | **0.936** |
| Commits | **0.910** | 0.686 | 0.751 | **0.980** | 0.959 | 0.938 |

**What we learned.** Typing SATD works well. Finding SATD does not, and commits are worst. The best setup is Qwen3 + XGBoost, averaging 0.865.

**Known problem.** The split happens after paraphrasing, so near-copies can sit in both training and test data. The 31 sources also include the paper's augmented files.

**Files.** [Notebook](experiments/01_pipeline_a_from_scratch/full_pipeline.ipynb) · [method](experiments/01_pipeline_a_from_scratch/pipeline_a_from_scratch.md) · [scores](experiments/01_pipeline_a_from_scratch/results/)

---

## Experiment 2: Pipeline B, the paper's own data

**Question.** Did identification fail in Pipeline A because of the embeddings, or because of the way we built the data?

**Method.** The same encoders, classifiers and tasks, but trained on the four files published with the baseline paper (95,704 rows after cleaning).
Not-SATD stays the majority class (about 65–82%), and we add no balancing. The split is 80/10/10.

**Results** (XGBoost)

| Artifact | Identification: BiLSTM | Qwen3 | E5 | Categorization: BERT | Qwen3 | E5 |
|---|---:|---:|---:|---:|---:|---:|
| Code comments | 0.939 | **0.966** | 0.959 | 0.882 | 0.947 | **0.958** |
| Issues | **0.878** | 0.866 | 0.863 | 0.899 | 0.944 | **0.950** |
| Pull requests | 0.862 | 0.864 | **0.870** | 0.876 | **0.955** | 0.934 |
| Commits | **0.910** | 0.892 | 0.882 | **0.980** | 0.964 | 0.949 |

**What we learned.** Identification now beats the baseline on comments and pull requests, and comes close on the other two.
Changing the data moved the scores far more than changing the encoder did. Pipelines A and B also use different sources, so we can't credit the gain to class balance alone.

**Known problem.** We believed this split was safe because it happens before any *extra* augmentation. It isn't: the paper's files already contain paraphrases. See [5.5](#55-are-our-earlier-scores-inflated).

**Files.** [Notebook](experiments/02_pipeline_b_paper_data/glm_pipeline_artifacts_separated.ipynb) · [method](experiments/02_pipeline_b_paper_data/pipeline_b_paper_data.md) · [report](experiments/02_pipeline_b_paper_data/satd_report.md) · [scores](experiments/02_pipeline_b_paper_data/results/)

---

## Experiment 3: BGE-M3 as a third encoder

**Question.** Does a different encoder change the picture?

**Method.** Exactly Pipeline B, with `BAAI/bge-m3` as the encoder.

**Results** (XGBoost)

| Artifact | Identification: BiLSTM | BGE-M3 | Categorization: BERT | BGE-M3 |
|---|---:|---:|---:|---:|
| Code comments | 0.939 | **0.959** | 0.882 | **0.956** |
| Issues | **0.878** | 0.853 | 0.899 | **0.956** |
| Pull requests | **0.862** | 0.858 | 0.876 | **0.964** |
| Commits | **0.910** | 0.901 | **0.980** | 0.960 |

| Average over both tasks | BGE-M3 | Qwen3 | E5 |
|---|---:|---:|---:|
| With XGBoost | **0.926** | 0.925 | 0.921 |
| With logistic regression | 0.849 | 0.866 | 0.877 |

**What we learned.** The three encoders are nearly interchangeable. The choice of classifier matters more than the choice of encoder.

**A run that failed.** The same notebook tried a fourth encoder, `bytedance/Seed1.6-embedding-1215`. The model could not be loaded from Hugging Face, so there are no results for it.

**Files.** [Report](experiments/03_bge_m3_extension/satd_report_bge.md) · code is in the [Pipeline B notebook](experiments/02_pipeline_b_paper_data/glm_pipeline_artifacts_separated.ipynb), section "Cell 5c"

---

## Experiment 4: inference on 458,232 real issues

**Question.** What happens when we run our models on a large set of real, unlabelled issues?

**Method.** The Pipeline A issue models (Qwen3 + XGBoost; identification 0.798, categorization 0.941) scored each issue three ways:
title only, description only, and both together. It ran on Kaggle with two T4 GPUs, and 100% of the rows were classified.

**Results**

| Text used | Flagged as SATD | Share |
|---|---:|---:|
| Title only | 175,213 | 38.2% |
| Description only | 269,814 | 58.9% |
| Title + description | 252,778 | 55.2% |

**How to read this.** These are model predictions, not a measured SATD rate. There are no labels to check them against, and the
identification model is the weaker of the two. 16.3% of descriptions were cut at 256 tokens. The saved summary shows only 0/1, not the type of debt.

**Files.** [Notebook](<experiments/04_inference_458k_issues/satd-classifications-optimized V2.ipynb>) · [report](experiments/04_inference_458k_issues/satd_new_issue_inference_v2.md) · [run log](experiments/04_inference_458k_issues/README.md) · a small offline version runs in the [demo](Demo/)

---

## Experiment 5: SATD written by AI coding agents

**Question.** Experiments 1–4 study debt admitted by people. How does SATD change when an AI agent (Copilot, Devin, Cursor, Claude Code, Jules) writes the code?

Two kinds of SATD are counted separately throughout:

| Kind | Meaning | Example |
|---|---|---|
| **Explicit** | Uses a well-known marker word | "TODO", "FIXME", "hack", "workaround" |
| **Implicit** | Admits the same thing without a marker word | "for now", "placeholder", "in a real implementation" |

Full details: [experiment folder](experiments/05_ai_agent_satd/) · [plain-language story (PDF)](experiments/05_ai_agent_satd/reports/The_Story_So_Far.pdf) · [supervisor update (PDF)](experiments/05_ai_agent_satd/reports/AI_SATD_Supervisor_Update.pdf)

### 5.1 Checking the starting paper

We started from [Brahmi et al., MSR 2026](https://doi.org/10.1145/3793302.3793588), which reports that humans write more SATD than AI agents. Recomputing its totals shows that the answer depends on what you divide by:

| SATD per 100 … | AI | Human | Who has more |
|---|---:|---:|---|
| commits | 2.40 | 4.25 | Human |
| comments | 0.97 | 1.60 | Human |
| changed files | 0.53 | 0.38 | AI |

In its fix-tracking file, 8 fixes are dated before the debt appeared, and one commit accounts for 45 of the 233 dated removals. So we did our own counting.
([numbers](experiments/05_ai_agent_satd/results/ml_results_D_paper_reanalysis.json))

### 5.2 Building our own dataset

We parsed every code patch in [AIDev v4](https://huggingface.co/datasets/hao-li/AIDev) and kept only comments on newly added lines.
Merge commits, copied or generated files, very large commits and commits with an unclear author were removed.

| | AI | Human | Total |
|---|---:|---:|---:|
| Commits analysed | 69,483 | 14,935 | 84,418 from 4,236 repositories |
| Distinct SATD comments | 4,755 | 960 | 5,715 from 1,057 repositories |

Dataset: [`satd_ai_vs_human.csv`](experiments/05_ai_agent_satd/data/processed/satd_ai_vs_human.csv)

### 5.3 Do AI agents admit debt differently?

Yes. An odds ratio below 1 means AI commits do it less, and above 1 means they do it more. Brackets are 95% confidence intervals.

| Comparison of AI with human commits | Explicit SATD | Implicit SATD |
|---|---:|---:|
| Share of commits that add it (AI vs human) | 1.9% vs 2.8% | 2.3% vs 0.6% |
| **Same size, language and position (main measure)** | **0.50** [0.40, 0.62] | **2.45** [1.91, 3.14] |
| Within the same repository | 0.62 [0.54, 0.71] | 3.30 [2.63, 4.14] |
| Within the same pull request | 0.71 [0.58, 0.86] | 4.44 [3.31, 5.95] |

With both kinds counted together, the odds ratio is 0.82 [0.67, 1.01], so **we can't say that AI writes more or less SATD overall. It words it differently.**

The 64-keyword list used by the paper finds 86% of the human comments in our dataset but only 47% of the AI ones.

> **Update from experiment 6.** The implicit result did not repeat on new commits ([6.3](#63-does-the-main-finding-repeat-on-new-commits)).
> The 86% and 47% count only debt that our own two lists had already found, so they show how far the lists overlap, not how much debt is found in total ([6.2](#62-how-much-debt-do-both-lists-miss)).

**What happens afterwards, inside the pull request**
- AI-written explicit SATD is removed sooner (hazard ratio 2.80 [2.13, 3.70]), mostly by AI commits. In 34% of all removals the same commit also added new SATD, so part of this is rewording.
- Pull requests that add explicit SATD are merged less often (59% vs 75%). After adjustment the odds ratio is 0.76 [0.64, 0.91]. This is an association, not a cause.

### 5.4 Are the word lists accurate?

An AI assistant labelled 150 comments without seeing who wrote them. **Human raters still need to confirm these labels.**

| Matched by | AI-written | Human-written |
|---|---:|---:|
| Explicit list | 22 of 25 were real SATD | 24 of 25 |
| Implicit list | 19 of 25 | 15 of 25 |
| Only the paper's loose words ("fix", "implement") | 1 of 25 | 2 of 25 |

### 5.5 Are our earlier scores inflated?

Very likely. The paper's files mix original comments with machine-made paraphrases. With a random split, **73–79% of the SATD test rows have a copy or
paraphrase in the training data**. We compared a random split with one that keeps copies together and scores only original comments:

| Artifact | Identification: random | Corrected | Categorization: random | Corrected |
|---|---:|---:|---:|---:|
| Code comments | 0.97 | 0.91 | 0.96 | **0.68** |
| Issues | 0.90 | 0.77 | 0.96 | **0.73** |
| Commits | 0.92 | 0.77 | 0.99 | **0.67** |
| Pull requests | 0.90 | 0.74 | 0.98 | **0.53** |

These are word-based linear models (TF-IDF + SVM), **not** our Qwen3, E5 or BGE-M3 models. XGBoost on the same word features falls in the same way.
Paraphrases were matched to originals by text similarity, so some matches will be wrong.

Rare classes suffer most because they hold so few real comments. Pull requests, for example, have only 20 original requirement-debt comments.

**What this means.** Experiments 1–3 need a re-run with the corrected split. Until then, treat the claim that frozen embeddings beat BERT as unconfirmed.

### 5.6 Do detectors trained on human SATD work on AI-written SATD?

Only when a marker word is present. We trained on the paper's code comments and tested on the SATD comments published by Brahmi et al.:

| Share of SATD comments found | AI-written | Human-written |
|---|---:|---:|
| All comments | 86% | 84% |
| With a marker word (TODO, FIXME, hack …) | 94% | 92% |
| **Without a marker word** | **23%** | **29%** |

Typing AI-written SATD into our four classes reaches 0.69 [0.48, 0.75]. A further 30% of the AI comments fall outside the four classes, for example dependency or compatibility debt.

### 5.7 Can you tell AI-written SATD from human-written SATD?

Not from the text of keyword-matched comments. With whole repositories held out, the classifier scores 0.52 AUC, where 0.50 is guessing.

### Limits of experiment 5

- The word-list labels come from an AI assistant, and each group has only 25 comments.
- The implicit phrase list is our own and is not complete.
- The human commits come from inside AI-agent pull requests, so they may not represent ordinary human work.
- This experiment measured nothing after the merge. The later [MIDE study](research/implicit_ai_satd/) followed 300 merged items.

---

## Experiment 6: does the implicit-debt finding hold?

**Question.** Experiment 5 found that AI agents admit debt in quiet words. The later [MIDE study](research/implicit_ai_satd/) built a detector for that debt and reported that it finds 56% of it. Do these claims survive stricter checks?

**Short answer.** Only partly.

| Earlier claim | Earlier result | Result now | Verdict |
|---|---|---|---|
| AI writes less explicit debt | odds ratio 0.50 | 0.69 [0.52, 0.91] | **Holds**, but weaker |
| AI writes more implicit debt | odds ratio 2.45 | 1.09 [0.73, 1.65] | **Did not repeat** |
| MIDE finds 56% of implicit AI debt | 56% at 5.3% false alarms | MIDE-style model: 44%, or 22% with the phrases hidden | **Inflated by the phrase list** |
| The keyword list finds 47% of AI debt | 47% | Both lists together find about 26% of all AI debt | **Too optimistic** |
| Paraphrase copies inflate scores | word models, small encoders | fine-tuned RoBERTa too | **Confirmed, and wider** |
| Embeddings beat BERT at typing debt | 0.90–0.96 | Not re-run | **Still unconfirmed** |

> **The labels behind 6.2 and 6.4 were made by AI assistants, not people.** Those results are provisional until two people label the [rater sheet](experiments/06_implicit_debt_retest/08_for_human_raters/human_rater_sheet.xlsx).

Full details: [experiment folder](experiments/06_implicit_debt_retest/) · [report (PDF)](experiments/06_implicit_debt_retest/REPORT.pdf) · [plan and every change to it](experiments/06_implicit_debt_retest/02_protocol/PROTOCOL.md) · [audit](experiments/06_implicit_debt_retest/09_audit/audit_report.md)

### 6.1 Did the detector learn debt, or the phrase list?

The phrases that *define* implicit debt, such as "for now", are also inputs to MIDE. So we hid them and tested again, on 2,516 implicit comments and 3,754 ordinary ones. All models were trained on human comments.

| Implicit debt found, at 5% false alarms | Phrases visible | Phrases hidden |
|---|---:|---:|
| Word features | 37% | 21% |
| MIDE's hand-made features only | 43% | 17% |
| RoBERTa embedding | 26% | 19% |
| **MIDE-style** (embedding + features) | **44%** | **22%** |
| Fine-tuned RoBERTa | 9% | 9% |

- **The phrases cause the drop, not the damaged text.** Deleting a different piece of the same length leaves word features at 38%.
- **There is some real signal beyond the list.** Text models trained on AI comments with the phrases hidden still recognise phrase types they never saw (average AUC 0.80–0.82, where 0.50 is guessing).

This is a rebuild in MIDE's style, **not** the original MIDE. Hiding a phrase also removes some meaning, so the true effect of the list may be smaller.
([scores](experiments/06_implicit_debt_retest/05_results/q1_summary.csv) · [figure](experiments/06_implicit_debt_retest/07_figures/fig1_circularity.png))

### 6.2 How much debt do both lists miss?

Two AI labellers judged 2,700 comments from new commits without seeing who wrote them. They agreed well: κ = 0.89 overall, and 0.75 on comments that no list matched.

| | AI, 2026 | Other, 2026 | Human, 2020–21 |
|---|---:|---:|---:|
| **Debt that both lists miss** | **74%** [55, 83] | 64% [37, 77] | 29% [11, 41] |
| All debt, per 1,000 comments | 8.4 | 18.7 | 20.4 |
| With an explicit marker | 1.9 | 6.3 | 13.8 |
| Without a marker | 6.5 | 12.4 | 6.7 |

AI code and older human code hold about the same amount of *unmarked* debt (6.5 and 6.7). AI code has far fewer TODO-style markers. So a better claim may be **"AI marks less of its debt"**, not "AI hides more debt".

**Be careful with the 74%.** It rests on 11 comments. The first labelling round alone gives 87%, and the second gives 59%.
([numbers](experiments/06_implicit_debt_retest/05_results/q2_missed_debt.json) · [figure](experiments/06_implicit_debt_retest/07_figures/fig2_missed_debt.png))

### 6.3 Does the main finding repeat on new commits?

We mined 48,149 commits from 98 repositories: 15,199 by AI, 21,065 others from 2026, and 11,885 from 2020–21. The rules were fixed before any debt was counted.

| AI compared with other 2026 commits | Explicit SATD | Implicit SATD |
|---|---:|---:|
| Experiment 5 (AIDev, 2025) | 0.50 [0.40, 0.62] | 2.45 [1.91, 3.14] |
| **New commits (main measure)** | **0.69** [0.52, 0.91] | **1.09** [0.73, 1.65] |
| New commits, without one repository full of generated code | 0.71 [0.54, 0.94] | 0.91 [0.65, 1.25] |

Three things could explain the difference:
- AIDev includes unfinished commits inside pull requests. The new data holds only merged code.
- "Other" commits may contain AI work that nobody disclosed, which pulls the ratio towards 1.
- Agents may have changed since 2025.

The implicit list also works badly on new code: 61% of its AI matches are generated text such as "placeholder for future optional parameters".
This does not prove experiment 5 wrong, but we can't present its implicit result as a general fact about AI agents.
([full table](experiments/06_implicit_debt_retest/05_results/fresh_replication.md) · [dataset](experiments/06_implicit_debt_retest/03_data/fresh2026/) · [figure](experiments/06_implicit_debt_retest/07_figures/fig3_replication.png))

### 6.4 Can any detector find the missed debt?

Not well. We tested 15 detectors on 2,460 comments that no list matched. 36 of them are debt, and no model had trained on the same repositories.

- AUC runs from 0.62 to 0.81 and the intervals overlap, so **no detector clearly wins**.
- MIDE-style models have the two highest scores (0.81 and 0.80), so the idea may still be useful.
- Real debt is about 1% of these comments. At 5% false alarms, only about 3 to 8 of every 100 flagged comments would be real debt.

([scores](experiments/06_implicit_debt_retest/05_results/q3_blind_test_with_ft.csv) · [figure](experiments/06_implicit_debt_retest/07_figures/fig5_blind_test.png))

### 6.5 Does the paraphrase leak affect fine-tuned models?

Yes. This extends [5.5](#55-are-our-earlier-scores-inflated) to a fine-tuned transformer. The table shows macro F1 for typing SATD with a random split, and with copies kept together and only original comments scored.

| Model | Commits: random | Corrected | Pull requests: random | Corrected |
|---|---:|---:|---:|---:|
| Word features | 0.99 | **0.63** | 0.98 | **0.53** |
| **Fine-tuned RoBERTa** | 0.93 | **0.53** | 0.90 | **0.45** |
| RoBERTa embedding + logistic regression | 0.88 | **0.44** | 0.85 | **0.40** |
| RoBERTa embedding + XGBoost | 0.87 | **0.36** | 0.86 | **0.32** |

Without the leak, plain word features beat RoBERTa on both. Qwen3, E5 and BGE-M3 still need this test.
([scores](experiments/06_implicit_debt_retest/05_results/q5_summary.csv) · [figure](experiments/06_implicit_debt_retest/07_figures/fig4_leakage.png))

### 6.6 What went wrong along the way

- **Mining.** 142 repositories were tried and 98 kept. 40 did not qualify, 2 timed out, 1 failed and 1 stalled. Mining restarted twice to fix how AI authorship is detected, before any debt was counted.
- **Models.** Hugging Face could not be reached, so RoBERTa came from a spaCy package, and Qwen3, E5, BGE-M3 and the original MIDE were not tested. Only RoBERTa's top 4 layers were fine-tuned, on a CPU.
- **Audit.** It found intervals that were too narrow, training data that shared repositories with the blind test, and one incomplete run. These were fixed, and the numbers above are from after the fixes.

The [experiment README](experiments/06_implicit_debt_retest/README.md#what-went-wrong-and-what-was-done) lists every problem and what was done about it.

### Limits of experiment 6

- The labels come from AI, and one labeller already knew the project's hypothesis. The auditor was also one of the two labellers, so label quality has not been checked independently.
- Only 36 debt comments fall outside the lists, so the detectors can't be ranked.
- 2020–21 is a different era, not just a time without AI agents.
- The plan changed along the way, including a second labelling round decided after seeing the first. Every change is in the [protocol](experiments/06_implicit_debt_retest/02_protocol/PROTOCOL.md).

---

## What to do next

1. **Two people label the 400-comment sheet** from experiment 6 and report Cohen's κ. Use [`human_rater_sheet.xlsx`](experiments/06_implicit_debt_retest/08_for_human_raters/human_rater_sheet.xlsx), one copy each. The results in 6.2 and 6.4 depend on it.
   Two older sheets are also still open: [150 comments](experiments/05_ai_agent_satd/data/processed/rater_sheet_blind.xlsx) (experiment 5) and [240 comments](research/implicit_ai_satd/human_validation/rater_sheet_blind_v2.xlsx) (MIDE study).
2. **Change the claims in the MIDE paper.** Present implicit debt as an AIDev result that did not repeat on merged 2026 code. The title "Hidden in Plain Sight" is already used by [another SATD paper](https://arxiv.org/abs/2511.01529).
3. **Find out why the new commits differ.** Compare debt before and after merging in the same pull requests.
4. **Re-run the embedding models with the corrected split, and test MIDE with the phrases hidden.** [`kaggle_gpu_transfer.ipynb`](experiments/05_ai_agent_satd/notebooks/kaggle_gpu_transfer.ipynb) is ready for Qwen3 + XGBoost and CodeBERT but **has never been run**. E5 and BGE-M3 would need to be added.
5. **Build a benchmark:** about 2,000 comments labelled by people and chosen *without* any phrase list. This is the proposed main thesis contribution. It replaces the earlier plan to label 1,000 comments for an implicit-SATD detector.
6. Older open items: repeat the measures on AIDev v5, save the debt type for the 458k issues, and try the [keyword features](data/keywords/).
