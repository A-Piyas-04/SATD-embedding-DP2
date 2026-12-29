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

> **Read this before quoting any score from experiments 1–3.** Experiment 5 found that the training data contains
> machine-made paraphrases of the same comments, and that a random split puts copies of test comments into the training set.
> Simple word-based models drop sharply once this is corrected (for example 0.96 → 0.68). Our embedding models have
> **not** been re-run with the corrected split yet, so their scores are probably too high by an unknown amount.
> See [5.5](#55-are-our-earlier-scores-inflated).

**How the experiments connect**

```
1  Pipeline A ──► good at typing SATD, poor at finding it. Is that the encoder or the data?
2  Pipeline B ──► the data. On the paper's files, finding SATD works too
3  BGE-M3 ─────► a third encoder changes little
4  458k issues ► the Pipeline A issue models, used at scale
5  AI agents ──► new question: what about SATD written by AI? Also shows that 1–3 need a corrected re-run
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
- Nothing after the merge has been measured yet.

---

## What to do next

1. **Two people label the 150-comment sample** and report Cohen's κ. Use [`rater_sheet_blind.xlsx`](experiments/05_ai_agent_satd/data/processed/rater_sheet_blind.xlsx), one copy each.
2. **Re-run the embedding models with the corrected split.** [`kaggle_gpu_transfer.ipynb`](experiments/05_ai_agent_satd/notebooks/kaggle_gpu_transfer.ipynb) is ready for Qwen3 + XGBoost and CodeBERT but **has never been run**. E5 and BGE-M3 would need to be added.
3. Label about 1,000 comments and train a detector for implicit SATD. This is the proposed main thesis contribution.
4. Repeat the measures on AIDev v5, and follow merged SATD up to the current version of each repository.
5. Older open items: save the debt type for the 458k issues, and try the [keyword features](data/keywords/).
