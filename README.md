# SATD Embedding Comparison

Self-Admitted Technical Debt (SATD) is debt that developers admit in writing, such as *"TODO: hack, fix later"*. This project asks two things:

1. **Can frozen text embeddings with a light classifier find and type SATD** as well as purpose-trained BiLSTM and BERT models? (experiments 1–4)
2. **How does SATD change when an AI coding agent writes the code?** (experiments 5 and 6)

**New here? Read [`EXPERIMENTS.md`](EXPERIMENTS.md).** It covers every experiment in order, with results on one page.

| # | Experiment | Main result | Folder |
|---|---|---|---|
| 1 | Pipeline A: rebuild from 31 sources | Typing SATD beats BERT on 3 of 4 artifacts; finding SATD loses to BiLSTM on all 4 | [`01_pipeline_a_from_scratch`](experiments/01_pipeline_a_from_scratch/) |
| 2 | Pipeline B: the paper's own data | Finding SATD becomes competitive: the data recipe matters more than the encoder | [`02_pipeline_b_paper_data`](experiments/02_pipeline_b_paper_data/) |
| 3 | BGE-M3 as a third encoder | Best average (0.926), barely ahead of Qwen3 and E5 | [`03_bge_m3_extension`](experiments/03_bge_m3_extension/) |
| 4 | Inference on 458,232 real issues | 55% flagged as SATD (title + description); no ground truth | [`04_inference_458k_issues`](experiments/04_inference_458k_issues/) |
| 5 | SATD written by AI coding agents | AI words its debt differently, and the standard keyword list misses about half of it | [`05_ai_agent_satd`](experiments/05_ai_agent_satd/) |
| 6 | Does the implicit-debt finding hold? | Only partly: "less explicit debt" repeated on new commits, "more implicit debt" did not | [`06_implicit_debt_retest`](experiments/06_implicit_debt_retest/) |

> **Scores from experiments 1–3 need a re-run.** Experiment 5 found paraphrased copies of the same comments in both training and test data.
> In simple word-based models, correcting this lowers the score for typing SATD in code comments from 0.96 to 0.68.
> The embedding models have not been re-run yet, so treat their scores as provisional. [Details](EXPERIMENTS.md#55-are-our-earlier-scores-inflated)

---

## Where to find things

```
├── EXPERIMENTS.md        all experiments in order, with results  ← start here
├── experiments/          one folder per experiment: code, results, report
│   ├── 01_pipeline_a_from_scratch/
│   ├── 02_pipeline_b_paper_data/
│   ├── 03_bge_m3_extension/
│   ├── 04_inference_458k_issues/
│   ├── 05_ai_agent_satd/
│   └── 06_implicit_debt_retest/
├── research/             MIDE study and paper draft, tested in experiment 6
├── Demo/                 Flask demo of the issue classifier
├── data/                 keyword lists, and where to download the large files
├── docs/                 background: literature, method, configuration, reproduction
├── thesis/               DP2 report, presentation, thesis plan, literature notes
└── archive/              exact duplicates, safe to delete
```

Looking for an old folder such as `navid-experiment/` or `musaddiq_rafi/`? See the [table of old locations](experiments/README.md).

**On this page:** [Why](#why-this-project-exists) · [Findings](#findings) · [458k inference](#large-scale-inference-on-458k-new-issues-v2--executed) · [AI-agent SATD](#satd-written-by-ai-coding-agents) · [Design](#experimental-design) · [Data and models](#data-and-models) · [Setup](#setup) · [Limitations](#limitations) · [Next steps](#next-steps) · [Citation](#citation)

---

## Why this project exists

Developers routinely leave explicit traces of compromise in text: *"TODO: hack, fix later"*, *"tests missing for this module"*, *"docs outdated"*. That signal is **Self-Admitted Technical Debt (SATD)** — valuable because the author has already flagged that work remains, painful because no team can read every comment, issue, commit, and pull request by hand.

Two questions matter in practice, and experiments 1–4 treat them as **separate jobs**:

| Job | Question | Baseline it replaces |
|---|---|---|
| **Identification** | Is this text SATD or ordinary text? | GloVe + BiLSTM + AugGPT |
| **Categorization** | Given SATD, is it code/design (C/D), requirement (REQ), test (TES), or documentation (DOC) debt? | Fine-tuned BERT + AugGPT |

The core hypothesis: **frozen general-purpose embeddings + a lightweight XGBoost / logistic-regression head** can match or beat purpose-trained sequence models at a fraction of the training cost — but only if we are honest about *which data recipe* produced the numbers. Hence two pipelines (A and B) that share the same classifiers but differ in training distribution.

**Encoders tested:** `Qwen/Qwen3-Embedding-0.6B`, `intfloat/e5-large-v2`, `BAAI/bge-m3` (Pipeline B only). All are frozen, mean-pooled, L2-normalized. No BERT/BiLSTM fine-tuning is done here.

---

## Findings

These are the findings of experiments 1–3, before the correction described at the top of this page.

Scores are **macro F1** on a held-out test set (higher is better). Models are trained **separately per artifact**. The same embedding + classifier recipe is evaluated under **two data protocols** — do not average A and B into one "our F1".

| | Pipeline A | Pipeline B |
|---|---|---|
| **Trained on** | 31 SATD sources merged, then T5 paraphrases so all five labels (incl. Not-SATD) have similar counts | The paper's four AugGPT files; Not-SATD stays the majority (~65–82%) |
| **Interpretation** | Multi-source rebuild — source mix and balance are **not** the paper's distribution | Closest to how the baseline numbers were produced |

XGBoost beat logistic regression in every recorded pair. Tables below use the **XGBoost** head. Commit baselines marked \* are the **supervisor replication** (BiLSTM 0.91, BERT 0.9804), not necessarily the published paper row.

### Identification (SATD vs not)

On Pipeline A, frozen embeddings **never** beat BiLSTM (worst drop: commits, −0.16). On Pipeline B the same stack is **close or better** on comments and pull requests; issues and commits stay slightly below BiLSTM.

| Artifact | BiLSTM baseline | A — best of Qwen3/E5 | B — Qwen3 | B — E5 | B — BGE-M3 |
|---|---:|---:|---:|---:|---:|
| Code comments | 0.939 | 0.915 (Qwen3) | **0.966** | 0.959 | 0.959 |
| Issues | 0.878 | 0.798 (Qwen3) | 0.866 | 0.863 | 0.853 |
| Pull requests | 0.862 | 0.792 (Qwen3) | 0.864 | **0.870** | 0.858 |
| Commits | 0.910\* | 0.751 (E5) | 0.892 | 0.882 | 0.901 |

**Reading:** "can we detect SATD at all?" tracks the **data protocol** more than the encoder choice. Equalizing Not-SATD with T5 (A) hurts identification; keeping the paper's Not-SATD majority (B) largely recovers it.

### Categorization (SATD type)

This result is **the same in both pipelines**. Frozen embeddings + XGBoost beat BERT on comments, issues, and pull requests in **both** pipelines. Commits are the exception: BERT stays ahead.

| Artifact | BERT baseline | A — best of Qwen3/E5 | B — Qwen3 | B — E5 | B — BGE-M3 |
|---|---:|---:|---:|---:|---:|
| Code comments | 0.882 | **0.904** (E5) | 0.947 | 0.958 | 0.956 |
| Issues | 0.899 | **0.941** (Qwen3) | 0.944 | 0.950 | **0.956** |
| Pull requests | 0.876 | **0.936** (E5) | 0.955 | 0.934 | **0.964** |
| Commits | 0.980\* | 0.959 (Qwen3) | 0.964 | 0.949 | 0.960 |

Pipeline B margins over BERT are larger than Pipeline A (e.g. pull requests: BGE-M3 **0.964** vs BERT **0.876**). No tested encoder reaches the 0.980 commit BERT number.

### What to take away

1. **Typing SATD (C/D vs REQ vs TES vs DOC) is where frozen embeddings shine** — cheaper than fine-tuning BERT, stronger on three of four artifacts in both pipelines.
2. **Finding SATD vs ordinary text is distribution-sensitive.** Pipeline B identification with XGBoost clusters tightly (Qwen3 0.897, E5 0.894, BGE-M3 0.893 mean across artifacts).
3. **XGBoost vs logistic regression matters more than Qwen3 vs E5 vs BGE-M3** on the same data. BGE-M3 + logistic regression (~0.85 combined) trails BGE-M3 + XGBoost (**0.926** combined on Pipeline B) by a wide margin.
4. **Headline averages (only inside one pipeline):** A Qwen3+XGB **0.8648**; B XGBoost combined — BGE-M3 **0.9261**, Qwen3 **~0.9248**, E5 **0.9206**.

---

## Large-scale inference on 458k new issues (V2 — executed)

> The controlled experiments answer "how accurate are we?". This section answers "what happens when we actually run the best issue model over nearly half a million real unseen issues?" — **this run is complete, and the output is published.**

**Notebook:** [`satd-classifications-optimized V2.ipynb`](experiments/04_inference_458k_issues/satd-classifications-optimized%20V2.ipynb) — optimized rewrite of the original single-GPU inference notebook, executed end-to-end on Kaggle (2× Tesla T4, free tier).

**What was classified:** `issue_202608272234.parquet` — **458,232 rows**, columns `ID, Title, Description`.

| Input profile (from the notebook's inspection cell) | Value |
|---|---|
| Rows | **458,232** |
| Missing descriptions | 29,128 (~6.4%; treated as empty string) |
| Mean title length | ~58 chars (~14 tokens) |
| Mean description length | ~929 chars, std ~4,701, max ~1.39M chars (heavy tail) |
| Descriptions exceeding the 256-token cap (~1,024 chars) | **16.3% truncated** |

**Models applied (Pipeline A issue heads):**

| Role | File (in `04_trained_models/`) | Pipeline A issue macro F1 |
|---|---|---|
| Identification | `identification_issue_qwen3_xgboost.joblib` | 0.798 |
| Categorization | `categorization_issue_qwen3_xgboost.joblib` | 0.941 |

Two-stage logic per text: identification first; rows predicted SATD are passed to the 4-class categorizer. Encoder: `Qwen/Qwen3-Embedding-0.6B`, frozen, `normalize_embeddings=True`, FP16, `max_seq_length=256`. Pooling/prompt handling kept identical to training so predictions stay comparable.

**Why V2 is fast enough for Kaggle free tier:**

| Optimization | Effect |
|---|---|
| One worker process per GPU (interleaved shards `rows[shard::2]`) | ~2× throughput, load-balanced |
| FP16 weights | ~1.5–2× faster on T4 tensor cores |
| 256-token cap | Removes the long-description attention tail |
| Length-sorted batching (`batch_size=128`) | Cuts padding waste — the biggest win on mixed lengths |
| Per-batch classify-and-discard | Never holds 3 × 458k × 1024 floats in RAM |
| Per-shard Parquet checkpoints + log streaming | Crash/timeout no longer loses the run |
| 4,000-row benchmark cell with runtime projection | Validates settings before the full run |

**Output (published):** [`satd_classification_results.parquet`](https://drive.google.com/file/d/1BTzQmgwanxi5YdCh4zQUGOf1XT5CR5g-/view?usp=drive_link) — **458,232 / 458,232 rows classified (100% coverage)**, merged from 2 shards with `row_pos`/`ID` alignment checks.

| Column | Content |
|---|---|
| `ID`, `Title`, `Description` | Echoed from input (NaN descriptions → `""`) |
| `Title_SATD` | Prediction from title alone |
| `Description_SATD` | Prediction from description alone |
| `Title_Description_SATD` | Prediction from `Title + " " + Description` |

**Observed label distribution in the executed notebook:**

| View | `0` (Not-SATD) | `1` (SATD) | SATD rate |
|---|---|---:|---:|
| Title only | 283,019 | 175,213 | **38.2%** |
| Description only | 188,418 | 269,814 | **58.9%** |
| Title + Description | 205,454 | 252,778 | **55.2%** |

> **Encoding note (important for reuse):** the executed notebook's summary cells show binary `0/1` values rather than the `Not-SATD / C/D / REQ / TES / DOC` strings described in the task spec. Treat `1` as SATD and `0` as Not-SATD for this artifact; the per-type breakdown (C/D, REQ, TES, DOC) is not present in the saved summary. Re-mapping or re-running the categorizer head with string labels is listed under [Limitations](#limitations). The notebook's own `SATD total = (col != "Not-SATD").sum()` line therefore overcounts — use the table above instead.

**What the distribution suggests:** descriptions carry substantially more debt signal than titles alone (+20.7 pp), while title+description sits between the two — consistent with issues where the title is a neutral feature request and the debt admission lives in the body. Full discussion, charts, and reproduction steps are in [docs/satd_new_issue_inference_v2.md](experiments/04_inference_458k_issues/satd_new_issue_inference_v2.md) and the [PDF report](experiments/04_inference_458k_issues/SATD_New_Issue_Inference_V2_Report.pdf).

---

## SATD written by AI coding agents

Experiment 5 mined 84,418 commits (69,483 by AI agents, 14,935 by people) from the public AIDev dataset and found 5,715 distinct SATD comments.

- **AI agents use fewer marker words and more soft phrases.** At equal commit size, language and position, AI commits have half the odds of explicit SATD such as TODO (odds ratio 0.50 [0.40, 0.62]) but about 2.5 times the odds of implicit SATD such as "for now" (2.45 [1.91, 3.14]).
- **Overall we can't say AI admits more or less debt.** With both kinds together the odds ratio is 0.82 [0.67, 1.01].
- **The usual keyword list misses about half of it.** It finds 86% of the human SATD comments in our dataset but 47% of the AI ones.
- **Detectors trained on human SATD rely on marker words.** A baseline finds 94% of AI-written SATD that has one and 23% of the rest.

The word lists were validated by an AI assistant on 150 comments, so human raters still need to confirm them.

**Experiment 6 re-tested these claims** on 48,149 commits from 98 repositories:

- **"Less explicit debt" repeated.** The odds ratio is 0.69 [0.52, 0.91].
- **"More implicit debt" did not repeat.** The odds ratio is 1.09 [0.73, 1.65], so treat the 2.45 above as a result about AIDev only.
- **Both phrase lists together miss most debt in AI code:** about 74%, with a plausible range of 55–83%. AI assistants made these labels, so this is provisional.
- **Detectors lean on the phrase list.** A MIDE-style detector finds 44% of implicit debt, and 22% once the defining phrases are hidden.

Details: [`EXPERIMENTS.md`](EXPERIMENTS.md#experiment-5-satd-written-by-ai-coding-agents) · [plain-language story (PDF)](experiments/05_ai_agent_satd/reports/The_Story_So_Far.pdf) · [dataset](experiments/05_ai_agent_satd/data/processed/satd_ai_vs_human.csv) · [experiment 6 report (PDF)](experiments/06_implicit_debt_retest/REPORT.pdf)

---

## Experimental design

This section covers experiments 1–4. Experiments [5](experiments/05_ai_agent_satd/README.md) and [6](experiments/06_implicit_debt_retest/README.md) have their own READMEs.

| | Identification | Categorization |
|---|---|---|
| **Task** | SATD vs Not-SATD | C/D, REQ, TES, DOC (SATD rows only) |
| **Baseline** | GloVe + BiLSTM + AugGPT | Fine-tuned BERT + AugGPT |
| **This work** | Frozen embeddings + XGBoost / logistic regression | Same |

Models are trained **separately per artifact**. Primary metric: **macro F1** on a held-out test set. Encoders are frozen (mean-pooled, L2-normalized).

**Labels:** Not-SATD, C/D (code or design), REQ, TES, DOC. Defect, Architecture, and Build labels are excluded, matching the reference study.

---

## Pipelines

| Pipeline | Data | Status |
|---|---|---|
| **[A — from-scratch](experiments/01_pipeline_a_from_scratch/pipeline_a_from_scratch.md)** | Merge of 31 sources, T5 paraphrasing to equalize five classes, split after augmentation | Phases 1–6 complete; issue heads deployed to 458k inference |
| **[B — paper data](experiments/02_pipeline_b_paper_data/pipeline_b_paper_data.md)** | Four AugGPT CSVs from the paper; Not-SATD majority kept; split before extra augmentation | Qwen3, E5, and BGE-M3 complete |
| **[New-issue inference V2](experiments/04_inference_458k_issues/satd_new_issue_inference_v2.md)** | 458k unseen issues through Pipeline A Qwen3+XGBoost issue heads (3 text views) | **Executed — output published (Parquet + PDF report)** |

Pipeline A includes the paper's own `data-augmentation-*` files among the 31 sources. Splitting after paraphrasing puts copies of a comment on both sides of the split. Pipeline B has the same problem, because the paper's files already contain paraphrases — see Limitations.

---

## Data and models

Embeddings, processed CSVs, and trained classifiers are not stored in git. Download them from:

- **[Pipeline A data and models (Google Drive)](https://drive.google.com/drive/folders/1E-jzrNGE2NyKEsrI8Ud9Phk3gx_8a2dD?usp=sharing)**
- **[Pipeline B data and models (Google Drive)](https://drive.google.com/drive/folders/1FUEQaElRBKlYnNHx5tRConDKHigb5BBr?usp=sharing)**

File inventory: [`data/README.md`](data/README.md).

Pipeline A folder:

```
SATD Project - Data & Models/
├── 01_raw_sources/        original 31 source files (zipped)
├── 02_processed_data/     cleaned, balanced, and split CSVs
├── 03_embeddings/         qwen3_*.npy, e5_*.npy
└── 04_trained_models/     classifier .joblib files (32 files)
```

**Large-scale inference files (separate Drive links):**

| File | Rows | Link |
|---|---|---|
| `issue_202608272234.parquet` (input: `ID, Title, Description`) | 458,232 | [Download](https://drive.google.com/file/d/1e9ZiR2VOglBilEEnJIfSWA_UkNudjEym/view?usp=sharing) |
| `satd_classification_results.parquet` (output: + `Title_SATD, Description_SATD, Title_Description_SATD`) | 458,232 | [Download](https://drive.google.com/file/d/1BTzQmgwanxi5YdCh4zQUGOf1XT5CR5g-/view?usp=drive_link) |

**Experiment 5:** the final dataset is in git. Its raw data (1.4 GB) downloads itself; see the [experiment README](experiments/05_ai_agent_satd/README.md#files-that-are-not-in-git).

**Experiment 6:** the new dataset and the scores are in git. The answer keys, AI labels and two fine-tuned models [are not](experiments/06_implicit_debt_retest/README.md#files-that-are-not-in-git).

---

## Setup

```bash
git clone https://github.com/A-Piyas-04/SATD-embedding-DP2.git
cd SATD-embedding-DP2
pip install -r requirements.txt
```

The requirements file covers experiments 1–4. Experiment 5 lists its own packages in its [README](experiments/05_ai_agent_satd/README.md#reproduce), experiment 6 has [its own file](experiments/06_implicit_debt_retest/requirements.txt), and the demo has [its own file](Demo/requirements.txt).

Place Drive downloads on the paths expected by the notebooks. GPU (CUDA) is required for embedding generation and Pipeline A paraphrasing; classifier training runs on CPU. The 458k inference requires a **2×T4 Kaggle session with internet on** (first run downloads the encoder from Hugging Face).

| Dependency | Version |
|---|---|
| pandas | ≥ 2.0 |
| numpy | ≥ 1.24 |
| scikit-learn | ≥ 1.3 |
| xgboost | ≥ 2.0 |
| transformers / sentence-transformers | ≥ 4.40 |
| torch | ≥ 2.0 |
| joblib / pyarrow | ≥ 1.3 / ≥ 14 (Parquet I/O) |

---

## Reproduce the 458k inference

1. Kaggle → Settings → Accelerator **GPU T4 x2**, Internet **on**.
2. Add two datasets: `issue_202608272234.parquet` and the `04_trained_models/` folder.
3. Open [`satd-classifications-optimized V2.ipynb`](experiments/04_inference_458k_issues/satd-classifications-optimized%20V2.ipynb), set `INPUT_PATH` / `MODEL_DIR`.
4. Run top-to-bottom: inspect → pre-download encoder → benchmark (4k rows, ~minutes) → full run → merge shards → summary.
5. Output lands at `/kaggle/working/satd_classification_results.parquet`. The published copy is linked above.

```python
# expected output schema
# ID, Title, Description, Title_SATD, Description_SATD, Title_Description_SATD
import pandas as pd
df = pd.read_parquet("satd_classification_results.parquet")
print(df[["Title_SATD","Description_SATD","Title_Description_SATD"]].apply(pd.Series.value_counts))
```

---

## Documentation

| Document | Purpose |
|---|---|
| [EXPERIMENTS.md](EXPERIMENTS.md) | Every experiment in order, with results and next steps |
| [experiments/](experiments/README.md) | Code, results and reports, plus where the old folders went |
| [docs/](docs/README.md) | Background documents, with a note on which ones to trust |
| [thesis/](thesis/README.md) | DP2 report, presentation, thesis plan, literature notes |

---

## Limitations

- **Paraphrased copies in training and test data (A and B):** Pipeline A splits after paraphrasing, and Pipeline B's input files already contain paraphrases. The scores of experiments 1–3 are probably too high, and by how much is not yet known. See [EXPERIMENTS.md, 5.5](EXPERIMENTS.md#55-are-our-earlier-scores-inflated).
- **AugGPT files inside the 31-source merge:** Pipeline A is a multi-source rebuild, not a raw-only corpus.
- **16.3% of descriptions truncated** at 256 tokens in the 458k run (512 tokens is more faithful, ~2× slower).
- **Output encoding:** the executed run's summary shows `0/1`, not per-type `C/D / REQ / TES / DOC` strings — verify the saved Parquet dtypes before citing type breakdowns.
- **No ground truth for the 458k issues:** the inference output is a model-labeled resource for triage/analysis, not an accuracy benchmark.
- **Single encoder deployed:** only Pipeline A Qwen3+XGBoost issue heads were run at scale; E5/BGE and Pipeline B heads remain un-deployed.
- **Experiment 5:** its word lists still need human validation, and its human commits come from inside AI-agent pull requests. See the [full list](EXPERIMENTS.md#limits-of-experiment-5).
- **Experiment 6:** its labels come from AI, not people, and only 36 debt comments fall outside the phrase lists. See the [full list](EXPERIMENTS.md#limits-of-experiment-6).

More on experiments 1–3: [docs/SATD_Research_Progress.md](docs/SATD_Research_Progress.md).

---

## Next steps

- [x] Pipelines A and B with Qwen3, E5 and BGE-M3
- [x] Inference on 458k issues
- [x] First study of SATD written by AI agents
- [x] Re-test of the AI findings on new 2026 commits (experiment 6)
- [ ] Two people label the [400-comment sheet](experiments/06_implicit_debt_retest/08_for_human_raters/human_rater_sheet.xlsx)
- [ ] Re-run the embedding models with the corrected split ([notebook ready](experiments/05_ai_agent_satd/notebooks/kaggle_gpu_transfer.ipynb), not run)
- [ ] Run the original MIDE with the defining phrases hidden
- [ ] Build a benchmark of about 2,000 comments chosen without any phrase list
- [ ] Save the debt type (C/D, REQ, TES, DOC) for the 458k issues

The full list is in [EXPERIMENTS.md](EXPERIMENTS.md#what-to-do-next).

---

## Citation

```bibtex
@misc{satd-embedding-dp2-2026,
  title  = {SATD Embedding Comparison: Frozen Embeddings vs BiLSTM/BERT with Application to 458k Unseen Issues},
  author = {SATD-embedding-DP2 contributors},
  year   = {2026},
  note   = {Qwen3-Embedding-0.6B + XGBoost (Pipeline A) deployed over 458,232 issues; three text views; Parquet + report published}
}
@misc{sutoyo2024deep,
  title  = {Deep Learning and Data Augmentation for Detecting Self-Admitted Technical Debt},
  author = {Sutoyo, E. and Avgeriou, P. and Capiluppi, A.},
  year   = {2024},
  eprint = {2410.15804},
  archivePrefix = {arXiv}
}
```
