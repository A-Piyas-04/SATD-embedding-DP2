# Experiment 1: Pipeline A, rebuild from 31 sources

**Question.** Can frozen embeddings with a light classifier match BiLSTM and BERT on a dataset we build ourselves?
**Answer.** For typing SATD, yes on three of four artifacts. For finding SATD, no. Summary: [`EXPERIMENTS.md`](../../EXPERIMENTS.md#experiment-1-pipeline-a-rebuild-from-31-sources).

| File | What it is |
|---|---|
| [`full_pipeline.ipynb`](full_pipeline.ipynb) | All the code, phases 1–6 |
| [`pipeline_a_from_scratch.md`](pipeline_a_from_scratch.md) | Method in detail |
| [`results/phase5_results_summary.csv`](results/phase5_results_summary.csv) | Scores of all 32 models |
| [`results/phase6_identification_comparison.csv`](results/phase6_identification_comparison.csv) | Finding SATD, against BiLSTM |
| [`results/phase6_categorization_comparison.csv`](results/phase6_categorization_comparison.csv) | Typing SATD, against BERT |
| [`results/SATD_Findings_Summary.pdf`](results/SATD_Findings_Summary.pdf) | Short PDF summary (June 2026) |

Data, embeddings and trained models are on [Google Drive](../../data/README.md).

> **Caution.** Paraphrases were made before the split, so these scores are probably too high. See [5.5](../../EXPERIMENTS.md#55-are-our-earlier-scores-inflated).
