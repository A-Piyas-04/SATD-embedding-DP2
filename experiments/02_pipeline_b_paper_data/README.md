# Experiment 2: Pipeline B, the paper's own data

**Question.** Did identification fail in Pipeline A because of the embeddings or because of the data?
**Answer.** Mostly the data. On the paper's files, finding SATD is competitive with BiLSTM. Summary: [`EXPERIMENTS.md`](../../EXPERIMENTS.md#experiment-2-pipeline-b-the-papers-own-data).

| File | What it is |
|---|---|
| [`glm_pipeline_artifacts_separated.ipynb`](glm_pipeline_artifacts_separated.ipynb) | All the code for Qwen3, E5 **and BGE-M3** (experiment 3) |
| [`pipeline_b_paper_data.md`](pipeline_b_paper_data.md) | Method in detail |
| [`satd_report.md`](satd_report.md) · [PDF](satd_report.pdf) | Report on Qwen3 and E5, compared with Pipeline A |
| [`results/glm_pipeline_results.txt`](results/glm_pipeline_results.txt) | All scores, including BGE-M3 |
| [`results/experiment_metrics_summary.csv`](results/experiment_metrics_summary.csv) | Qwen3 and E5 scores as CSV |

> **Caution.** The input files already contain paraphrases, so a random split leaks copies into the test set and these scores are probably too high.
> See [5.5](../../EXPERIMENTS.md#55-are-our-earlier-scores-inflated).
