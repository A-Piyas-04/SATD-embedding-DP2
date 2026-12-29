# Experiment 3: BGE-M3 as a third encoder

**Question.** Does a different encoder change the picture?
**Answer.** Only slightly. BGE-M3 + XGBoost has the best average (0.926), just ahead of Qwen3 (0.925) and E5 (0.921). Summary: [`EXPERIMENTS.md`](../../EXPERIMENTS.md#experiment-3-bge-m3-as-a-third-encoder).

| File | What it is |
|---|---|
| [`satd_report_bge.md`](satd_report_bge.md) · [PDF](satd_report_bge.pdf) | Report |
| [Pipeline B notebook](../02_pipeline_b_paper_data/glm_pipeline_artifacts_separated.ipynb) | Code, section "Cell 5c" |
| [Pipeline B results](../02_pipeline_b_paper_data/results/glm_pipeline_results.txt) | All scores, including BGE-M3 |

The data and split are the same as in Pipeline B, so the same [caution](../02_pipeline_b_paper_data/README.md) applies.
