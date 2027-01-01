# Experiments

Each folder holds one experiment: its code, results and report. The numbers follow the order in which the work was done.
For the full story with results, read [`EXPERIMENTS.md`](../EXPERIMENTS.md).

| Folder | What it is | Old location |
|---|---|---|
| [`01_pipeline_a_from_scratch/`](01_pipeline_a_from_scratch/) | Rebuild from 31 sources, Qwen3 and E5 | `notebooks/`, `results/` |
| [`02_pipeline_b_paper_data/`](02_pipeline_b_paper_data/) | The paper's own data, Qwen3 and E5. The notebook also holds the BGE-M3 code | `navid-experiment/` |
| [`03_bge_m3_extension/`](03_bge_m3_extension/) | BGE-M3 report | `navid-experiment/` |
| [`04_inference_458k_issues/`](04_inference_458k_issues/) | Pipeline A models on 458,232 real issues | `musaddiq_rafi/` |
| [`05_ai_agent_satd/`](05_ai_agent_satd/) | SATD written by AI coding agents | separate folder, `ai-satd-study` |
| [`06_implicit_debt_retest/`](06_implicit_debt_retest/) | Re-test of experiment 5 and the [MIDE study](../research/implicit_ai_satd/) on new commits | separate folder, `SATD_next_step_study` |

**Adding an experiment.** Create `07_short_name/` with a `README.md` (question, method, result, files), put small outputs in `results/`,
and add a row here and a section in `EXPERIMENTS.md`.
