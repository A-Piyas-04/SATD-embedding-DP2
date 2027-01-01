# Experiment 6: does the implicit-debt finding hold?

**Question.** Experiment 5 and the [MIDE study](../../research/implicit_ai_satd/) say that AI agents admit debt in quiet words such as "for now", and that the MIDE detector finds it. Do those claims survive stricter checks?

**Answer.** Only partly. "AI writes less explicit debt" repeated on new 2026 commits. "AI writes more implicit debt" did not. Detector scores fall by about half when the phrases that define implicit debt are hidden.

Results on one page: [`EXPERIMENTS.md`](../../EXPERIMENTS.md#experiment-6-does-the-implicit-debt-finding-hold). Full report: [`REPORT.pdf`](REPORT.pdf) (same text in [`REPORT.md`](REPORT.md)).

> **The labels in this experiment were made by AI, not people.** The missed-debt figures and the blind detector test depend on them and stay provisional until two people fill in the [rater sheet](08_for_human_raters/human_rater_sheet.xlsx).

The analysis was done with an AI assistant on 31 December 2026 and copied here from a separate folder, `SATD_next_step_study`. Every copied file is unchanged. The package's own README is kept as [`ORIGINAL_README.md`](ORIGINAL_README.md).
The numbered folder names are kept because the scripts depend on them.

## What is where

| Folder | Contents |
|---|---|
| [`01_literature/`](01_literature/) | Review of 41 sources, dataset list, and research gaps with a novelty check |
| [`02_protocol/`](02_protocol/PROTOCOL.md) | The plan written before the experiments, and every later change |
| [`03_data/fresh2026/`](03_data/fresh2026/) | New dataset: 48,149 commits from 98 repositories, their SATD comments, and a sample of comments no list matched. It has its [own protocol](03_data/fresh2026/PROTOCOL.md) |
| [`03_data/blind_labels/`](03_data/blind_labels/) | The 2,700 comments that were labelled blind, and the [labelling guide](03_data/blind_labels/RUBRIC.md) |
| [`04_code/`](04_code/) | All scripts, numbered in running order |
| [`05_results/`](05_results/) | All scores. `q1` hidden phrases, `q2` missed debt, `q3` blind detector test, `q5` leakage, `fresh_*` replication (Q4) |
| [`06_models/`](06_models/) | Two fine-tuned RoBERTa models. **Not in git** |
| [`07_figures/`](07_figures/) | The five report figures |
| [`08_for_human_raters/`](08_for_human_raters/) | **Next step:** a sheet of 400 comments for two people |
| [`09_audit/`](09_audit/audit_report.md) | Audit of the first results. It describes the state **before** the fixes |

## What went wrong, and what was done

| Problem | What was done |
|---|---|
| **Mining:** 142 repositories tried, 98 kept. 40 did not qualify, 2 timed out (Expensify/App, mastra-ai/mastra), 1 failed (wailsapp/wails) and 1 stalled (OrchardCMS/OrchardCore) | Left out and [logged](05_results/fresh_mining_log.txt). Very large, active projects are under-represented |
| The script that detects AI authorship missed some disclosures, then matched people named Claude | Fixed, and mining restarted from zero twice, before any SATD was counted |
| Hugging Face could not be reached | RoBERTa came from a spaCy package, which had trained it further. Qwen3, E5, BGE-M3 and the original MIDE were **not** tested |
| Only a slow 2-core CPU | Fine-tuning covers the top 4 of 12 layers and, for Q1 and Q3, at most 2,400 training texts |
| Only 11 hidden debt comments in the first AI sample | 1,500 more comments were labelled. This was decided **after** seeing round 1, and the two rounds disagree (87% and 59% missed) |
| Audit: intervals for missed debt were too narrow | Recomputed by resampling whole repositories |
| Audit: 91% of the blind test came from repositories also used in training | Those repositories were removed from training |
| Audit: recall was not matched for comment length | Recomputed on length-matched controls |
| Audit: one leakage run was incomplete (pull requests, RoBERTa + XGBoost, no paraphrases) | Removed from the table |
| Audit: names were left in some comments | Redacted in the data |
| "placeholder for future …" in generated code counts as implicit debt: 61% of AI matches and 92% of 2020–21 matches | **Not fixed.** The main table keeps it, because it was found after the results. A check without it is reported |

The auditor was also one of the two AI labellers, so the label quality has not been checked independently.

## Files that are not in git

| File | Why | Where to get it |
|---|---|---|
| `KEY_*.csv`, `labels_*.csv`, `05_results/q3_scores.csv` | They reveal the answers to human raters | On the computer where this experiment was imported. Commit them after the human labelling |
| `06_models/*.pt` (2 × 57 MB) | Too large | Same place. They still need to be uploaded to Google Drive |
| `03_data/external/*.csv` | They contain email addresses | `04_code/get_external.sh` downloads them |
| `roberta/` | Large download | `04_code/get_external.sh` builds it |

Steps 05 to 07 and `09_audit/audit_recompute.py` need the first group, so they do not run from a fresh clone.

## Reproduce

```bash
cd experiments/06_implicit_debt_retest
pip install -r requirements.txt
export SATD_REPO="$(cd ../.. && pwd)"      # this repository
bash 04_code/get_external.sh               # paraphrase files and RoBERTa weights
export ROBERTA_DIR="$PWD/roberta"

cd 04_code
python 01_circularity.py light && python 01_circularity.py ft
python 01b_span_control.py
python 02_leakage.py commit-messages light && python 02_leakage.py commit-messages ft 5
python 02_leakage.py pull-requests light   && python 02_leakage.py pull-requests ft 5
python 02b_summarise_q5.py                 # leakage table
python 03_summarise_q1.py                  # hidden-phrase table
python 05_evaluate_labels.py ft            # missed debt and blind detector test
python 08_figures.py
```

- The `ft` steps took a few hours on the original machine.
- `fresh_mine.py` clones the repositories again, so new commits will change the counts.
- `fresh_stats.py stats` rebuilds the replication results. First change `OLD`, near the top, to the path of experiment 5's `measures.json`.
- `04` and `04b` redraw the samples. The ones used are already saved.

## Checked after the import

On 1 January 2027 these steps were re-run on a copy, starting from the saved data and model scores:

| Step | Result |
|---|---|
| Replication on new commits (`fresh_stats.py`) | Same as the saved results |
| Hidden phrases (`03`), leakage (`02b`), missed debt (`05`) | Same as the saved results |
| Blind detector test (`05`), word features and hand-made features only | Same as `q3_blind_test_with_ft.csv`. The saved `q3_blind_test.csv` is from a slightly older run (differences up to 0.025), so **use the `_with_ft` file** |

**Not re-run:** mining, labelling, and everything that trains or uses RoBERTa.

## Sources and licences

Comment texts come from public GitHub projects and stay under those projects' licences. Check them before publishing the dataset.
RoBERTa weights: spaCy `en_core_web_trf` 3.8.0 (MIT). Paraphrase data: Sutoyo et al. (Apache-2.0).
