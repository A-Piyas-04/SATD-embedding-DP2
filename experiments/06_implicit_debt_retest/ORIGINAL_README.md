# Next-step study: technical debt admitted in AI-written code

**Start with `REPORT.pdf`** (the same text is in `REPORT.md`).

| Folder | What is inside |
|---|---|
| `01_literature/` | Papers, datasets, review, and the ranked research gaps with a novelty check |
| `02_protocol/` | The plan written before the experiments, and every later change |
| `03_data/fresh2026/` | New dataset: 48,149 commits from 98 repositories, with SATD comments |
| `03_data/blind_labels/` | 2,700 blind-labelled comments, the labelling guide and the answer keys |
| `04_code/` | All code, numbered in running order |
| `05_results/` | All scores as CSV and JSON |
| `06_models/` | Two fine-tuned RoBERTa models (top layers only) |
| `07_figures/` | Report figures |
| `08_for_human_raters/` | **Your next step:** a sheet for two people to fill in |
| `09_audit/` | Independent audit, written before the fixes listed in the protocol |

## Important
- Labels in `03_data/blind_labels` were made by AI, not people.
- Give raters only `human_rater_sheet.xlsx`. Do not give them the KEY files or this package.
- Comment texts are copied from public GitHub projects and keep those projects' licences. Check them before publishing the dataset.

## Run it again
1. `pip install -r requirements.txt`
2. Clone https://github.com/A-Piyas-04/SATD-embedding-DP2 and set `SATD_REPO` to that folder.
3. `bash 04_code/get_external.sh` downloads the Sutoyo files (left out here because they contain email addresses) and the RoBERTa weights.
4. Set `ROBERTA_DIR` to the converted `roberta` folder.
5. In `04_code/`: `01_circularity.py light`, `01_circularity.py ft`, `01b`, `02_leakage.py commit-messages light`, then `... ft 5`, the same for `pull-requests`,
   `02b`, `03`, `05_evaluate_labels.py ft`, `08_figures.py`. The fine-tuning steps took a few hours on a slow 2-core CPU.
- `fresh_mine.py` clones repositories again, so new commits will change the counts slightly. `04` and `04b` redraw the samples; the ones used are already saved.
- Try a model: `python 09_predict.py aidev_masked "Good enough until we have real pagination"`
