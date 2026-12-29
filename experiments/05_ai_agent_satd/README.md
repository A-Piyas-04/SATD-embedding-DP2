# Experiment 5: SATD written by AI coding agents

**Question.** How does self-admitted technical debt change when an AI agent writes the code?
**Answer.** Agents admit debt in different words ("for now", "in a real implementation"), and the standard keyword list misses about half of it.
Results in one page: [`EXPERIMENTS.md`](../../EXPERIMENTS.md#experiment-5-satd-written-by-ai-coding-agents).

**Start here:** [`The_Story_So_Far.pdf`](reports/The_Story_So_Far.pdf) (plain language, for the team). [`AI_SATD_Supervisor_Update.pdf`](reports/AI_SATD_Supervisor_Update.pdf) is the short formal version.
The analysis was done with an AI assistant in December 2026 and moved here from a separate folder.

## What is where

| Path | Contents |
|---|---|
| [`data/processed/satd_ai_vs_human.csv`](data/processed/satd_ai_vs_human.csv) | The dataset: 5,715 SATD comments with author type, agent, kind, repository and links |
| [`data/processed/rater_sheet_blind.xlsx`](data/processed/rater_sheet_blind.xlsx) | Blind sheet of 150 comments with instructions. One copy per human rater |
| `data/processed/measures.json`, `validation.json`, `dataset_summary.json` | Every statistic in the reports |
| [`results/`](results/) | Model scores (`ml_results*`), logs and figures. No trained model files were saved |
| [`scripts/`](scripts/) | Steps 01–08, in running order |
| [`notebooks/kaggle_gpu_transfer.ipynb`](notebooks/kaggle_gpu_transfer.ipynb) | Qwen3 + XGBoost with the corrected split, and CodeBERT. **Not run yet** |
| [`reports/`](reports/) | The two PDFs above |
| [`background/`](background/) | The MSR 2026 paper we started from, and our first note on its data |
| [`external/keywords/`](external/keywords/) | The 64-keyword list |

## Files that are not in git

| File | Where to get it |
|---|---|
| `data/raw/aidev_v4/` (1.4 GB) | Script 01 downloads it |
| `data/processed/*.parquet` (20 MB) | Script 01 creates them |
| `external/sutoyo/*.csv` (15 MB) | [edisutoyo/satd-augmentation](https://github.com/edisutoyo/satd-augmentation). Only script 08 reads the local copy |
| MSR 2026 replication package | [figshare](https://doi.org/10.6084/m9.figshare.32305275). It states no licence, so ask the authors before sharing it. Script 03 reads it online |
| `data/processed/label_sample*.csv` | The **key** to the blind sheet. Scripts 02 and 04 create it. Never give it to raters |

## Reproduce

Run everything from **this folder**:

```bash
cd experiments/05_ai_agent_satd
pip install pandas pyarrow scipy statsmodels lifelines scikit-learn xgboost openpyxl matplotlib reportlab pymupdf
export RAW=data/raw/aidev_v4 WORK=data/processed WORKERS=4
mkdir -p $RAW .cache
python scripts/01_mine_aidev.py          # ~3 min once the tables are downloaded
python scripts/02_link_measures.py       # ~40 s
python scripts/04_validate.py
python scripts/05_export_dataset.py
python scripts/03_ml_experiments.py D    # A <artifact> | B | C | D. Run A on Kaggle or in the cloud
python scripts/06_figures.py
python scripts/07_report.py
python scripts/08_story.py               # needs Chrome or Edge
```

Checked on 29 December 2026 after the move: steps 02, 04 and 05 gave exactly the saved statistics and dataset. Step 06 ran without errors, and step 03 D was run and its output saved.
The mining step (01) and the model runs (03 A–C) were not repeated.

The two PDFs and `scripts/story/` still mention the old location (`F:\Lab\research\ai-satd-study`). Paths inside that folder are the same here.

## Sources and licences

AIDev (Li et al., CC BY 4.0) · Brahmi et al., MSR 2026 (paper CC BY 4.0; replication package has no stated licence) · Sutoyo et al. (Apache-2.0) ·
Xiao et al. keyword list (CC0). Comment texts stay under the licences of their own repositories.
