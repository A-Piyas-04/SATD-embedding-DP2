# SATD Live Demo (Flask)

Soft off-white UI with **two views**: Classify sample | Batch run.

Both paths use **offline Pipeline A labels** (Qwen3 + XGBoost scored once on GPU/Kaggle).  
The laptop does **not** load the live encoder (avoids RAM / pagefile crashes).

## Timing plan

| Goal | How |
|---|---|
| **UI starts in a few seconds** | Flask only — no Gradio / Torch at startup |
| **Classify** | `sample_cache.json` — 10 real issues from the scored slice |
| **Batch 200/500/1000** | `issue_demo_batch_results.json` — instant aggregate |

## One-time data (already done if files exist)

1. On Kaggle GPU: `python prepare_batch_results.py` → download parquet  
2. On laptop: `python export_batch_json.py` → `issue_demo_batch_results.json`  
3. On laptop: `python build_sample_cache.py` → `sample_cache.json`

## Run the demo

1. End any old `python.exe` / Ctrl+C stuck servers  
2. Then:

```bash
cd Demo
python app.py
```

Open **http://127.0.0.1:7860**

- Tab **1 · Classify sample** → pick a sidebar issue → **Show cached label**  
- Tab **2 · Batch run** → Run 200 / 500 / 1000  

## Honest talk line

> “We ran Pipeline A offline on a real 1000-issue slice, cached the labels, and the UI serves those results. Same models as the paper path; no live re-embedding on this machine.”

## Scripts

| Script | Purpose |
|---|---|
| `prepare_batch_results.py` | GPU once → batch label parquet |
| `export_batch_json.py` | parquet → JSON (fast batch on laptop) |
| `build_sample_cache.py` | pick 10 real cached samples for Classify tab |
| `app.py` | Flask demo UI |
