# Data

## Large files (Google Drive)

All processed data files, embeddings, and trained models are hosted on Google Drive
due to file size limits. Raw source files are also included there.

**[SATD Project — Data and Models](https://drive.google.com/drive/folders/1E-jzrNGE2NyKEsrI8Ud9Phk3gx_8a2dD?usp=sharing)**

That folder belongs to **Pipeline A** (experiment 1). Other data:

| Data | Where |
|---|---|
| Pipeline B (experiments 2 and 3) | [Google Drive](https://drive.google.com/drive/folders/1FUEQaElRBKlYnNHx5tRConDKHigb5BBr?usp=sharing) |
| 458k issues, input and output (experiment 4) | Links in the [run log](../experiments/04_inference_458k_issues/README.md) |
| AI-agent SATD (experiment 5) | [In git](../experiments/05_ai_agent_satd/data/processed/satd_ai_vs_human.csv); raw data is described in the [experiment README](../experiments/05_ai_agent_satd/README.md#files-that-are-not-in-git) |
| New 2026 commits (experiment 6) | [In git](../experiments/06_implicit_debt_retest/03_data/fresh2026/); what is left out is listed in the [experiment README](../experiments/06_implicit_debt_retest/README.md#files-that-are-not-in-git) |

### Folder structure on Drive (Pipeline A)

```
SATD Project - Data & Models/
│
├── 01_raw_sources/
│   └── satd_sources.zip           31 original CSV/XLSX files (pre-cleaning)
│
├── 02_processed_data/
│   ├── satd_with_artifact_type.csv   Phase 1 output — cleaned, artifact-tagged
│   ├── satd_balanced.csv             Phase 2 output — class-balanced
│   ├── satd_train.csv                Phase 3 output — 80% training split
│   ├── satd_val.csv                  Phase 3 output — 10% validation split
│   ├── satd_test.csv                 Phase 3 output — 10% test split
│   ├── train_labels.csv              label file aligned to train split
│   ├── val_labels.csv                label file aligned to val split
│   └── test_labels.csv               label file aligned to test split
│
├── 03_embeddings/
│   ├── qwen3_train.npy               Qwen3-Embedding-0.6B vectors (59105 x 1024)
│   ├── qwen3_val.npy                 Qwen3-Embedding-0.6B vectors  (7390 x 1024)
│   ├── qwen3_test.npy                Qwen3-Embedding-0.6B vectors  (7395 x 1024)
│   ├── e5_train.npy                  E5-Large-v2 vectors           (59105 x 1024)
│   ├── e5_val.npy                    E5-Large-v2 vectors            (7390 x 1024)
│   └── e5_test.npy                   E5-Large-v2 vectors            (7395 x 1024)
│
└── 04_trained_models/
    └── models/                       32 .joblib classifier files
        (naming: {task}_{artifact}_{embedding}_{classifier}.joblib)
        e.g. identification_code_comment_qwen3_xgboost.joblib
```

---

## Keyword files (in this repo, `data/keywords/`)

These 8 files contain scored SATD keyword lists extracted using KeyBERT from the
 replication study. They are stored in the repo (small text files)\
 (seprated in 2 folders `SATD Keyowrds for different types of SATD/` and `SATD Keywords for different sources/`),
are ready to use for **future Phase 8**.

| File | Content |
|---|---|
| `Keywords_for_code_comments.txt` | Keywords for code comment artifact type |
| `Keywords_for_issues.txt` | Keywords for issue tracker artifact type |
| `Keywords_for_commit_messages.txt` | Keywords for commit message artifact type |
| `Keywords_for_pull_requests.txt` | Keywords for pull request artifact type |
| `Keywords_for_code_or_design_debt.txt` | Keywords for C/D debt category |
| `Keywords_for_documentation_debt.txt` | Keywords for DOC debt category |
| `Keywords_for_test_debt.txt` | Keywords for TES debt category |
| `Keywords_for_requirement_debt.txt` | Keywords for REQ debt category |

Each file lists keyword phrases with importance scores in descending order:
```
0.092166 -> ('hack',)
0.045971 -> ('workaround',)
0.026151 -> ('defer', 'argument', 'checking')
```

See [`experiments/01_pipeline_a_from_scratch/pipeline_a_from_scratch.md`](../experiments/01_pipeline_a_from_scratch/pipeline_a_from_scratch.md) (Future Phase 8)
for the planned feature extraction approach using these files.