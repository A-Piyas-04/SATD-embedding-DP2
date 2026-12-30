# Research Lab Log & Reproducibility Ledger

**Project:** *Hidden in Plain Sight: Implicit Self-Admitted Technical Debt in AI-Agent Code*  
**Workspace:** `research/implicit_ai_satd/` on branch `rafi-research` (branched from `main` at `cf902ae`, zero commits pushed to GitHub)  
**Started:** 2026-12-29 (UTC)

---

## 1. Environment & Compute Snapshot

- **OS:** Ubuntu 24.04 Linux (remote VM)
- **Hardware:** 4 CPU cores, 15 GB RAM, 85 GB free disk, **no GPU** (`nvidia-smi` absent)
- **Python venv:** `/home/antigravity/.venv_satd` (Python 3.12; exact pinned versions saved in `requirements_lock.txt`)
  - Key packages: `pandas 2.3.3`, `pyarrow 27.0.0`, `numpy 2.6.0`, `scipy 1.18.1`, `statsmodels 0.15.0`, `lifelines 0.30.3`, `scikit-learn 1.10.0`, `xgboost 3.5.0`, `fastembed 0.10.0` (`onnxruntime 1.32.0`), `openpyxl 3.1.5`, `matplotlib 3.11.2`, `seaborn 0.13.2`, `huggingface-hub 2.8.0` (`hf-xet 1.8.2`)
- **LaTeX / PDF toolchain:** `texlive-latex-base`, `texlive-latex-recommended`, `texlive-latex-extra`, `texlive-publishers` (`IEEEtran.cls`, `IEEEtran.bst`), `texlive-science`, `texlive-bibtex-extra`, `poppler-utils` (`pdftoppm`, `pdfinfo`)
- **Git / GitHub note:** Local branch `rafi-research` created cleanly from `main` (`cf902ae`). Direct push to `A-Piyas-04/SATD-embedding-DP2` returned `HTTP 403` because the Antigravity GitHub App is installed on `musaddiq-rafi`'s account rather than `A-Piyas-04`'s. Per user instruction, all work remains local on `rafi-research` with **no commits or pushes**.

---

## 2. Data Provenance & Acquisition Log

| Dataset | Source & Revision | Local Path | Size | Acquisition Notes |
|---|---|---|---|---|
| **AIDev v4** (7 tables) | `huggingface.co/datasets/hao-li/AIDev` (`revision="v4"`) | `data/raw/aidev_v4/` (gitignored) | 1.5 GB total (`pr_commit_details` 1.3 GB, `pr_review_comments` 71 MB, `pr_comments` 68 MB, `pull_request` 55 MB, `pr_commits` 23 MB, `pr_reviews` 21 MB, `repository` 385 KB) | Raw `curl` hit intermittent HuggingFace HTTP 502s; switched to `huggingface_hub.hf_hub_download` (`hf_xet`), which succeeded cleanly in ~70 s. |
| **Sutoyo SATDAUG** (4 artifacts) | `github.com/edisutoyo/satd-augmentation` (`main`) | `data/external/sutoyo/` | 15 MB total (code_comments 6.5 MB, issues 5.7 MB, pull-requests 1.4 MB, commit-messages 969 KB) | Downloaded via `curl -fsSL`. |
| **Brahmi et al. (MSR 2026)** | `github.com/Zakibrahmi/SATD_MSR-2026` (`main`) | `data/external/brahmi/` | 760 KB (4 `.xlsx` files: AI SATD, Human SATD, AI 525 classification, fix tracking) | Downloaded via `curl -fsSL`. |
| **Xiao et al. 64 Keywords** | Copied from `experiments/05_ai_agent_satd/data/processed/keywords_list.txt` | `data/external/keywords_list.txt` | 1.2 KB | Exact replication reference list. |
| **Prior Exp. 5 AI-vs-Human CSV** | `experiments/05_ai_agent_satd/data/processed/satd_ai_vs_human.csv` | Referenced read-only | 2.0 MB (5,715 rows, 1,057 repos) | Unmodified baseline dataset. |

---

## 3. Parallel Workstream Execution Log

### Phase A — Environment & Data Setup *(Complete)*
- Created self-contained directory `research/implicit_ai_satd/` with local `.gitignore` excluding raw downloaded parquets and LaTeX build artifacts.
- Installed Python venv + TeX Live (`IEEEtran`).
- Verified all 4 external data sources (`HTTP 200`) and cached locally.

### Phase B — Four Parallel Research Subagents *(Complete)*
1. **Workstream 1 — Empirical, Reviewer Blindness & Post-Merge Survival** (`scripts/01_mine_aidev_extended.py`, `02_statistical_models.py`, `03_reviewer_blindness.py`, `04_postmerge_survival.py`)
   - *Status:* **Complete (verified, all 4 scripts exit 0, 0 NaNs/nulls)**
   - *Datasets produced:* `data/processed/commits_ext.parquet` (140,888 commits), `satd_ext.parquet` (15,567 SATD blocks with stripped-code diff context `ctx_*`), `deleted_ext.parquet` (12,419), `pr_order_ext.parquet` (220,883), `unseeded_sample.csv` (4,000 non-SATD comments: 2,000 human + 400×5 agents), `postmerge_survival.csv` (300 merged items checked at live GitHub `HEAD` on 2026-12-29).
   - *Result JSONs:* `results/empirical_results.json`, `results/reviewer_blindness.json`, `results/postmerge_survival.json`.
   - *Key verified findings:*
     - **Prevalence inversion (84,418 clean commits / 4,236 repos):** Explicit `aOR = 0.500 [0.398, 0.627]` ($p=2.0\times 10^{-9}$), Implicit `aOR = 2.451 [1.909, 3.147]` ($p=2.0\times 10^{-12}$, within-PR MH `4.438`). Broad unseeded deferral also elevated (`aOR = 1.523`, $p=1.9\times 10^{-6}$), while linter suppressions show negative-control null (`aOR = 0.876`, $p=0.325$). Per-agent implicit aORs: Jules `3.496`, Cursor `2.937`, Claude `2.910`, Copilot `2.677`, Devin outlier `0.457`.
     - **Production-files-only check (72,759 commits):** Holds identically (`prod strict aOR = 0.462`, `prod implicit aOR = 2.488`, within-PR MH `3.971`); 77.18% of AI implicit blocks are in production files.
     - **Code-diff shortcut co-occurrence (stripped code lines):** In prod files, AI implicit is followed by dummy returns / stubs / hardcoding `12.24%` vs `4.41%` unseeded AI (`OR = 3.025`, $p=1.6\times 10^{-17}$) and `6.14%` AI explicit (`OR = 2.134`, $p=5.6\times 10^{-14}$).
     - **Human reviewer blindness (56,079 AI PRs; 48,680 human reviews; 39,630 human inline comments):** `implicit_only` PRs get 47.4% fewer human reviews (`aOR = 0.526`, $p=3.3\times 10^{-7}$), incur ZERO merge delay (`-4.8%`, $p=0.619$) vs `+35.9%` delay for `explicit_only` ($p=5.0\times 10^{-4}$), and on reviewed production files are **4–5× less likely** to receive debt-specific review comments (`1.67%` vs `6.61%`, `aOR = 0.227`, $p=0.0040$; full controls `0.185`, $p=0.0035$). Yet when humans *do* comment on the file, implicit removal surges `31.66% → 73.87%` (`aOR = 5.720`, $p=7.1\times 10^{-12}$, 89% fixed by the agent).
     - **Survival (in-PR & ~16-month post-merge live `HEAD`):** Pre-merge AI implicit is removed slower than AI explicit (Cox `HR = 0.694`, $p=7.4\times 10^{-4}$). Post-merge ($n=300$, 292 reachable repos, median ~490 days): in surviving files ($n=163$), all implicit survives `77.61%` vs explicit `59.38%` (`OR = 2.372`, $p=0.0180$; AI implicit `73.81%` vs AI explicit `59.68%`), while AI implicit files also suffer higher wholesale deletion/rename (`56.25%` vs `36.08%`, `OR = 2.278`, $p=0.0061$) — a bimodal fate.
2. **Workstream 2 — Leakage Audit & MIDE Marker-Invariant Pipeline** (`scripts/05_leakage_audit.py`, `06_marker_invariant_pipeline.py`, `mide_helper.py`, `notebooks/kaggle_gpu_benchmark.ipynb`)
   - *Status:* **Complete (verified, exit 0)**
   - *Artifacts:* `results/leakage_audit.json` (126 KB), `results/pipeline_results.json` (complete with 41 ablation variants, McNemar tests, and 4-class Brahmi transfer), `results/ablation_table.csv` (41 rows), `data/processed/emb_cache/mide_best_model.joblib`, `data/processed/aidev_mide_features.parquet`, `notebooks/kaggle_gpu_benchmark.ipynb` (valid nbformat 4, 8 cells for Kaggle T4 GPU runs of Qwen3-0.6B / BGE-M3 / CodeBERT).
   - *Execution note:* During `--stage finalize`, the redundant 784-d 4-class multi-XGB variants in `run_brahmi_4class_transfer` exceeded the 600 s timeout on 4 CPU cores; removed those 2 redundant slow sub-variants (which trailed linear MIDE in every regime) while preserving all 6 core models (`tfidf_svm`, `bge_small_lr`, `bge_small_xgb`, `minilm_xgb`, `mide_dual_bge_lr`, `mide_dual_multi_lr`), completing cleanly with exit code 0.
   - *Key verified findings:*
     - **4-Artifact Paraphrase Leakage Audit (`leakage_audit.json`):** Under random splits, **73.4%–78.9%** of SATD test rows have a paraphrase sibling in train. Grouping families collapses categorization Macro-F1 by **-0.30 to -0.47** on frozen embeddings + XGBoost (`bge_small_xgb`: comments `0.943 → 0.552`, commits `0.964 → 0.537`, PRs `0.951 → 0.488`, issues `0.927 → 0.619`). Once leakage is removed, AugGPT hurts `tfidf_svm` in 7/8 task×artifact pairs and adds only `-0.031` to `+0.065` on dense XGBoost.
     - **Zero-Shot MIDE Identification Frontier (`pipeline_results.json`, trained strictly on Sutoyo human comments — zero AI training data):**
       - Baselines fail on implicit AI SATD: `tfidf_svm` (`16.7%` Brahmi markerless AI / `19.2%` AIDev AI implicit), `bge_xgb` (`16.7%` / `12.9%` with aug; `8.3%` / `3.9%` originals), `minilm_xgb` (`15.0%` / `12.6%`).
       - Proposed **MIDE-Dual Tri-Encoder** (`BGE-small + MiniLM + Jina-small` + 16 non-marker intent features + Neyman-Pearson FPR-budget disjunction):
         - `FPR≈3.2%`: Sutoyo F1 `0.859` (`MCC 0.723`, `PR-AUC 0.794`), Brahmi markerless AI `40.0%`, AIDev AI implicit `41.7%`.
         - `FPR≈5.3%` (selected balanced): Sutoyo F1 `0.829` (`MCC 0.676`), Brahmi markerless AI **`58.3%`** (`+41.7 pp` vs TF-IDF McNemar $p=1.6\times 10^{-6}$; `+50.0 pp` vs BGE-XGB $p=1.9\times 10^{-9}$), AIDev AI implicit **`56.1%`** (`+36.9 pp` vs TF-IDF $p=1.1\times 10^{-199}$; `+52.3 pp` vs BGE-XGB $p<10^{-300}$), AIDev AI explicit `80.1%`.
         - `FPR≈8.1%`: Sutoyo F1 `0.789` (`MCC 0.620`), Brahmi markerless AI **`65.0%`**, AIDev AI implicit **`70.7%`**, AIDev AI explicit `84.4%`.
     - **Brahmi 4-Class Categorization Transfer (`n=367`):** Originals-only outperforms AugGPT-augmented on both `tfidf_svm` (`0.703` vs `0.687`, `MCC 0.485`) and `mide_dual_multi_lr` (`0.669` vs `0.657`, `MCC 0.466`), strongly beating `bge_small_xgb` (`0.478`) and `minilm_xgb` (`0.495`).
3. **Workstream 3 — Taxonomy, Lexical Analysis & Human Validation Kit** (`scripts/07_taxonomy_and_lexical.py`, `human_validation/`)
   - *Status:* **Complete (verified, exit 0)**
   - *Artifacts:* `results/taxonomy_audit.json` (1.1 MB), `results/qualitative_examples.json` (51 KB, 76 verbatim examples), `human_validation/rater_sheet_blind_v2.xlsx` (240 stratified blinded items + rubric + dropdowns), `human_validation/_ANSWER_KEY_DO_NOT_SHARE.csv`, `human_validation/score_human_labels.py` (`--selftest` PASS), `human_validation/README.md`.
   - *Key verified findings:*
     - **Fightin' Words (Monroe et al. 2008):** AI SATD distinctive bigrams `"for now"` ($z=+5.93$, 616 repos), `"this would"` ($+3.57$), `"in a"` ($+3.39$), `"real implementation"` ($+2.74$); human distinctive `"todo"` ($-8.21$) and terse imperatives (`"todo use"`, `"todo check"`). Even after masking trigger phrases, AI implicit keeps hedging/advisory discourse (`"this would"` $+6.60$, `"would need"` $+4.92$). Distinct agent voices: Cursor (`"you'd"` $+4.38$, 63.55% implicit), Claude (`"in production"` $+2.97$, 53.01%), Copilot (`"we"` $+2.20$, 50.10%), Devin (`"todo"` $+1.69$, 28.24%).
     - **Production vs. test files:** **77.59%** (1,883/2,427) of AI Implicit SATD is in production source files (not test mocks).
     - **Governance/traceability collapse:** `TODO(author)` drops Human Explicit `16.19%` → AI Explicit `2.28%` → AI Implicit `0.00%`; ticket/URL refs drop `6.67%` → `4.81%` → `0.74%` (**99.26% untracked**).
     - **Archetypes (AI n=2,427):** Temporal Deferral 50.80%, Production-Readiness Gap 16.03%, Placeholder/Stub 12.11%, Multi-Pattern 10.84%, Algorithmic Simplification 7.09%, Unimplemented Feature 3.05%. Xiao 64-keyword list finds only **3.26%** of AI Implicit (46.60% overall AI vs. 86.35% Human).
     - **Out-of-4-class AI SATD (Brahmi n=525):** **30.10%** (158/525) fall outside classic C/D/REQ/TES/DOC (`Defect` 7.43%, `Infrastructure & Pipeline` 6.86%, `Compatibility` 6.67%, `Dependency` 6.48%, `Security` 1.71%, `Unclassified` 0.95%); 100% of Brahmi's 525 matched Xiao keywords.
4. **Workstream 4 — Literature & Verified BibTeX** (`paper/references.bib`, `results/literature_matrix.md`)
   - *Status:* **Complete (verified)** — 36 independently web-verified citations across 5 pillars (7 SATD foundations/review, 8 multi-artifact/LLM detection, 8 AI coding agents & TD, 5 ML validity/leakage/shortcuts, 8 embeddings/classifiers/stats), validated with `bibtex` + `IEEEtran.bst` (0 errors, 0 warnings).
   - *Key metadata corrections verified:* `sutoyo2024deep` → APSEC 2024 (`10.1109/APSEC65559.2024.00022`); `li2026impact` → ACM TOSEM 35(4) 2026 (`10.1145/3747180`); `li2026aidev` → MSR 2026 (`10.1145/3793302.3797249`); `guo2021how` → ACM TOSEM 30(4) 2021 (`10.1145/3447247`); `chen2024m3` first author Jianlyu Chen (Findings ACL 2024); added `kashiwa2022empirical` (IST 2022) to anchor RQ2 Reviewer Blindness.

### Phase C — Cross-Stream Fusion, Figures & IEEEtran Manuscript *(Complete)*
1. **Unseeded Discovery & MIDE + Diff-Context Fusion (`scripts/08_diff_context_and_unseeded.py` → `results/diff_context_unseeded.json`, exit 0):**
   - Out-of-distribution FPR check on 4,000 unseeded non-keyword comments: zero-shot `MIDE-Dual Tri (5% FPR)` flags `5.0%` AI vs `4.5%` Human (`aOR = 1.14`, $p=0.44$), confirming the Neyman-Pearson 5% FPR guarantee holds in the wild, while enriching residual unseeded `broad_deferral` admissions by **3.31×** ($p=0.0056$).
   - 5-fold repo-grouped CV on AIDev (`satd_ext` vs `unseeded_sample`): zero-shot MIDE text channels alone reach **`0.9563` PR-AUC** on all SATD (`0.8540` on AI implicit only; `0.8607` production-only AI implicit). Adding the 5 stripped-code diff features gives a modest incremental lift (`+0.0031` PR-AUC on AI implicit, paired repo-bootstrap $p=0.052$; prod Recall@5%FPR `56.78% → 57.40%`), transparently reported in Section IV-E.
2. **Publication Figures (`scripts/09_make_figures.py` → `results/figures/` & `paper/figures/`, exit 0):**
   - Generated 5 camera-ready vector PDF + 300-DPI PNG figures (`fig1_prevalence_inversion`, `fig2_reviewer_and_survival`, `fig3_leakage_collapse`, `fig4_mide_pareto_frontier`, `fig5_taxonomy_and_diffctx`), visually inspected and polished for clean log-ticks, legend clearance, and zero label overlap.
3. **IEEEtran Conference Manuscript (`paper/main.tex` → `paper/main.pdf`):**
   - Compiled cleanly via `pdflatex → bibtex → pdflatex → pdflatex`: **11 pages** (9 pages content + 2 pages references, letter size), **0 LaTeX errors**, **0 BibTeX warnings/errors**, **0 undefined citations/references**, max overfull hbox `3.85 pt`. Visually inspected rendered pages 1, 4, 6, 8, and 10.
4. **Reproducibility & Packaging:**
   - Added `reproduce_all.sh`, `README.md`, and `requirements_lock.txt`. Verified git status shows zero modifications outside `research/implicit_ai_satd/` and zero commits/pushes on branch `rafi-research`.
