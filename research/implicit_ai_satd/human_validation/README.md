# Blinded Two-Rater Human Validation Protocol (v2, $N = 240$)

> **Status:** **AWAITING TWO INDEPENDENT HUMAN RATERS.**  
> No human labels have been collected or fabricated. Automated corpus counts in `results/taxonomy_audit.json` are explicitly distinguished from human-verified precision, which will be produced by running `score_human_labels.py` after two independent raters complete `rater_sheet_blind_v2.xlsx`.

---

## 1. Files in This Directory

| File | Share with Raters? | Purpose |
| :--- | :---: | :--- |
| `rater_sheet_blind_v2.xlsx` | **YES** | Blinded Excel workbook with `Instructions & Rubric` (Sheet 1, including live `COUNTA`/`COUNTIF` progress tracker and calibration examples) and `Blind_Sample` (Sheet 2, 240 shuffled comments with Excel dropdown validations). |
| `_ANSWER_KEY_DO_NOT_SHARE.csv` | **NO (SECRET)** | Mapping from opaque `sample_id` (`SATD-001`..`SATD-240`) to `stratum`, `author_type`, `agent`, `kind`, `implicit_archetype`, `repo`, `file`, `pr_merged`, `commit_url`, `pr_url`, and `text_sha256` integrity hash. |
| `sampling_manifest.json` | Safe (Aggregate Only) | Non-leaking aggregate audit of stratification quotas, seed (`42`), and exclusion note (zero row-level IDs). |
| `build_rater_kit.py` | Internal / Reproducibility | Deterministically regenerates `rater_sheet_blind_v2.xlsx`, `_ANSWER_KEY_DO_NOT_SHARE.csv`, and `sampling_manifest.json` from `satd_ai_vs_human.csv` using `SEED = 42`. |
| `score_human_labels.py` | Internal / Reproducibility | One-command CLI that validates workbook integrity, computes Cohen's $\kappa$ (with 95% CI), Gwet's AC1, raw agreement %, confusion matrices, Wilson 95% precision CIs, optional blinded disagreement export, and ready-to-paste IEEEtran LaTeX tables. |

---

## 2. Stratified Blind Sampling Design (`SEED = 42`)

From the 5,715 distinct SATD comments in `experiments/05_ai_agent_satd/data/processed/satd_ai_vs_human.csv` (after excluding the 3 implicit rows—0.12%—whose implicit trigger fell beyond the 600-character comment export cap), we drew **$N = 240$** comments across four equal strata ($n = 60$ each):

1. **AI Explicit ($n = 60$):** Stratified across all 5 AI coding agents (`Copilot: 33`, `Claude: 10`, `Cursor: 7`, `Devin: 6`, `Jules: 4`; 49 production files, 11 test files).
2. **AI Implicit ($n = 60$):** Jointly stratified across both the 5 AI coding agents (`Copilot: 32`, `Claude: 10`, `Cursor: 10`, `Devin: 4`, `Jules: 4`) and all 6 operational implicit SATD archetypes (`Temporal Deferral: 22`, `Production-Readiness Gap: 10`, `Placeholder/Stub Logic: 8`, `Multi-Pattern: 8`, `Algorithmic/Scope Simplification: 7`, `Unimplemented Feature: 5`; 49 production files, 11 test files).
3. **Human Explicit ($n = 60$):** Stratified proportionally across programming languages (`JS/TS: 18`, `Rust: 11`, `Go: 7`, `Python: 7`, `C#: 5`, `Other: 4`, `C/C++: 3`, `Config/Shell: 3`, `JVM: 2`; 54 production files, 6 test files).
4. **Human Implicit ($n = 60$):** Stratified across all 6 implicit archetypes from the 119 non-truncated human implicit comments (`Temporal Deferral: 30`, `Placeholder/Stub Logic: 12`, `Production-Readiness Gap: 7`, `Unimplemented Feature: 5`, `Algorithmic/Scope Simplification: 3`, `Multi-Pattern: 3`; 40 production files, 20 test files).

All 240 items were randomly permuted (`SEED = 42`) and assigned opaque identifiers `SATD-001` through `SATD-240`. Raters see **only**:
- `sample_id`
- `language`
- `file_is_test` (`Yes` / `No`, so raters can distinguish intentional test doubles from production stubs)
- `comment_text`

Author identity, agent name, explicit/implicit mining source, archetype, repository, file path, URLs, and PR merge status are strictly withheld. (Two sampled comment strings naturally mention an agent name in raw text; we did not filter them out to avoid selection bias.)

---

## 3. Rater Workflow & Adjudication Protocol

1. **Make two identical copies** of `rater_sheet_blind_v2.xlsx`: `rater1.xlsx` and `rater2.xlsx`.
2. **Calibration (10 min):** Both raters read Sheet 1 (`Instructions & Rubric`), including the operational definitions of `YES` (Explicit or Implicit SATD), `NO` (Not-SATD / Test-Mock / False Positive), `UNSURE`, the Extended 8-Class Debt Type rubric (`C/D`, `REQ`, `TES`, `DOC`, `DEP/COMPAT`, `INFRA/SEC`, `DEFECT`, `NOT-SATD`), and the 9 illustrative worked examples.
3. **Independent Blind Labeling:** Each rater fills Columns `E` (`is_satd_label`), `F` (`debt_type`), and optionally `G` (`notes`) for all 240 rows on Sheet 2 (`Blind_Sample`) **independently**, without discussing items or altering `sample_id` / `comment_text`. Verify on Sheet 1 that both completion counters read `240` and the consistency check reads `0 (OK)`.
4. **Compute IRR & Export Disagreements:**
   ```bash
   /home/antigravity/.venv_satd/bin/python human_validation/score_human_labels.py \
       --rater1 path/to/rater1.xlsx \
       --rater2 path/to/rater2.xlsx \
       --key human_validation/_ANSWER_KEY_DO_NOT_SHARE.csv \
       --out-disagreements human_validation/disagreements_blind.xlsx \
       --out-json results/human_validation_pre_adjudication.json
   ```
5. **Consensus Adjudication:** Both raters meet to resolve every row in `disagreements_blind.xlsx` (still blinded to author/agent/kind!) and record the consensus decision in `adjudicated_is_satd` and `adjudicated_debt_type`.
6. **Final Scoring & IEEEtran LaTeX Generation:**
   ```bash
   /home/antigravity/.venv_satd/bin/python human_validation/score_human_labels.py \
       --rater1 path/to/rater1.xlsx \
       --rater2 path/to/rater2.xlsx \
       --key human_validation/_ANSWER_KEY_DO_NOT_SHARE.csv \
       --adjudicated human_validation/disagreements_blind.xlsx \
       --out-json results/human_validation_final.json
   ```

---

## 4. Pipeline Verification (`--selftest`)

To verify the scorer end-to-end without persisting any synthetic data:

```bash
/home/antigravity/.venv_satd/bin/python human_validation/score_human_labels.py --selftest
```

This creates two ephemeral synthetic workbooks inside a `tempfile.TemporaryDirectory()`, asserts exact agreement with `sklearn.metrics.cohen_kappa_score`, verifies SHA-256 text integrity, Wilson 95% CIs, disagreement workbook export, and LaTeX rendering, and deletes all temporary files upon exit.
