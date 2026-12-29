# SATD ML embeddings LLMs thesis gaps (2022–2026)

## What are the main recent papers on SATD identification/categorization (beyond Sutoyo 2024)?

### Takeaway
Since 2022 the field moved from comment-only classifiers to **multi-source** pipelines (comments/issues/PRs/commits), then to **LLM fine-tuning / prompting** and **LLM data augmentation**; Sutoyo’s AugGPT line sits inside a broader wave that now includes IMPACT (TOSEM 2025) and several Flan-T5 / CodeBERT studies.

### Cited Findings
- **Li, Soliman, Avgeriou (EMSE 2023)** — “Automatic identification of self-admitted technical debt from four different sources”: proposes **MT-Text-CNN** for four SATD types (code/design, requirement, documentation, test) across **code comments, commit messages, pull requests, and issue trackers**; reports average F1 **0.611**; releases labeled multi-source data and a large-scale characterization over 103 Apache projects. — [Springer EMSE](https://link.springer.com/article/10.1007/s10664-023-10297-9); [arXiv HTML](https://arxiv.org/html/2202.02387v4)
- **Sutoyo & Capiluppi (MSR 2024)** — “SATDAUG – A Balanced and Augmented Dataset for Detecting Self-Admitted Technical Debt”: AugGPT-balanced multi-artifact dataset derived from Li et al.’s four sources; addresses class imbalance for identification and categorization. — [arXiv](https://arxiv.org/abs/2403.07690); [ACM MSR](https://dl.acm.org/doi/abs/10.1145/3643991.3644880)
- **Sutoyo & Capiluppi (arXiv 2024)** — “Deep Learning and Data Augmentation for Detecting Self-Admitted Technical Debt”: BiLSTM for identification + BERT for categorization on AugGPT data; BERT+AugGPT macro-F1 reported as **CC 0.882, IS 0.899, PS 0.876, CM 0.847**, beating MT-Text-CNN and several imbalance baselines. — [arXiv HTML](https://arxiv.org/html/2410.15804); [replication GitHub](https://github.com/edisutoyo/satd-augmentation)
- **Sheikhaei, Tian, Wang, Xu (EMSE 2024)** — “An empirical study on the effectiveness of large language models for SATD identification and classification”: fine-tunes BERT, CodeBERT, Flan-T5 (small→XL) vs CNN on Maldonado-62k (ID) and OBrien (classify); fine-tuned LLMs beat CNN by **+4.4% to +7.2% F1** on identification; Flan-T5-XL leads classification but CNN remains competitive; zero-shot Flan-T5-XXL lags fine-tuning on ID; few-shot ICL helps classification; surrounding code helps **larger** fine-tuned models. — [DOI](https://doi.org/10.1007/s10664-024-10548-3); [arXiv](https://arxiv.org/abs/2405.06806)
- **Lambert, Ishitani, Xavier (SBES 2024)** — “On the Identification of Self-Admitted Technical Debt with Large Language Models”: compares Claude 3 Haiku, GPT-3.5 Turbo, Gemini 1.0 Pro vs a SOTA specialized SATD model; LLMs competitive on standard metrics but **weaker/less balanced on MCC**; prompt design improves bias/MCC. — [SBC](https://sol.sbc.org.br/index.php/sbes/article/view/30408); [DOI](https://doi.org/10.5753/sbes.2024.3588)
- **Li, Yin, Yang, Li et al. (TOSEM / ACM, published online 2025; TOSEM Vol. 35 Issue 4)** — “IMPACT: Identifying and Classifying Multiple Sourced and Categorized Self-Admitted Technical Debts”: ChatGPT augmentation + **two-stage pipeline** (MT-MoE-BERT identification → GLM-4-9B-Chat few-shot ICL for **8 categories**: architecture, build, code, defect, design, document, requirement, test) across four sources; reports strong multi-source results (e.g., PR avg F1 **0.697**; cross-project F1 **0.813** in abstract/summary claims). — [ACM](https://dl.acm.org/doi/full/10.1145/3747180); [DOI](https://doi.org/10.1145/3747180)
- **Yonekura et al. (ICPC 2025)** — “Leveraging Context Information for Self-Admitted Technical Debt Detection” (**CASTI**): CodeBERT + comment+code context to cut false positives vs prior SATD detectors; context length ablations included. — [IEEE](https://doi.org/10.1109/icpc66645.2025.00018); [PDF](https://binlin.info/downloads/Yonekura2025a.pdf); [ICPC page](https://conf.researchr.org/details/icpc-2025/icpc-2025-research/31/Leveraging-Context-Information-for-Self-Admitted-Technical-Debt-Detection)
- **Related adjacent (useful but not pure ID/categorization benchmarks):** Li et al. TechDebt 2023 on **cross-source SATD relations** — [PDF](https://yikun-li.github.io/publications/TechDebt2023.pdf); Xiao et al. “Text Tells the Cost” on **repayment effort** prediction from SATD text — [arXiv](https://arxiv.org/html/2309.06020v3); Nakashima et al. (2025) on **LLM-assisted SATD taxonomy construction** — [arXiv HTML](https://arxiv.org/html/2506.09601v4); AlOmar-style / IJECE 2022 word-embedding + RF/CNN classification of debt types — [DOI](https://doi.org/10.11591/ijece.v13i2.pp2142-2155)
- **Older but still-cited baselines in recent papers:** Potdar & Shihab (SATD concept); Maldonado & Shihab / Maldonado et al. (comment taxonomy + NLP); Huang et al. EMSE 2017 text mining; Ren et al. CNN; Yu et al. BiLSTM; Guo et al. MAT tags; Chen et al. XGBoost classification. These appear as baselines throughout 2022–2025 work rather than as “new” contributions.

### Inferences
- The **canonical multi-artifact protocol** for an undergrad/masters follow-on is still Li→Sutoyo (four artifacts × four category labels ± Not-SATD), with IMPACT as the new multi-category SOTA to cite/compare carefully.
- Two parallel tracks exist: (A) **cheap classical/DL heads on embeddings or BiLSTM/BERT** (Sutoyo; your frozen Qwen3/E5/BGE-M3 + XGBoost line); (B) **fine-tuned / prompted foundation models** (Sheikhaei Flan-T5; IMPACT GLM-4; SBES closed LLMs). Track A remains publishable if evaluation design is the contribution.
- Identification and categorization are increasingly treated as **separate stages** (Sutoyo two-step; IMPACT dual-model), which matches a frozen-embedding + classifier architecture well.

### Gaps
- Exact IMPACT author list beyond Qingyuan Li / Zhixin Yin / Yaopeng Yang / Chuanyi Li varies across secondary pages (some list “+8 more”); full author list should be verified from the ACM PDF/HTML when citing formally.
- Venue/year for Sutoyo’s full BiLSTM+BERT+AugGPT *method* paper vs the MSR *dataset* paper: dataset is clearly MSR 2024; the method paper is strongly attested on arXiv/GitHub but journal/conference acceptance beyond arXiv was not independently verified here.
- IJECE 2022 embedding paper title/authors were partially recovered via DOI abstract only; treat author attribution carefully if citing.

---

## What gaps remain: multi-artifact, distribution shift, LLM-generated debt, evaluation realism, code-specific encoders?

### Takeaway
Open problems cluster less around “can ML detect SATD at all?” and more around **protocol realism**: cross-artifact / cross-project shift, whether AugGPT-style synthetic debt inflates scores, human-in-the-loop evaluation, and when **code/context encoders** help versus text-only frozen embeddings.

### Cited Findings

#### Multi-artifact
- Multi-source identification is established (Li et al. EMSE 2023; Sutoyo; IMPACT), but **performance still varies sharply by artifact**—PRs are repeatedly called hardest (IMPACT highlights PR F1 0.697 as the challenging source). — [IMPACT ACM](https://dl.acm.org/doi/full/10.1145/3747180); [Li EMSE](https://link.springer.com/article/10.1007/s10664-023-10297-9)
- Cross-source **relations / propagation** exist but automated linking is thinner than detection: Li et al. TechDebt 2023 on relations; a 2026 arXiv study on scientific software reports most SATD stays in one artifact and longer chains are rare but higher priority. — [TechDebt PDF](https://yikun-li.github.io/publications/TechDebt2023.pdf); [SSW SATD arXiv](https://arxiv.org/html/2603.15883)
- Keyword overlap differs by source (issues≈PRs > commits > comments in Li et al.), implying **one encoder/protocol may not transfer** without artifact-aware design. — [arXiv HTML Li](https://arxiv.org/html/2202.02387v4)

#### Distribution shift (cross-project / cross-domain)
- IMPACT reports a held-out **cross-project** test set (Gradle/Maven/Spring etc. in NJU summary) with F1 ~0.813 vs ~0.876 original—evidence that shift is now acknowledged but still sparsely standardized. — [IMPACT ACM](https://dl.acm.org/doi/full/10.1145/3747180); [NJU news summary](http://www.lianpp.com/nju/smu_software/xyxw/20250702/i325424.html)
- Older balancing work (Sridharan et al. arXiv 2021, predates 2022 window but still cited) found XGBoost+SMOTE strong **within-project** yet weaker **cross-project** than deep models—directly relevant to frozen-embedding + XGBoost theses. — [arXiv](https://arxiv.org/abs/2103.13165)
- Sheikhaei et al. use Maldonado (general Java OSS) vs OBrien (ML repos) for different tasks, but do **not** fully solve multi-artifact shift; CASTI is comment+code, not multi-artifact. — [Sheikhaei arXiv](https://arxiv.org/abs/2405.06806)

#### LLM-generated / synthetic debt (augmentation validity)
- AugGPT / ChatGPT paraphrase augmentation is now mainstream for SATD (SATDAUG; Sutoyo method; IMPACT), motivated by extreme minority classes (e.g., IMPACT notes only ~10 architecture / ~8 build PR examples before augmentation). — [SATDAUG](https://arxiv.org/abs/2403.07690); [IMPACT ACM](https://dl.acm.org/doi/full/10.1145/3747180)
- Dai et al. AugGPT (general NLP) is the cited technique; SATD papers argue semantics/labels are preserved, but **independent label audits of synthetic SATD** and train-on-synthetic / test-on-real leakage analyses are not the central contribution of these papers. — [SATDAUG abstract](https://arxiv.org/abs/2403.07690)
- Your pre-thesis finding that **data protocol matters more than encoder** for identification is consistent with this literature’s emphasis on imbalance/augmentation over architecture.

#### Evaluation realism
- High dataset F1 can diverge from practitioner agreement: a 2025 DiVA thesis-style paired evaluation (“Experts vs. AI… across four artifacts”) argues models behave like careful reviewers and recommends **human verify**, especially for triage on commits/comments—useful as an evaluation-realism citation, but it is a student thesis, not a peer-reviewed venue paper. — [DiVA PDF](https://www.diva-portal.org/smash/get/diva2:2042444/ATTACHMENT01.pdf)
- Lambert et al. show **MCC** can reverse the optimistic story told by F1/accuracy for LLM prompts—metric choice is part of realism. — [SBES](https://sol.sbc.org.br/index.php/sbes/article/view/30408)
- CASTI’s false-positive taxonomy (manual analysis of ~135–137 FPs) shows many “easy” misclassifications are linguistic/context failures, not just class imbalance. — [CASTI PDF](https://binlin.info/downloads/Yonekura2025a.pdf)
- Taxonomy construction remains mostly manual; Nakashima et al. show LLMs can **semi-automate** domain taxonomies cheaply but full automation remains hard—implies category labels themselves are a validity threat. — [arXiv](https://arxiv.org/html/2506.09601v4)

#### Code-specific encoders
- Sheikhaei includes **CodeBERT** among fine-tuned models; gains vs BERT are task-dependent; surrounding code helps larger Flan-T5 variants more than small models/ICL. — [arXiv](https://arxiv.org/abs/2405.06806)
- CASTI (ICPC 2025) is the clearest recent evidence that **CodeBERT + code context** reduces false positives for comment SATD. — [IEEE](https://doi.org/10.1109/icpc66645.2025.00018)
- VulSATD / multi-task SATD+vulnerability (ICPC 2025 companion line) uses CodeBERT on function-level fused data—shows code encoders are active, but targets a different joint task. — [arXiv](https://arxiv.org/html/2501.15934)
- Frozen CodeBERT + XGBoost appears in **vulnerability** cross-project work (ZSVulD, EMSE 2025), not SATD—transferable *method* for a thesis, not a prior SATD result. — [Springer](https://link.springer.com/article/10.1007/s10664-025-10749-4)
- Modern text embedding families (E5, BGE-M3, Qwen3-embed) are **not** yet central in published SATD ID/categorization papers retrieved here; that is a concrete niche relative to BERT/CodeBERT/Flan-T5/GLM-4.

### Inferences
- Strongest open scientific questions for someone who already beat/matched Sutoyo with frozen embeddings: **(1)** train-augmented vs test-real protocol honesty; **(2)** cross-artifact and cross-project transfer with frozen encoders; **(3)** when code/context encoders beat text-only embeddings on comments vs non-code artifacts; **(4)** evaluation beyond macro-F1 (MCC, FP analysis, expert agreement).
- “LLM-generated debt” in the literature mostly means **synthetic training paraphrases**, not developers admitting AI-written shortcuts in repos—both are open, but only the first is well documented.

### Gaps
- No peer-reviewed 2022–2026 paper was verified that systematically studies **AI-coding-assistant-induced SATD** (ChatGPT/Copilot-written TODOs, etc.) as a detection target.
- No verified head-to-head of **Qwen3 / E5 / BGE-M3** frozen embeddings specifically for SATD outside your project’s work.
- Distribution-shift protocols are inconsistent (within-project CV vs leave-one-project-out vs IMPACT’s custom cross-project set); a survey-grade comparison table was not found.
- IMPACT’s eight-way taxonomy vs Sutoyo/Li four-way taxonomy complicates “beats BERT on 3/4 artifacts” comparisons—mapping categories across papers was not fully verified.
- Security-SATD (arXiv 2024 mixed-methods) and repayment-effort prediction are adjacent gaps, not core ID/categorization, if the thesis stays on detection.

---

## Which directions are realistic for a 1-year undergrad/masters thesis building on frozen-embedding + classifier work?

### Takeaway
Best 1-year extensions keep the **frozen encoder + XGBoost/MLP** stack and change the **evaluation protocol or input representation**—not competing with IMPACT-scale fine-tuned 9B pipelines—while locking claims to Li/Sutoyo artifacts and adding one realism axis (shift, synthetic leakage, or code context).

### Cited Findings (anchors for feasible designs)
- Your stack mirrors patterns already legitimized: embeddings/features + classical ML (IJECE 2022 RF/CNN; Chen XGBoost; Sridharan XGBoost+SMOTE) and Sutoyo’s two-step ID→categorize on AugGPT multi-artifact data. — [IJECE](https://doi.org/10.11591/ijece.v13i2.pp2142-2155); [Sutoyo arXiv](https://arxiv.org/html/2410.15804); [Sridharan](https://arxiv.org/abs/2103.13165)
- Sheikhaei shows **fine-tuning large LLMs helps ID more than categorization** and that CNNs remain competitive on classification—supports a thesis claim that expensive fine-tuning is not always necessary for categorization if protocol is controlled. — [EMSE/arXiv](https://arxiv.org/abs/2405.06806)
- CASTI / Sheikhaei RQ4 show **context helps**, especially with stronger models—feasible to test as frozen dual-input embeddings (comment∥code) without full LLM fine-tuning. — [CASTI](https://doi.org/10.1109/icpc66645.2025.00018); [Sheikhaei](https://arxiv.org/abs/2405.06806)
- IMPACT’s heavy ChatGPT augmentation + dual LLM pipeline sets a SOTA ceiling that is **resource-heavy** for a 1-year student project; citing it as related work / upper bound is more realistic than reimplementing it. — [IMPACT](https://dl.acm.org/doi/full/10.1145/3747180)
- Multi-artifact data and SATDAUG are public; Li’s original different-sources data and Sutoyo’s AugGPT package are the practical corpora. — [SATDAUG](https://arxiv.org/abs/2403.07690); [satd-augmentation](https://github.com/edisutoyo/satd-augmentation)

### Inferences — ranked thesis angles (realistic in ~1 year)

1. **Protocol stress-test (highest fit to your finding)**  
   Fixed frozen encoders (Qwen3/E5/BGE-M3) + XGBoost; systematically vary: original Li imbalance vs SATDAUG; train-on-aug/test-on-real; stratified vs project-aware splits; per-artifact vs joint multi-task head. Claim: quantify *how much* protocol moves F1 vs encoder choice. Builds directly on “data protocol > encoder” for identification and explains categorization wins on 3/4 artifacts.

2. **Cross-artifact / cross-project transfer with frozen embeddings**  
   Train on comments → test on issues/PRs/commits (and leave-one-project-out). Compare artifact-specific classifiers vs one shared embedding space. Novelty: shift study that IMPACT/Sutoyo only partially cover for classical heads. Risk: need careful leakage control (same text across artifacts).

3. **Synthetic-debt validity / leakage audit**  
   Measure near-duplicate overlap between AugGPT paraphrases and test sets; human-label a small sample of synthetic instances; report degradation when synthetic train data is removed or down-weighted. Thesis-sized, high novelty relative to papers that treat AugGPT as settled.

4. **Code/context-aware frozen embeddings (comments only first)**  
   Encode comment alone vs comment+[SEP]+method (CodeBERT or text embedders that accept long context); keep XGBoost head. Position against CASTI (fine-tuned CodeBERT) as a cheaper alternative. Extend later to issues/PRs only if time remains (those lack local code).

5. **Metric & realism package**  
   Report MCC/PR-AUC/FP categories alongside macro-F1; small expert agreement study on model disagreements (inspired by Lambert MCC + Experts-vs-AI). Good masters chapter, weaker as sole contribution unless paired with (1) or (2).

6. **Defer / treat as out-of-scope for 1 year**  
   Full IMPACT-style 8-class GLM-4 ICL; end-to-end LLM taxonomy induction; production TD repayment tooling; training new code LLMs. Cite as future work.

### Practical scoping notes
- Keep **identification and categorization separate** experiments (aligns with Sutoyo/IMPACT) so frozen-embedding wins/losses stay interpretable.
- Prefer **public Li + SATDAUG** corpora; adding a small new labeled slice (one new project) is enough for a cross-project claim without IMPACT-scale labeling.
- Compute budget: frozen embeddings + XGBoost fits laptop/Colab; one optional CodeBERT fine-tune baseline is enough for credibility vs CASTI/Sheikhaei.
- Framing that sells: *“Under matched multi-artifact protocols, modern frozen embeddings + tree classifiers rival fine-tuned BERT/BiLSTM; remaining error is dominated by shift and synthetic-data assumptions.”*

### Gaps
- Exact numerical results of the pre-thesis (which encoder won which artifact; exact F1 deltas vs Sutoyo BERT) were not re-verified from repo artifacts in this research pass—wire those numbers into the proposal from local results tables.
- Advisor constraints (must use industry partner data; must avoid ChatGPT augmentation ethics issues) were unknown; angle (3) vs (4) priority may flip under those constraints.
- Whether a venue like MSR challenge / TechDebt / EMSE journal-first student paper is the target was not specified; MSR data/tool papers favor angle (1)+(3), ICPC-style favors angle (4).
