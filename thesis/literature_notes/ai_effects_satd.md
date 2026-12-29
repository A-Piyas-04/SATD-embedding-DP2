# AI / LLM Effects on SATD and Technical Debt

Dense thesis-oriented notes (focus 2023–2026). Distinguish published findings from speculation. Classic SATD detection (Potdar/Shihab keyword mining; Maldonado NLP classifiers) is treated as background; novelty targets AI-induced debt forms, admission-language change, emotion×AI, and Agile TD process effects.

---

## Is there evidence that AI tools change how developers admit debt (TODO/FIXME patterns, issue language)?

### Takeaway
Yes—published mining studies show developers now co-locate AI-tool mentions with classic SATD markers, and that TODO text can itself reshape what Copilot generates; evidence for a *population-level* change in TODO/FIXME rates or issue wording is still thin and mostly correlational/small-N.

### Cited Findings
- From 6,540 unique LLM-referencing code comments (Python/JS GitHub, Nov 2022–Jul 2025), intersecting with TODO/FIXME/HACK/XXX yielded 96 candidates and a final annotated set of **81** GenAI-linked SATD comments; authors propose **GIST** (GenAI-Induced Self-admitted Technical debt) for cases where AI code is adopted with explicit uncertainty about correctness/understanding — [“TODO: Fix the Mess Gemini Created” (arXiv HTML)](https://arxiv.org/html/2601.07786).
- In that GIST sample, debt-type mix vs classic Maldonado distributions: Design 40.74% (vs ~71.84%), Requirement 20.98% (vs ~14.24%), Test 20.98% (vs ~2.09%), Defect 13.58%, Documentation 3.70%; authors flag the shift as **exploratory** given N=81 — [same paper](https://arxiv.org/html/2601.07786).
- AI role attribution in GIST comments: Catalyst 34/81 (41.98%), Source 22/81 (27.2%), Mitigator 19/81, Neutral 6/81 — [same paper](https://arxiv.org/html/2601.07786).
- ICSE 2024 Copilot×TODO study: mined 36,381 TODOs from Boa Python repos; manually evaluated **1,140** Copilot generations over 380 TODO samples; **35.36%** of TODOs whose symptoms were repaid without the TODO were *reproduced* when the unmodified TODO was injected into the prompt — [O’Brien et al., ACM / Concordia PDF](https://das.encs.concordia.ca/pdf/obrien2024prompt.pdf); [DOI](https://doi.org/10.1145/3597503.3639176).
- Same study: docstring-only generations repaid **82/380 (21.58%)** TODOs; stripping the word “TODO” (DS-MTD) raised cumulative repaid TODOs to **122/380 (32.11%)** — published finding that SATD wording acts as a prompt signal, not only a human admission — [O’Brien et al.](https://das.encs.concordia.ca/pdf/obrien2024prompt.pdf).
- Self-admitted GenAI usage (not SATD per se) is now a measurable artifact: mining commits/issues/PRs for ChatGPT and Copilot traces, then manual coding, produced taxonomies of **61** ChatGPT task categories (7 roots) and **39** Copilot categories (6 roots) from 343 and 281 true-positive artifacts — [Tufano et al., Empirical Software Engineering / PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC13658386/); [arXiv HTML](https://arxiv.org/html/2603.26277); [replication](https://github.com/RosaliaTufano/self-admitted-GAI-usage).
- PromptDebt (EASE 2025): in LLM-*consuming* apps (not AI-written application code), 6,042 SATD comments from 93,142 Python files; OpenAI-related files account for **54.49%** of SATD instances; new LLM-specific labels include Prompt Debt (**6.61%** of sampled SATD), Framework Debt 4.31%, Cost Debt 2.10%, Learning Debt 0.60% — [ACM DL PromptDebt](https://dl.acm.org/doi/full/10.1145/3756681.3756976).

### Inferences
- Admission language is bifurcating: (a) classic TODO/FIXME still used, but often *about* AI artifacts (“TODO: test this Copilot generated code”); (b) “self-admitted AI usage” in commits/issues/PRs is a parallel admission channel that can be linked to debt later.
- Copilot can both *create* SATD-like comments unprompted and *fail* when TODOs are pasted raw into prompts—admission text is now part of the generation loop, which classic SATD detection never modeled.
- **Thesis direction A (low–medium new labels):** Longitudinal MSR of TODO/FIXME density and lexical features *before/after* project-level Copilot/Cursor adoption (proxy: tool mentions, `.github/copilot`, AI co-author trailers), comparing admission rate, sentiment, and debt-type mix. Can reuse Maldonado-style detectors + GIST keyword co-occurrence; new annotation mainly for AI-attribution validation, not a full new taxonomy.

### Gaps
- No large published time-series proving TODO/FIXME *volume* rose or fell because of Copilot/ChatGPT adoption (selection bias: only self-admitted AI comments are visible).
- Almost no work on issue-tracker *language* change specifically for TD tickets under AI tooling (vs self-admitted AI usage taxonomies).
- GIST N=81 and keyword filter (TODO/FIXME/HACK/XXX) likely miss non-keyword SATD that mentions AI.

---

## Work on SATD + developer emotion, issue resolution time, Agile / TD management?

### Takeaway
Emotion↔SATD and TD morale effects are established in pre-AI / early-2020s work; AI×Agile TD papers exist but are mostly case studies, practitioner frameworks, or early research forums—**almost no published study yet jointly measures AI-tool use, SATD emotion, and repayment latency**.

### Cited Findings
- Controlled vignette experiment (N=59): ~**30–50%** of developers raise priority when SATD comments express negativity; affected developers ~2× more likely to raise urgency and ~1.5× importance/effort vs decreasing them; **67%** still say using negativity as a priority proxy is unacceptable — [Cassee et al., Empir Software Eng 2025](https://link.springer.com/article/10.1007/s10664-024-10611-z).
- Earlier polarity study: ~30% of surveyed developers agree negativity proxies priority; ~50% prefer discussing SATD in issue trackers not source comments; SATD types differ in negativity (waiting/partial implementations more negative) — [Cassee et al. 2022 polarity paper](https://link.springer.com/article/10.1007/s10664-022-10183-w).
- Mixed-methods field work: design smells / TD activate broad affective responses; TD occurrence linked to lower morale; TD *management* linked to higher morale (interviews + survey + time-waste logs) — [Olsson et al. affective states](https://arxiv.org/html/2009.10660v3); [Besker et al. ESEM 2017](https://doi.org/10.1109/esem.2017.53); [Besker et al. morale PDF](https://www.mn.uio.no/ifi/english/people/aca/antonima/papers/DeveloperMorale.pdf).
- Issue-tracker SATD (Hadoop/Camel, 152 SATD items in 500 issues): majority repaid; median repayment **25.0 hours**, mean **872.3 hours**; often repaid by identifier/creator — [Li et al. ar5iv](https://ar5iv.labs.arxiv.org/html/2007.01568v3).
- Issue-based SATD (SATD-I): only **29%** linkable to code comments; SATD-I issues take longer to close than non-SATD issues despite similar churn; ~60% design-related — [Xavier et al., MSR “Beyond the Code”](https://dl.acm.org/doi/10.1145/3379597.3387459).
- Large SATD repayment-effort ML study: 341,740 SATD items / 1,060 Apache repos; code/design, requirement, and test debt need more repayment effort than non-SATD; BERT/TextCNN beat classic ML — [satd-repayment-effort repo / related work](https://github.com/yikun-li/satd-repayment-effort).
- Agile + GenAI *case study* (46 student teams, Kotlin, GPT vs Gemini): GenAI-assisted refactoring reduced SonarQube smells (Gemini −59.8% overall smells; GPT −77.8% critical) and estimated TD remediation time — [Springer chapter abstract via FH](https://springerlink.fh-diploma.de/chapter/10.1007/978-3-032-39205-3_12) (academic case study; student course setting).
- ACE tool (ICSE SEIP 2025): validated LLM refactorings for automated TD remediation; early user feedback claims AI refactoring helps debt that rarely gets acted on — [ACE DOI](https://doi.org/10.1145/3696630.3730565).
- AMCIS 2025 ERF (planned model, not validated results): GenAI speeds coding but may worsen agile throughput/stability via more complex, less integrable code and rework; cites DORA 2024 claim that +25% GenAI adoption associates with −7.5% stability / −1.5% throughput — [Negi et al. AMCIS](https://aisel.aisnet.org/amcis2025/it_pm/it_pm/9). Treat DORA-linked causal claims as **secondary / needs primary report verification**.
- Agile Alliance practitioner piece: GitClear analysis cited (211M LOC) — duplicated blocks up sharply in 2024, “moved” (refactor) share down; proposes human-supervised PDCA around AI sessions — [Agile Alliance PDCA](https://agilealliance.org/reducing-ai-code-debt/). Treat GitClear figures as **industry analytics**, not peer-reviewed.

### Inferences
- Emotion literature gives ready constructs (negativity, morale, urgency) that can be reapplied to GIST-style comments (“mess Gemini created”) without inventing new psychology measures.
- Resolution-time methods (issue lifecycle, survival analysis of smells, SATD repayment effort models) transfer cleanly to AI-attributed commits and AI-linked SATD.
- **Thesis direction B (medium new labels):** Compare repayment latency and sentiment of (i) GIST/AI-linked SATD vs (ii) matched classic SATD, and (iii) whether AI tools shorten or lengthen time-to-repay (assistant as Mitigator vs Source). Mostly reuse existing SATD + sentiment classifiers; annotate AI-link and role (Source/Catalyst/Mitigator).
- **Thesis direction C (survey / field study; little code labeling):** Agile teams’ TD backlog practices under Copilot/Cursor—whether debt is admitted in comments vs tickets, whether sprint capacity for repayment changes, and emotion/trust effects. Needs survey/interview design more than new Maldonado-scale corpora.

### Gaps
- No peer-reviewed study yet that measures developer emotion *specifically about AI-induced debt*.
- Causal Agile×GenAI×TD evidence is weak: student case studies, ERF models, and industry blog metrics dominate.
- Interaction of negativity-driven prioritization with AI-generated SATD text (which may be more or less negative) is unstudied.

---

## Can LLMs introduce new forms of debt (hallucinated docs, fragile generated tests) that look like SATD or need new labels?

### Takeaway
Published work supports several *new* debt phenomena—prompt/cost/framework debt in LLM apps, GIST uncertainty debt, persistent AI-introduced smells/security issues, and fault-enforcing LLM tests—some fit Maldonado labels, others need new taxonomy entries.

### Cited Findings
- **PromptDebt LLM-specific SATD types** (manual taxonomy on stratified sample of 998/6,042 SATDs): Prompt Debt, Hyperparameter Tuning Debt, LLM-Integrated Framework Debt, Cost Debt, Learning Debt; instruction prompts **38.60%** and few-shot **18.13%** of prompt-technique debt sample most vulnerable — [PromptDebt ACM](https://dl.acm.org/doi/full/10.1145/3756681.3756976).
- **GIST** as conceptual lens: integrating AI code despite knowledge deficit / deferred QA / delegated responsibility; documentation debt includes ChatGPT comments “which may not be accurate” (hallucinated-doc signal inside classic Documentation Debt) — [GIST arXiv](https://arxiv.org/html/2601.07786).
- **In-the-wild AI commit debt:** 302.6k AI-authored commits (Copilot, Claude, Cursor, Gemini, Devin) across 6,299 repos; **484,366** introduced issues; code smells **89.3%**; **7.5–14.8%** of each tool’s commits introduce ≥1 issue; **22.7%** of tracked AI-introduced issues still survive at HEAD; AI commits net-*reduce* smells but introduce more correctness/security issues than they fix — [“Debt Behind the AI Boom” arXiv HTML](https://arxiv.org/html/2603.28592v3).
- Controlled quality study: HumanEval generations—ChatGPT / Copilot / CodeWhisperer correctness 65.2% / 46.3% / 31.1%; average smell-based TD minutes 8.9 / 9.1 / 5.6 — [Yetiştiren et al. arXiv](https://arxiv.org/html/2304.10778v2). (Controlled benchmark—not production SATD.)
- **Fault-enforcing LLM regression tests** named explicitly as a *new form of technical debt*: on 145 PRs (SciPy, Qiskit, pandas), **8–17%** of generated tests enforce faults vs **2.4–4.8%** reveal them; **83–91%** of fault-enforcing tests remain relevant later; when faults accumulate, **83–92%** still enforced and developer suites detect only **14–30%** — [arXiv 2610.11835](https://arxiv.org/abs/2610.11835).
- Agent-generated tests (AIDev dataset; 179,732 agent vs 24,941 human test files): agents higher edge-case variety but higher flakiness-candidate rate (**~0.41–0.435** vs human **~0.30–0.301**), driven by nondeterminism and file I/O—“stealth technical debt” language used by authors — [arXiv 2607.12068](https://arxiv.org/html/2607.12068v1).
- Industry expert vs academic mismatch: maintainability under-studied academically but prioritized by industry as GenAI debt risk; functionally correct LLM patches can still be NFQC-poor — [QA of LLM-generated code arXiv](https://arxiv.org/html/2511.10271v1).
- Pass@1 functional success does **not** correlate with SonarQube quality/security of generated solutions — [arXiv 2508.14727](https://arxiv.org/html/2508.14727).

### Inferences
- Two orthogonal “new debt” families: (1) **debt *in* LLM-powered products** (prompts, tokens, LangChain)—PromptDebt; (2) **debt *from* LLM-written software** (smells, GIST, fault-enforcing tests)—Debt Behind the AI Boom / test papers.
- Many phenomena still *look like* classic SATD (TODO to test/refactor AI code) but the *causal story* (uncertainty, automation bias, oracle-from-implementation) is new—labels may stay Maldonado while explanations and detectors need AI features.
- **Thesis direction D (higher annotation cost):** Extend Maldonado/PromptDebt taxonomies with operational labels: `gist_uncertainty`, `hallucinated_doc`, `fault_enforcing_test`, `prompt_debt`, `ai_security_debt`. Needs new multi-annotator coding guidelines; can bootstrap from GIST (81) + PromptDebt sample + AI-commit smell survivors.
- **Thesis direction (low new labels):** Detect GIST/AI-linked SATD as a *binary overlay* on existing SATD classifiers (LLM-name + generative-verb features)—reuse FSATD/ChatGPT detection work rather than new debt-type labels — [FSATD / ChatGPT vs small models SPE 2024 PDF](https://asi.cs.cityu.edu.hk/paper/SPE_spe.3360.pdf).

### Gaps
- Hallucinated documentation as a *systematic* corpus (beyond a few Documentation Debt examples) is not yet quantified.
- No standard detector for fault-enforcing tests in the wild (study uses mutation injection on historical PRs).
- Cursor-specific SATD language is underrepresented relative to Copilot/ChatGPT/Gemini mentions in GIST mining queries.

---

## What evaluation methods are used (mining GitHub, surveys, controlled studies)?

### Takeaway
Dominant methods are GitHub MSR with keyword/AST filters and manual coding; secondary methods include controlled generation experiments, static-analysis lifecycle tracking, vignette experiments, student agile case studies, and (rarer) surveys/interviews—hybrid designs are emerging.

### Cited Findings
- **MSR + keyword/regex + manual taxonomy:** GIST (GitHub Code Search × 196 queries → AST comments → TODO keywords → dual annotation, κ=0.896) — [GIST](https://arxiv.org/html/2601.07786); PromptDebt (PromptSet files → tokenize comments → SATDDetector + keywords → stratified sample 998 → manual LLM-SATD labels) — [PromptDebt](https://dl.acm.org/doi/full/10.1145/3756681.3756976); Tufano self-admitted AI usage (commits/issues/PRs + n-grams + manual taxonomy) — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC13658386/).
- **Controlled IDE generation experiment:** O’Brien Copilot DS / DS-TD / DS-MTD prompts, multi-rater labeling of repayment/reproduction — [ICSE 2024](https://doi.org/10.1145/3597503.3639176).
- **Benchmark + static quality metrics:** HumanEval + smell/TD-minute scoring across Copilot/ChatGPT/CodeWhisperer — [Yetiştiren et al.](https://arxiv.org/html/2304.10778v2).
- **Differential static analysis over AI-attributed commits + survival to HEAD:** 302.6k commits, Semgrep/style tools before/after, issue matching across renames — [Debt Behind the AI Boom](https://arxiv.org/html/2603.28592v3).
- **Mutation / history simulation for LLM tests:** inject faults into merged PRs, classify fault-enforcing vs revealing, forward-propagate tests — [arXiv 2610.11835](https://arxiv.org/abs/2610.11835).
- **Large comparative static AST of agent vs human tests:** AIDev dataset white-box metrics (assertion strength, edge cases, flakiness candidates) — [arXiv 2607.12068](https://arxiv.org/html/2607.12068v1).
- **Vignette experiments / surveys / interviews (emotion & morale):** Cassee negativity experiment; Besker/Olsson TD morale mixed methods — [Cassee 2025](https://link.springer.com/article/10.1007/s10664-024-10611-z); [Olsson](https://arxiv.org/html/2009.10660v3).
- **LLM-as-detector fusion:** ChatGPT vs small DL models on Maldonado 62,276 comments; FSATD fusion improves cross-project F1 — [SPE PDF](https://asi.cs.cityu.edu.hk/paper/SPE_spe.3360.pdf).
- **Agile classroom case study + SonarQube before/after + post survey:** GenAI refactoring — [Springer case study](https://springerlink.fh-diploma.de/chapter/10.1007/978-3-032-39205-3_12).
- Classic issue-lifecycle / repayment-effort mining remains the template for latency studies — [Li et al.](https://ar5iv.labs.arxiv.org/html/2007.01568v3); [Xavier MSR](https://dl.acm.org/doi/10.1145/3379597.3387459).

### Inferences
- Method stack for a thesis can be: (1) mine self-admitted AI + SATD co-occurrence; (2) optional controlled Copilot/Cursor repayment experiment; (3) lifecycle/survival of AI-introduced smells or AI-linked TODOs; (4) small survey on emotion/Agile practices.
- **Labeling cost map for thesis directions:**
  - *Little new labeled data:* overlay AI-mention features on existing SATD detectors; reuse PromptDebt/GIST public datasets; static-analysis survival on AI co-authored commits (labels = tool rules, not humans).
  - *Moderate new annotation:* AI role (Source/Catalyst/Mitigator); match AI-linked vs classic SATD for repayment time; sentiment on GIST comments.
  - *Heavy new annotation:* full new multi-label taxonomy (prompt/hallucination/test-oracle debt) with guideline development and κ reporting.
- Novelty vs classic SATD detection papers is highest when the *unit of analysis* is AI-attributed change or AI-linked admission, not when only swapping BERT for another classifier on Maldonado comments.

### Gaps
- Few **industrial** controlled studies with professional developers under Cursor/Copilot (student and OSS mining dominate).
- Scarcity of multi-year panel designs that track the same projects’ SATD admission language through AI adoption.
- Replication packages exist for several papers, but cross-paper schema alignment (GIST vs PromptDebt vs AI-commit smells) is not standardized.

---

## Cross-cutting thesis directions (novel vs classic SATD detection)

1. **GIST prevalence & lifecycle (moderate labels)** — Scale GIST mining beyond TODO keywords; measure introduction→removal times vs classic SATD; test whether Mitigator-role AI shortens repayment. Novel relative to Maldonado-style *detection* because the construct is AI-causal admission.
2. **Admission-language shift under AI adoption (low–moderate labels)** — Difference-in-differences on TODO rate, polarity, and debt-type mix around Copilot/Cursor adoption signals; link to self-admitted AI usage artifacts (Tufano taxonomy).
3. **Fault-enforcing / stealth test debt as SATD-adjacent (higher method novelty)** — Operationalize LLM-generated test debt in OSS (flaky patterns, oracle-from-code), relate to Test Debt comments, propose detection without full mutation campaigns.
4. **Emotion × AI-induced debt in Agile TD management (survey + light mining)** — Extend Cassee negativity / Besker morale designs to AI-attributed debt; study whether teams move admissions from comments to issues under AI velocity pressure.

**Speculation vs finding (global):** Claims that GenAI “inevitably” explodes TD, or that DORA associations prove causation, remain **speculative / secondary** until more validated process studies appear. Concrete published findings support: TODO prompts can reproduce debt; AI-linked SATD exists and skews toward test/requirement; LLM apps carry prompt/cost SATD; AI commits leave lasting smells/security issues; LLM tests can encode faults as oracles.
