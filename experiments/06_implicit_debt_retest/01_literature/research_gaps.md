# Research gaps, novelty check and search log

31 December 2026. "Open" means **I did not find it in 45 web calls**. It does not prove that nobody has done it.

## 1. Ranked gaps

| Rank | Gap | Evidence that it is open | Who came closest | Feasible for undergraduates? | Main risk |
|---|---|---|---|---|---|
| 1 | How much **AI-written** SATD do keyword lists *and* the implicit list both miss? | No AI-code study found that labels comments matching no list. Our own 86% / 47% figures use regex hits as the total | CppSATD checked 16,125 non-matching C++ comments; TEST-SATD labelled a random sample | **High.** The 4,000-comment sample exists. Needs two human raters | Debt is rare, so estimates are wide; LLM false positives |
| 2 | Do implicit-SATD detectors work on phrase families they have never seen? | No SATD study found that holds out phrase families | KL-SATD (2020) hid keywords but held none out; Dong et al. (2023) deleted seed words in general text | **High.** Small compute, existing data | Masking also removes meaning; "for now" is 63% of the implicit data |
| 3 | Does the explicit/implicit difference hold on **2026 commits outside AIDev**? | No such study found. AIDev stops 1 Aug 2025; AgentPack stops Oct 2025 | Kraishan (TODO counts on AIDev); Liu et al. (static analysis of AI commits, prior matrix) | **Medium.** Mining is easy; clean authorship is hard | Unmarked agent commits; API limits; other teams may be doing the same |
| 4 | AI/human comparison corrected for label error | None found for SATD. Methods exist outside SE | Egami et al. (DSL); Dobi et al. | **Medium.** Needs a statistics check | Too few human labels gives very wide intervals |
| 5 | A public, human-verified, unseeded SATD set for AI code | None found in the datasets listed in `datasets.csv` | TEST-SATD (human code) | **Medium.** 1,000-2,000 labels | Rater time and agreement |
| 6 | Effect of natural duplicates on SATD detector scores | Yasmin et al. measured duplicates, not their effect on scores | TEST-SATD reports results with and without duplicates | **High**, but a small contribution | May be seen as minor |
| 7 | Repaying implicit AI SATD with LLMs | Repayment studies were opened or seen, but none on implicit AI debt | Sheikhaei et al. (2025) | **Low** | Exact match is only about 10%; heavy compute |

## 2. Novelty check for our three steps

### Step 1: unseen phrase families with triggers masked
**Verdict: partly done. The combination appears new.**

- Already done: training an SATD detector without its keywords and applying it to keyword-free comments (Rantala et al., 2020). Seed deletion in general text classification (Dong et al., 2023). Bias tests on seeded data (Wiegand et al., 2019).
- Not found: leaving out one *implicit* phrase family at a time, masking it, and testing on AI-written comments.
- Safe wording: "To our knowledge, the first phrase-family hold-out test for implicit SATD in AI-written code."
- **Do not claim** to be first to mask SATD keywords.

### Step 2: what both lists miss, by blind stratified labelling
**Verdict: partly done for human code. Appears open for AI-written code.**

- Already done: CppSATD checked the comments its patterns did not match (25 of 16,125). TEST-SATD measured keyword recall on a random sample.
- Not found: the same for AI code, with both list types, blind to author, and with an AI/human comparison.
- **Do not claim** to be first to estimate SATD lexicon recall.

### Step 3: replication on fresh 2026 commits outside AIDev
**Verdict: appears novel for the explicit/implicit split. Confidence is moderate.**

- Partly related: Kraishan (2026) found fewer TODO markers for Codex, but on AIDev.
- This is the step most likely to be overtaken by other teams. Search again just before submission.

## 3. Changes to make to the experiments

1. **Test MIDE without the overlapping features.** Its "marker-free" features match the trigger phrase in 2,670 of 2,853 implicit comments (93.6%; my check using the patterns in `satd_common.py`). Run it (a) as it is, (b) without the pattern features, and (c) with the trigger phrase masked *before* features and embeddings are computed.
2. **Hold out the phrase family everywhere.** Remove it from training positives, and also remove or relabel training *negatives* that contain it. Otherwise the model learns that the phrase means "not debt".
3. **Use controls.** Mask a random span of the same length. Also build matched negatives that contain the phrase but are not debt. Without them, recall alone cannot show understanding.
4. **Report each family separately, plus a plain average.** Pooled results will mostly describe "for now".
5. **Always give the false-positive rate next to recall.** In the team's table, a simple BGE + logistic regression model already reaches 52.2% implicit recall, at a 10.6% false-positive rate. MIDE's 56.1% comes at 5.3%, so the fair comparison is at an equal false-positive rate.
6. **Stop treating the 4,000 unseeded comments as clean.** The paper reads the 5.0% flag rate as proof of a controlled false-positive rate. That only holds if none of them is debt, which is what step 2 has to measure.
7. **Rename "recall" for the 86% / 47% figures** to "share of the two-list pool", until step 2 gives a real total.
8. **Label more than 1,000 comments, or sample by risk.** See the table below.
9. **LLM labels are provisional.** Have people check every LLM positive and a random part of the negatives. Until then, call the results "LLM-labelled".
10. **Change the paper title.** "Hidden in Plain Sight" is already used by an SATD preprint (arXiv 2511.01529, November 2025).

### How precise will step 2 be?

95% exact intervals for a simple random sample (my calculation):

| True rate among unmatched comments | n = 1,000 | n = 2,000 | n = 4,000 |
|---|---|---|---|
| 0.5% | 0.16-1.16% | 0.24-0.92% | 0.31-0.77% |
| 1% | 0.48-1.83% | 0.61-1.54% | 0.72-1.36% |
| 2% | 1.23-3.07% | 1.43-2.71% | 1.59-2.48% |

Small rates matter. The corpus has 739,474 comment blocks, so each 0.1 percentage point is roughly 740 more debt comments. The phrase lists found 5,715 distinct ones. (Blocks are not deduplicated, so this is only a rough scale.)

## 4. Results that would change our story

- If recall on masked, unseen families falls to the false-positive rate, MIDE detects phrases, not debt.
- If unmatched human comments hold as much hidden debt as unmatched AI comments, or more, the "AI hides more debt" claim weakens.
- If the 2026 data shows no implicit difference, the finding may be specific to 2025 agents or to AIDev.

## 5. Search log

45 web calls in total: 18 searches and 27 page fetches. Two fetches returned nothing useful: the ResearchGate review (failed) and one redirect, which I then followed.

Searches, with the wording shortened:

1. SATD in AI coding agents' code comments, 2026
2. Implicit SATD without keywords, LLM, "for now", placeholder, agent pull requests
3. SATD label noise, dataset quality, mislabelled Maldonado data
4. SATD repayment with LLMs, benchmark
5. AIDev, MSR 2026 challenge, technical debt, TODO, placeholder
6. SATD detector generalisation, keyword dependence, masking, unseen patterns
7. Keyword seed bias in abusive language, held-out topics, Wiegand
8. LLMs replacing manual annotation of SE artifacts
9. Baltes guidelines for LLM studies in SE
10. Agents admitting shortcuts: "in a real implementation", "for now", stubs, mocks
11. Keyword classifier recall, stratified sampling, imperfect LLM labels, prediction-powered inference
12. SATD in agent commits versus humans, hedging, late 2026
13. Weak supervision beyond seed words, seed deletion, label bias
14. Augmentation before splitting, paraphrase leakage, SE datasets
15. AI commit datasets, AgentPack, AIDev, 2026
16. King, Lam and Roberts on keyword discovery
17. SATD without TODO/FIXME, keyword removal, implicit admission, 2026
18. SATD datasets in several languages, Zenodo, Hugging Face, licence

## 6. What I could not verify

- **A 2026 systematic review of SATD detection** exists (ResearchGate 400558525), but the page would not open. **Read it before claiming any gap.**
- "Automating TODO-missed Methods Detection and Patching" (arXiv 2405.06225) looks related. I saw it only in search results.
- The MSR 2026 challenge page was cut off, so I saw only part of the programme.
- Most dataset licences were not stated on the pages I read. Check each repository before redistributing data.
- Several preprints show no final venue. They are marked in `papers.csv`.
- I did not follow citations forward from Brahmi et al. or KL-SATD in Google Scholar, and I did not search IEEE Xplore or the ACM Digital Library directly. Both are worth an hour of a student's time.
