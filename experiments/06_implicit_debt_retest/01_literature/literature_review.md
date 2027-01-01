# Literature review: what is known, and what our phrase list cannot tell us

Written 31 December 2026. It covers work that is **not** in the team's earlier literature matrix, unless marked "prior matrix".

**How to read the evidence.** I opened 22 papers through a web reader that extracts and summarises pages. I did not read each one line by line. Check any number against the PDF before you put it in the thesis. `papers.csv` shows what was opened and what was only seen in search results.

## Short version

1. Keyword lists miss real debt. This is well supported for human code, but the size of the miss varies a lot between studies.
2. Detectors trained on phrase-matched data can score well by learning the phrases. Research on abusive language shows this clearly.
3. Hiding the keywords while training an SATD detector is **not new**. Rantala et al. did it in 2020. Holding out whole families of *implicit* phrases appears to be new.
4. I found no study that measures how much **AI-written** debt escapes both kinds of list.
5. LLMs can help with labelling, but the literature does not support using them as the only judge.

## 1. SATD research still depends on phrase lists

Most SATD datasets begin with a filter. A list of words, or a model trained on such a list, picks candidates, and people label only those. Anything outside the filter is either ignored or assumed to be clean.

Newer datasets use longer lists. CppSATD uses 677 patterns, including 656 meant to catch debt that is hard to spot ([Pham et al.](https://arxiv.org/abs/2505.01136)). PENTACET adds machine learning to find harder cases, but a follow-up paper reports only combined results for easy and hard cases ([Sridharan et al.](https://arxiv.org/abs/2511.01529)). So "SATD without the usual markers" is a known idea in human code. Our new part is the claim that AI agents *prefer* it.

Tesoro avoids keywords at the selection step, but its candidates come from a model trained on the older Maldonado data ([Hai et al.](https://arxiv.org/abs/2411.05457)). The bias is indirect rather than gone.

One dataset is different. Islam et al. drew 50,000 test-code comments at random and labelled them ([TEST-SATD](https://arxiv.org/abs/2510.22409)). Only 1.28% were SATD. The well-known MAT keyword tool found 61% of them, and many of the missed comments had none of the usual markers. This is the best public human test set for our question.

## 2. How much do lists miss? The answers disagree

| Study | Setting | What was missed |
|---|---|---|
| CppSATD | C++, 677 patterns | 25 of 16,125 checked non-matching comments were SATD (0.155%) |
| TEST-SATD | Java tests, MAT | 39% of SATD |
| Sutoyo et al. 2026 | Architecture debt in Jira issues | 67-79% of true cases |

I used the CppSATD figures to estimate its list recall at about 94%, with a range of 92% to 96%. This is **my calculation, not a result from the paper**. It treats their labels as correct.

The gap between 94% and 61% has several possible causes: list length, type of code, and labelling rules. It means we cannot borrow a recall figure from another study. We have to measure our own.

It also affects a claim in our earlier report. That report says the 64-keyword list finds 86% of human SATD and 47% of AI SATD. The total it divides by contains only comments that our own two regex lists had already found. These figures are therefore **overlap between lists**, not true recall. A list built from phrases we noticed in AI code may also favour AI code. King et al. make the general point: hand-picked keywords are usually biased, and the bias carries into every result built on them ([AJPS 2017](https://doi.org/10.1111/ajps.12291)).

## 3. The circularity problem

If we choose examples by phrase, and then test a detector on examples chosen by the same phrases, a high score may only show that the detector knows the phrases.

Research on abusive language met this problem early. Wiegand et al. found that scores drop strongly once sampling bias is reduced, and that datasets with more *implicit* abuse suffer most ([NAACL 2019](https://doi.org/10.18653/v1/N19-1060)). Nejadgholi and Kiritchenko found that explicit abuse transfers between datasets more easily than implicit abuse ([arXiv](https://arxiv.org/abs/2010.07414)). The effect is not always large, though. Razo and Kübler repeated the sampling comparison on a single text source and saw a weaker effect; where the text came from mattered more ([WOAH 2020](https://aclanthology.org/2020.alw-1.9)). Our experiment should therefore keep the source fixed when it changes the phrases.

There is a known partial remedy. Dong et al. deleted the seed words from training text, and simple seed matching became competitive with stronger methods ([EMNLP 2023](https://doi.org/10.18653/v1/2023.emnlp-main.32)). Deleting *random* words sometimes worked as well or better. We need that as a control, because a change in score after masking may come from the missing text and not from the missing trigger.

In SATD, the closest work is Rantala et al. They trained on comments labelled by TODO, FIXME, HACK and XXX, with those words hidden from the model ([KL-SATD](https://arxiv.org/abs/2008.05159)). It reached 0.88 AUC, which looks strong. But when they checked 100 keyword-free comments that it had flagged with confidence, both raters agreed on only 10 as SATD. **Good scores on seeded data did not carry over to unseeded comments.** That is the outcome we should be ready for.

### This applies to MIDE

I checked the team's code. MIDE removes explicit markers such as TODO, and its paper calls the remaining 16 features "marker-free". Several of those features directly match our implicit phrases, including "for now", "placeholder", "simplified", "stub" and "not implemented".

On `satd_ai_vs_human.csv`, a MIDE feature pattern overlaps the trigger phrase itself in **2,670 of 2,853 implicit comments (93.6%)**. Also, "for now" alone appears in 1,796 of them (63%).

MIDE was not trained on AI labels, so this is not training leakage. It is overlap by design: the features and the test set share a vocabulary. The reported 56.1% recall on AI implicit SATD may still reflect real skill, but the current evaluation cannot show that. The Brahmi test is less affected because its comments were chosen by a different list, but it has only 60 comments without markers.

## 4. Can an LLM do the labelling?

Partly. Ahmed et al. compared people and LLMs on ten software engineering labelling tasks ([arXiv](https://arxiv.org/abs/2408.05534)). Agreement was close to human level on several. On static-analysis warnings it was very poor: 0.15 against 0.80 between people. They support replacing one rater in suitable tasks, not all raters. The community guidelines, accepted at EMSE, ask for human validation, an open-model baseline, and reporting of model versions and prompts ([Baltes et al.](https://arxiv.org/abs/2508.15503)).

SATD has its own warning. On TEST-SATD, GPT-5 found 93% of the debt, yet its F1 was only 0.49 because it flagged too much. When debt is rare, a small false-positive rate ruins the estimate. Suppose 0.5% of comments are debt and the labeller wrongly flags 1% of clean ones. It would report about 1.5%, three times the truth.

Two methods help:

- **Correct the labels.** Egami et al. combine LLM labels on all texts with expert labels on a random part whose sampling chance is known. Without this step, they found serious bias even at 80-90% accuracy ([NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/file/d862f7f5445255090de13b825b880d59-Paper-Conference.pdf)).
- **Sample cleverly.** Dobi et al. sample more from items a model finds suspicious, then reweight. This gave 6 to 11 times more positives in the sample ([KDD 2026](https://arxiv.org/abs/2602.18518)).

Agreement between people needs care too. Tesoro's second phase had 92.8% raw agreement but a kappa of only 0.45. Report both, and add Gwet's AC1, which the team's scoring kit already supports.

## 5. Duplicates and paraphrases

The team already showed that SATDAUG mixes paraphrases with originals. There is a second source of leakage. Yasmin et al. found that 41-65% of SATD comments in five Apache projects are duplicates ([ICPC 2022](https://arxiv.org/abs/2203.15979)). They did not study the effect on detectors, but TEST-SATD gives a hint: after deduplication, MAT's F1 fell from 0.75 to 0.70.

So copies are a problem even without augmentation. Every new split should remove exact copies, keep near-copies together, and keep each repository on one side only. I did not find a paper that audits paraphrase leakage in SATDAUG specifically, but I ran only one search on this topic.

## 6. AI-written code

Work on agent code has grown quickly, and much of it uses AIDev, whose data stops on 1 August 2025 ([Li et al.](https://arxiv.org/abs/2602.09185)). One 2026 preprint counted TODO-type markers in AIDev and found that Codex adds clearly fewer than people do ([Kraishan](https://arxiv.org/abs/2609.17598)). This supports the *explicit* half of our finding, but it is not independent evidence, because the data is the same. I found nothing that tests the *implicit* half.

AgentPack offers 1.8 million agent edits outside AIDev, but it ends in early October 2025 ([Zi et al.](https://aclanthology.org/2026.findings-emnlp.129/)). A true 2026 replication needs fresh commits. Authorship is the main risk: Codex commits carry no marker, so some agent work may be counted as human ([Takerngsaksiri et al.](https://arxiv.org/abs/2609.26847)). That error would normally make the two groups look more alike.

## 7. What this means for the thesis

The literature supports a clear next question: **is the implicit-SATD finding about how agents admit debt, or about the phrases we chose?** Three tests answer it: hide and hold out the phrases, label comments that no list matches, and repeat the comparison on new commits.

Each test can weaken the earlier claims, and that result would still be worth reporting. The field has several lists and many detectors, but few measurements of what they miss.
