S.append(CondPageBreak(70 * mm)); S.append(Paragraph("5. First model results", h1))
p("These are baselines built from word and character features with a linear classifier, trained in the cloud. They are not our Qwen3, E5 or BGE-M3 embedding models, which still need to be run. Scores are macro F1, the average over classes, where 1.00 is perfect.")
S.append(Paragraph("5.1 A correction to our earlier evaluation", h2))
cc = A5["code_comments"]
p(f"The Sutoyo et al. files are already augmented: they mix original comments with machine-made paraphrases. Pipeline A splits after augmentation. Pipeline B splits before <i>extra</i> augmentation, but its input already holds these paraphrases, so both are affected. With a random split of the code comments, {cc['ident']['same_for_SATD_rows']:.0f}% of the SATD test rows have a copy or paraphrase of the same comment in the training data.")
nm5 = {"code_comments": "Code comments", "issues": "Issues", "commit-messages": "Commit messages", "pull-requests": "Pull requests"}
nm5 = {k: v for k, v in nm5.items() if k in A5}
rows = [["Task and source", "Random split, all rows", "Random split, scored on originals", "Copies kept together, scored on originals"]]
g5 = lambda v: f"{v[0]:.2f} [{v[1]:.2f}, {v[2]:.2f}]"
for t, tn in (("ident", "SATD or not"), ("type", "Type of SATD")):
    rows += [[f"{tn}: {nm5[k].lower()}"] + [g5(f1(k, t, s)) for s in ("random_all", "random_originals", "grouped_originals")] for k in nm5]
p("Scores fall once copies of a comment stay on the same side of the split and only original comments are scored:")
S.append(CondPageBreak(74 * mm))
table(rows, [54, 38, 38, 38], "Linear classifier, five-fold cross-validation, 95% intervals in brackets. The files do not say which comment each paraphrase came from, so we matched each one to its most similar original. Some matches will be wrong.")
u = cc["unique_originals"]
p(f"The type task is hit hardest because the rare classes are almost entirely paraphrases. The code-comment file has only {u['TES']} distinct original test-debt comments and {u['DOC']} documentation-debt comments. In pull requests there are {A5['pull-requests']['unique_originals']['REQ']} original requirement-debt comments, and that class drops from {A5['pull-requests']['type']['svm']['per_class_random_all']['REQ']:.2f} to {A5['pull-requests']['type']['svm']['per_class_grouped']['REQ']:.2f}. XGBoost on the same word features falls in the same way (code comments, type: {f1('code_comments','type','random_all','xgb')[0]:.2f} to {f1('code_comments','type','grouped_originals','xgb')[0]:.2f}). <b>What to do:</b> keep copies together when splitting, score only original comments, and report the earlier results again on that basis. The size of the drop for our embedding models is not known yet.")
S.append(Paragraph("5.2 Does a detector trained on human SATD work on AI-written SATD?", h2))
a, h = BI["svm_ai"], BI["svm_human"]; pc = lambda x: f"{100*x:.0f}%"
table([["Share of the paper's SATD comments found", "AI-written", "Human-written"],
 ["All comments", f"{pc(a['recall'])} (n = {a['n']})", f"{pc(h['recall'])} (n = {n(h['n'])})"],
 ["Comments with TODO, FIXME, XXX, hack or workaround", pc(a["recall_with_marker"]), pc(h["recall_with_marker"])],
 ["Comments without those words", f"{pc(a['recall_without_marker'])} (n = {round(a['n']*(1-a['has_marker_pct']/100))})", f"{pc(h['recall_without_marker'])} (n = {round(h['n']*(1-h['has_marker_pct']/100))})"]], [88, 40, 40],
 "Trained on the Sutoyo et al. code comments. The paper's files contain only SATD, so false alarms could not be measured.")
bt = ML["B_type"]; v = bt["type_all4_svm"]["macro_f1"]
p(f"Overall the detector does equally well on both authors, because {a['has_marker_pct']:.0f}% of the paper's AI comments contain a marker word. The weakness is comments without one, and those are the implicit cases that section 4 shows are common in AI code. On the debt type of AI comments the baseline reaches {g5(v)}. Another {bt['ai_topics_outside_4class_pct']:.0f}% of the paper's AI comments have topics outside our four classes, such as dependency or compatibility debt, so the class list needs extending.")
S.append(Paragraph("5.3 Can AI-written and human-written SATD be told apart?", h2))
r1, r2 = C5["auc_all_by_repo"], C5["auc_all_random"]
p(f"Not from the text of keyword-matched comments. When whole repositories are held out, a classifier scores {r1[0]:.2f} [{r1[1]:.2f}, {r1[2]:.2f}] AUC, where 0.50 is guessing. A random split gives {r2[0]:.2f}, most likely because the model learns project vocabulary. So within the older keywords this model sees no reliable difference in style. The difference we found is in how often implicit wording appears.")
