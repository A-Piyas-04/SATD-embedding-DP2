"""Builds notebooks/kaggle_gpu_transfer.ipynb from 03_ml_experiments.py plus the GPU cells below."""
import json, pathlib
root = pathlib.Path(__file__).resolve().parents[1]
ml = (root / "scripts/03_ml_experiments.py").read_text(encoding="utf-8")
cells = [("markdown", """# SATD: honest evaluation and transfer to AI-written debt (GPU)
Settings: **GPU T4, Internet ON**. All data is downloaded from public GitHub repositories.

1. Qwen3 embeddings + XGBoost (Pipeline B recipe) under a *random* and a *family-grouped* split
2. CodeBERT fine-tuning under the grouped split
3. Both models tested on the 525 hand-labelled AI-agent SATD comments (Brahmi et al., MSR 2026)

Status: written but **not yet executed**; check the first run before quoting any number from it."""),
("code", "%%writefile ml.py\n" + ml),
("code", "!pip install -q -U sentence-transformers openpyxl xgboost accelerate"),
("code", """import json, joblib, numpy as np, pandas as pd, torch, ml
from sklearn.metrics import f1_score, classification_report
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from xgboost import XGBClassifier
ART = "code_comments"          # also: issues, commit-messages, pull-requests
d, sim = ml.sutoyo(ART)
ai, hu, ty = ml.brahmi()
topic = ty.Topic.str.strip().str.lower().map({"requirement":"REQ","code":"C/D","design":"C/D","test":"TES","documentation":"DOC"})
ext = ty[topic.notna()].assign(y=topic.dropna())
print(d.y.value_counts(), ext.y.value_counts())"""),
("code", """# 1. Qwen3-Embedding-0.6B + XGBoost, random vs grouped split
from sentence_transformers import SentenceTransformer
enc = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B", model_kwargs={"torch_dtype": torch.float16}, device="cuda")
enc.max_seq_length = 256
emb = lambda t: enc.encode(list(t), batch_size=128, normalize_embeddings=True, show_progress_bar=True).astype("float32")
u, inv = np.unique(d.t.values, return_inverse=True)
X = emb(u)[inv]; Xext, Xai, Xhu = emb(ext.t), emb(ai.t), emb(hu.t)
xgb = lambda: XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, tree_method="hist", device="cuda", random_state=42)
out = {}
for task in ["ident", "type"]:
    k = np.ones(len(d), bool) if task == "ident" else (d.y != "Not").values
    e, Xe = d[k].reset_index(drop=True), X[k]
    y = np.where(e.y == "Not", "Not", "SATD") if task == "ident" else e.y.values
    lab, yi = np.unique(y, return_inverse=True); o = e.ori.values
    for name, sp in {"random": StratifiedKFold(5, shuffle=True, random_state=42).split(Xe, yi),
                     "grouped": StratifiedGroupKFold(5, shuffle=True, random_state=42).split(Xe, yi, e.fam)}.items():
        p = np.empty(len(e), object)
        for tr, te in sp:
            p[te] = lab[xgb().fit(Xe[tr], yi[tr]).predict(Xe[te])]
        out[f"{task}_{name}"] = {"all": ml.ci_f1(y, p, e.fam), "originals": ml.ci_f1(y[o], p[o], e.fam[o])}
    m = xgb().fit(Xe, yi); joblib.dump({"model": m, "labels": lab}, f"qwen3_xgb_{ART}_{task}.joblib")
    if task == "type":
        out["type_on_AI_SATD"] = ml.ci_f1(ext.y.values, lab[m.predict(Xext)], ext.repo.values)
    else:
        s = list(lab).index("SATD")
        out["recall_AI"], out["recall_human"] = [float((m.predict(v) == s).mean()) for v in (Xai, Xhu)]
print(json.dumps(out, indent=1)); json.dump(out, open("qwen3_results.json", "w"))
del enc; torch.cuda.empty_cache()"""),
("code", """# 2-3. CodeBERT, type classification, one grouped split; early stopping on a grouped validation fold
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments, DataCollatorWithPadding, EarlyStoppingCallback
e = d[d.y != "Not"].reset_index(drop=True); lab, yi = np.unique(e.y, return_inverse=True)
folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(e.t, yi, e.fam))
te, va = folds[0][1], folds[1][1]; tr = np.setdiff1d(np.arange(len(e)), np.r_[te, va])
tok = AutoTokenizer.from_pretrained("microsoft/codebert-base")
class DS(torch.utils.data.Dataset):
    def __init__(s, t, y): s.t, s.y = list(t), list(y)
    def __len__(s): return len(s.t)
    def __getitem__(s, i): return {**tok(s.t[i], truncation=True, max_length=192), "labels": int(s.y[i])}
def metrics(p): return {"f1": f1_score(p.label_ids, p.predictions.argmax(1), average="macro")}
res = []
for seed in [1, 2, 3]:
    m = AutoModelForSequenceClassification.from_pretrained("microsoft/codebert-base", num_labels=len(lab))
    a = TrainingArguments("cb", num_train_epochs=6, per_device_train_batch_size=32, per_device_eval_batch_size=128, learning_rate=2e-5,
        weight_decay=0.01, fp16=True, seed=seed, eval_strategy="epoch", save_strategy="epoch", save_total_limit=1,
        load_best_model_at_end=True, metric_for_best_model="f1", report_to="none")
    t = Trainer(m, a, train_dataset=DS(e.t[tr], yi[tr]), eval_dataset=DS(e.t[va], yi[va]), data_collator=DataCollatorWithPadding(tok),
                compute_metrics=metrics, callbacks=[EarlyStoppingCallback(2)])
    t.train()
    to = te[e.ori.values[te]]
    pt = lab[t.predict(DS(e.t[to], yi[to])).predictions.argmax(1)]
    px = lab[t.predict(DS(ext.t, np.zeros(len(ext)))).predictions.argmax(1)]
    res.append({"seed": seed, "grouped_test_originals": ml.ci_f1(e.y.values[to], pt, e.fam.values[to]), "AI_SATD": ml.ci_f1(ext.y.values, px, ext.repo.values)})
    print(res[-1])
t.save_model("codebert_satd_type"); tok.save_pretrained("codebert_satd_type")
print(classification_report(ext.y, px)); json.dump(res, open("codebert_results.json", "w"))""")]
nb = {"nbformat": 4, "nbformat_minor": 5, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}, "accelerator": "GPU"},
      "cells": [{"id": f"c{i}", "cell_type": k, "metadata": {}, "source": s.splitlines(True), **({"outputs": [], "execution_count": None} if k == "code" else {})} for i, (k, s) in enumerate(cells)]}
for k, s in cells:
    if k == "code" and not s.startswith(("%%", "!")):
        compile(s, "cell", "exec")
(root / "notebooks/kaggle_gpu_transfer.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("built", len(cells), "cells")
