"""Shared data loading, phrase masking, models and metrics."""
import os, re, zlib
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(_v, "1")   # 2 threads were ~6x slower on the test machine
from pathlib import Path
import numpy as np, pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
REPO = Path(os.environ.get("SATD_REPO", "/home/claude/a-piyas-04/satd-embedding-dp2"))
ROB = os.environ.get("ROBERTA_DIR", "/home/claude/work/roberta")
SUT = ROOT / "03_data/external"
SEED = 42

# ---- copied unchanged from the repo (01_mine_aidev.py / satd_common.py) ----
FAMILIES = {
    "for_now": r"\bfor now\b",
    "placeholder": r"\bplaceholder (?:implementation|for|until|value|logic)\b",
    "in_production": r"\bin a (?:real|production|full)[ -](?:implementation|app|application|world|scenario|system|environment)\b|\bin production,? (?:this|you|we|use)\b",
    "simplified": r"\bsimplified (?:version|implementation|approach|logic)\b",
    "not_yet_impl": r"\bnot (?:yet )?(?:implemented|supported yet)\b",
    "stub_mock_naive": r"\b(?:mock|stub|dummy|basic|naive) implementation\b"}
FAM_RX = {k: re.compile(v, re.I) for k, v in FAMILIES.items()}
ANY_RX = re.compile("|".join(FAMILIES.values()), re.I)
MARK_STRIP = re.compile(r"\b(?:todo|fixme|xxx|hack|hacky|workarounds?|work-around|kludge|technical\s+debt|tech\s+debt)\b"
                        r"(?:\s*[\(\[@][^)\]\n]{1,24}[\)\]]?)?\s*[:\-–—]*", re.I)

def _intent():
    """MIDE's own ten intent patterns, read from the repo so they stay identical."""
    import ast, typing
    src = (REPO / "research/implicit_ai_satd/scripts/satd_common.py").read_text(encoding="utf-8")
    for n in ast.parse(src).body:
        if isinstance(n, ast.AnnAssign) and getattr(n.target, "id", "") == "INTENT_PATTERNS":
            return eval(compile(ast.Expression(n.value), "intent", "eval"), {"re": re})
INTENT = _intent()

def clean(s): return re.sub(r"\s+", " ", re.sub(r"[/*#]+", " ", str(s))).strip()
def strip_markers(s): return re.sub(r"\s+", " ", MARK_STRIP.sub(" ", s)).strip() or " "
def mask_triggers(s): return re.sub(r"\s+", " ", ANY_RX.sub(" ", s)).strip() or " "

def mask_negatives(texts, lengths, seed=SEED):
    """Delete a random word span from each negative, with span lengths drawn from the real trigger lengths."""
    out = []
    for t in texts:
        r = np.random.default_rng([seed, zlib.crc32(t.encode())]); w = t.split()
        k = min(int(r.choice(lengths)), max(len(w) - 1, 0))
        i = int(r.integers(0, len(w) - k + 1)); out.append(" ".join(w[:i] + w[i + k:]) or " ")
    return out

def load_aidev():
    d = pd.read_csv(REPO / "experiments/05_ai_agent_satd/data/processed/satd_ai_vs_human.csv", encoding="utf-8-sig")
    d["t"] = d.text.map(clean); d["key"] = d.t.str.lower()
    pos = d[d.kind == "implicit"].drop_duplicates("key").copy()
    for f, rx in FAM_RX.items(): pos[f] = pos.t.str.contains(rx)
    pos = pos[pos[list(FAMILIES)].any(axis=1)]
    pos["nfam"] = pos[list(FAMILIES)].sum(axis=1)
    pos["fam"] = pos[list(FAMILIES)].idxmax(axis=1)
    u = pd.read_csv(REPO / "research/implicit_ai_satd/data/processed/unseeded_sample.csv")
    u["t"] = u.text.map(clean); u["key"] = u.t.str.lower()
    u = u[(u.t.str.split().str.len() >= 4) & ~u.t.str.contains(ANY_RX)].drop_duplicates("key")
    trig = [len(m.group(0).split()) for t in pos.t for m in ANY_RX.finditer(t)]
    D = pd.concat([pos.assign(y=1), u.assign(y=0, fam="none", nfam=0)], ignore_index=True)
    for f in FAMILIES: D[f] = D[f].fillna(False).astype(bool)
    D["masked"] = np.where(D.y == 1, D.t.map(mask_triggers), "")
    D.loc[D.y == 0, "masked"] = mask_negatives(D.t[D.y == 0].tolist(), trig)
    r = np.random.default_rng(SEED); repos = np.array(sorted(D.repo.astype(str).unique())); r.shuffle(repos)
    D["half"] = D.repo.astype(str).map({x: i % 2 for i, x in enumerate(repos)})
    return D[["t", "masked", "y", "fam", "nfam", "repo", "author_type", "agent", "half", *FAMILIES]], trig

def load_sutoyo(name="code_comments"):
    MAP = {"code/design_debt": "C/D", "code_debt": "C/D", "design_debt": "C/D", "documentation_debt": "DOC",
           "requirement_debt": "REQ", "test_debt": "TES", "non_debt": "Not"}
    d = pd.read_csv(SUT / f"data-augmentation-{name}.csv", sep=";", on_bad_lines="skip").dropna(subset=["text", "classification"])
    d["y"] = d.classification.map(MAP); d["ori"] = d.status.eq("ori"); d["t"] = d.text.map(clean)
    d = d[d.t.str.split().str.len() > 2].dropna(subset=["y"]).reset_index(drop=True)
    d["key"] = d.t.str.lower().str.replace(r"\W+", " ", regex=True).str.strip()
    fam = d.key.astype(object).copy()
    for y, g in d[d.y != "Not"].groupby("y"):          # same family rule as the repo: nearest same-class original
        a, o = g[~g.ori], g[g.ori]
        if len(a) == 0: continue
        v = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), sublinear_tf=True).fit(g.t)
        fam.loc[a.index] = o.key.values[(v.transform(a.t) @ v.transform(o.t).T).toarray().argmax(1)]
    # merge families that share an identical text (transitively)
    par = {}
    def find(x):
        while par.setdefault(x, x) != x: x = par[x]
        return x
    for f, k in zip(fam, d.key): par[find("f" + f)] = find("k" + k)
    d["fam"] = pd.factorize(pd.Series([find("k" + k) for k in d.key]))[0]
    return d

# ---- features / models ----
def intent_X(texts):
    X = []
    for s in map(strip_markers, texts):
        c = [len(rx.findall(s)) for _, rx in INTENT]
        X.append([np.log1p(v) for v in c] + [sum(v > 0 for v in c), np.log1p(sum(c)), np.log1p(len(s.split())),
                  np.log1p(len(s)), min(s.count("?"), 5), min(s.count("!"), 5)])
    return np.array(X, dtype=np.float32)

_tok = _enc = None; _cache = {}
def tokenizer():
    global _tok
    if _tok is None:
        from transformers import RobertaTokenizerFast
        _tok = RobertaTokenizerFast.from_pretrained(ROB)
    return _tok
def embed(texts, bs=32, max_len=64):
    global _enc
    import torch
    if _enc is None:
        from transformers import RobertaModel
        _enc = RobertaModel.from_pretrained(ROB, add_pooling_layer=False).eval()
    todo = sorted({t for t in texts if t not in _cache}, key=len)
    with torch.no_grad():
        for i in range(0, len(todo), bs):
            b = tokenizer()(todo[i:i + bs], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
            h = _enc(**b).last_hidden_state; a = b.attention_mask[..., None]
            for t, v in zip(todo[i:i + bs], ((h * a).sum(1) / a.sum(1)).numpy()): _cache[t] = v
    return np.stack([_cache[t] for t in texts])

class Light:
    """kind: tfidf | intent | emb | emb+intent"""
    def __init__(s, kind): s.kind = kind
    def X(s, t, fit=False):
        if s.kind == "tfidf":
            if fit:
                s.a = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=60000).fit(t)
                s.b = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True, max_features=80000).fit(t)
            return sparse.hstack([s.a.transform(t), s.b.transform(t)]).tocsr()
        P = ([embed(t)] if "emb" in s.kind else []) + ([intent_X(t)] if "intent" in s.kind else [])
        X = np.hstack(P)
        if fit: s.sc = StandardScaler().fit(X)
        return s.sc.transform(X)
    def fit(s, t, y):
        C = {"tfidf": 4.0, "intent": 1.0}.get(s.kind, 0.01)
        s.m = LogisticRegression(C=C, class_weight="balanced", max_iter=2000).fit(s.X(list(t), True), y); return s
    def proba(s, t): return s.m.predict_proba(s.X(list(t)))
    def score(s, t): return s.m.decision_function(s.X(list(t)))

_low = None; _lc = {}
def lower_states(texts, max_len=64, bs=32):
    """Output of the embedding layer and the 8 frozen layers, cached per text (they never change during training)."""
    global _low
    import torch
    from transformers import RobertaModel
    if _low is None:
        _low = RobertaModel.from_pretrained(ROB, add_pooling_layer=False).eval(); _low.encoder.layer = _low.encoder.layer[:8]
    todo = sorted({t for t in texts if t not in _lc}, key=len)
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        for i in range(0, len(todo), bs):
            b = tokenizer()(todo[i:i + bs], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
            h = _low(**b).last_hidden_state.to(torch.bfloat16)
            for t, v, n in zip(todo[i:i + bs], h, b.attention_mask.sum(1)): _lc[t] = v[:n].clone()
    return [_lc[t] for t in texts]

class FT:
    """Fine-tuned RoBERTa: top 4 of 12 layers + linear head are trained; mean pooling; bfloat16 on CPU."""
    def __init__(s, epochs=2, lr=3e-5, bs=16, seed=SEED, cap=2400): s.__dict__.update(epochs=epochs, lr=lr, bs=bs, seed=seed, cap=cap)
    def fit(s, t, y):
        import torch
        from transformers import RobertaModel
        torch.manual_seed(s.seed); rng = np.random.default_rng(s.seed); t, y = np.asarray(list(t), dtype=object), np.asarray(y)
        if s.cap and len(t) > s.cap: k = rng.choice(len(t), s.cap, replace=False); t, y = t[k], y[k]
        s.lab, yi = np.unique(y, return_inverse=True); X = lower_states(list(t))
        s.top = RobertaModel.from_pretrained(ROB, add_pooling_layer=False).encoder; s.top.layer = s.top.layer[8:]
        s.head = torch.nn.Linear(768, len(s.lab))
        w = len(yi) / (len(s.lab) * np.bincount(yi)); w = torch.tensor(np.sqrt(w), dtype=torch.float32)
        opt = torch.optim.AdamW([{"params": s.top.parameters(), "lr": s.lr}, {"params": s.head.parameters(), "lr": 1e-3}], weight_decay=0.01)
        ln = np.array([len(x) for x in X]); batches = []
        for _ in range(s.epochs):              # random batches of similar length, to cut padding
            o = np.lexsort((rng.random(len(t)), (ln + rng.integers(0, 8, len(t))) // 6))
            b = [o[i:i + s.bs] for i in range(0, len(o), s.bs)]; batches += [b[i] for i in rng.permutation(len(b))]
        N = len(batches); warm = max(1, N // 10)
        sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min((i + 1) / warm, max(0.0, (N - i) / max(1, N - warm))))
        s.top.train()
        for b in batches:
            loss = torch.nn.functional.cross_entropy(s._f([X[i] for i in b]), torch.tensor(yi[b]), weight=w)
            loss.backward(); torch.nn.utils.clip_grad_norm_(s.top.parameters(), 1.0); opt.step(); sch.step(); opt.zero_grad()
        s.top.eval(); return s
    def _f(s, X):
        import torch
        n = max(len(x) for x in X); h = torch.zeros(len(X), n, 768); a = torch.zeros(len(X), n)
        for i, x in enumerate(X): h[i, :len(x)] = x.float(); a[i, :len(x)] = 1
        mask = (1 - a)[:, None, None, :] * -1e9
        with torch.autocast("cpu", dtype=torch.bfloat16):
            for l in s.top.layer:
                h = l(h, attention_mask=mask); h = h[0] if isinstance(h, tuple) else h
        h = h.float(); a = a[..., None]
        return s.head((h * a).sum(1) / a.sum(1))
    def logits(s, t, bs=48):
        import torch
        X = lower_states(list(t)); o = np.argsort([len(x) for x in X]); out = np.zeros((len(X), len(s.lab)), np.float32)
        with torch.no_grad():
            for i in range(0, len(X), bs): out[o[i:i + bs]] = s._f([X[j] for j in o[i:i + bs]]).numpy()
        return out
    def score(s, t): L = s.logits(t); return L[:, 1] - L[:, 0]
    def predict(s, t): return s.lab[s.logits(t).argmax(1)]

# ---- metrics ----
BINS = [0, 6, 9, 12, 16, 22, 32, 10 ** 6]
def len_weights(texts, y):
    """Weights that give negatives the same word-count distribution as positives."""
    b = np.digitize([len(x.split()) for x in texts], BINS); y = np.asarray(y); w = np.ones(len(y))
    for k in np.unique(b):
        p, n = (b == k) & (y == 1), (b == k) & (y == 0)
        if n.sum(): w[n] = (p.sum() / max((y == 1).sum(), 1)) / (n.sum() / (y == 0).sum())
    return np.maximum(w, 1e-9)
def auc_ci(y, s, g, w=None, n=500, seed=SEED):
    """ROC-AUC with a 95% interval from resampling whole repositories."""
    y, s = np.asarray(y), np.asarray(s); w = np.ones(len(y)) if w is None else np.asarray(w)
    c, u = pd.factorize(np.asarray(g).astype(str)); r = np.random.default_rng(seed); B = []
    for _ in range(n):
        m = np.bincount(r.integers(0, len(u), len(u)), minlength=len(u))[c]; k = m > 0
        if len(np.unique(y[k])) == 2: B.append(roc_auc_score(y[k], s[k], sample_weight=(w * m)[k]))
    return [round(float(v), 4) for v in (roc_auc_score(y, s, sample_weight=w), *np.percentile(B, [2.5, 97.5]))]
