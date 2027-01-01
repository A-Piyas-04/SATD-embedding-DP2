"""Control for Q1 (added after the first Q1 results). Positives keep their trigger phrase but lose a random OTHER span of the
same length. If performance barely moves, the drop under masking comes from the trigger, not from damaging the text."""
from common import *
def lw_thr(s, y, w):
    s, y, w = np.asarray(s), np.asarray(y), np.asarray(w); n = y == 0; o = np.argsort(s[n]); c = np.cumsum(w[n][o]) / w[n].sum()
    return s[n][o][min(np.searchsorted(c, .95), n.sum() - 1)]
D, trig = load_aidev()
def ctrl(t):
    w = t.split(); r = np.random.default_rng([SEED, zlib.crc32(t.encode())]); m = ANY_RX.search(t)
    a = len(t[:m.start()].split()); k = len(m.group(0).split()); ok = [i for i in range(len(w) - k + 1) if i + k <= a or i >= a + k]
    if not ok: return t
    i = int(r.choice(ok)); return " ".join(w[:i] + w[i + k:])
D["ctrl"] = np.where(D.y == 1, D.t.map(lambda t: ctrl(t) if ANY_RX.search(t) else t), D.masked)
H = load_sutoyo(); H = H[H.ori].drop_duplicates("key"); h = H.t.map(strip_markers); hy = (H.y != "Not").astype(int); R = []
for k in ["tfidf", "intent"]:
    m = Light(k).fit(h, hy)
    for c in ["t", "ctrl", "masked"]:
        neg = "t" if c == "t" else "masked"; x = np.where(D.y == 1, D[c], D[neg]); s = m.score(x); w = len_weights(D.t, D.y)
        thr = lw_thr(s, D.y, w); R.append(dict(model=k, train="human only", positives=c, auc=auc_ci(D.y, s, D.repo, w), recall_at_5fpr=round(float((s[D.y == 1] > thr).mean()), 4)))
        print(R[-1], flush=True)
for k in ["tfidf", "intent"]:
    for c in ["ctrl", "masked"]:
        s = np.zeros(len(D)); y = D.y.values
        for hf in (0, 1):
            tr, te = (D.half != hf).values, (D.half == hf).values
            q = Light(k).fit(D[c][tr], y[tr]).score(D[c][te]); s[te] = np.searchsorted(np.sort(q[y[te] == 0]), q, side="right") / (y[te] == 0).sum()
        thr = lw_thr(s, y, len_weights(D.t, y)); R.append(dict(model=k, train="AIDev other half", positives=c, auc=auc_ci(y, s, D.repo, len_weights(D.t, y)), recall_at_5fpr=round(float((s[y == 1] > thr).mean()), 4)))
        print(R[-1], flush=True)
pd.DataFrame(R).to_csv(ROOT / "05_results/q1_span_control.csv", index=False)
