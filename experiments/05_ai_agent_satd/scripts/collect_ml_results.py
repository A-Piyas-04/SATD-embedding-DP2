"""Rebuilds results/ml_results.json from the short result slices printed by the cloud run.
Usage: python collect_ml_results.py <log file with the slices> <number of the last slice>"""
import json, re, sys
raw = open(sys.argv[1], encoding="utf-8").read()
last = int(sys.argv[2])
sl = {}
for i, t in re.findall(r"tool_result: S(\d+)/%d\|(.*?)\| Shell cwd" % last, raw):
    sl.setdefault(int(i), set()).add(t.replace('\\"', '"'))
bad = [i for i in range(last + 1) if len(sl.get(i, ())) != 1]
assert not bad, f"missing or conflicting slices {bad}"
assert all(len(next(iter(sl[i]))) == 340 for i in range(last)), "a slice was cut"
s = "".join(next(iter(sl[i])) for i in range(last + 1))
open("results/ml_results_raw.txt", "w", encoding="utf-8").write(s.replace(";;", "\n") + "\n")
out = {"A": {}}
for part in s.split(";;"):
    tag, body = part.split("=", 1)
    d = json.loads(re.sub(r"([{,])([^{}\[\],:]+):", r'\1"\2":', body))
    m = re.match(r"A_(code_comments|issues|commit-messages|pull-requests)_", tag)
    if not m:
        out[tag] = d
        continue
    a = out["A"].setdefault(m[1], {})
    for k, v in d.items():
        if k in ("ident", "type"):
            a.setdefault(k, {}).update(v)
        else:
            a[k] = v
json.dump(out, open("results/ml_results.json", "w"), indent=1)
print({k: {t: list(v[t]) for t in ("ident", "type") if t in v} for k, v in out["A"].items()}, [k for k in out if k != "A"])
