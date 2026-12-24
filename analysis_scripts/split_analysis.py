"""False alarms under each aggregation rule on every supported sentence with split support (reviewer comment 4).
Usage: python split_analysis.py SENTENCES.csv OUT.json KEY:THRESHOLD=SPLIT.jsonl,RANDOM.jsonl ...
The threshold is the verifier's tuned one, unchanged. SPLIT holds all split supported sentences; RANDOM is the random sample,
which gives recall and the false alarms on the other supported sentences. Intervals: 2,000 passage-level bootstrap draws."""
import sys, json, numpy as np, pandas as pd
sent = pd.read_csv(sys.argv[1]).query("eval_set in ['ragtruth_test', 'faithbench']").set_index("example_id"); OUT = {}
load = lambda f, k: pd.DataFrame([json.loads(x) for x in open(f)]).drop_duplicates("example_id").join(sent[["cl", "split_" + k]], on="example_id")
def ci(d, x):
    u, inv = np.unique(d.cl.astype(str), return_inverse=True); g = np.random.default_rng(17)
    W = np.stack([np.bincount(g.integers(0, len(u), len(u)), minlength=len(u))[inv] for _ in range(2000)])
    with np.errstate(all="ignore"): b = (W * x).sum(1) / W.sum(1)
    return [round(float(v), 4) for v in (x.mean(), *np.nanpercentile(b, [2.5, 97.5]))]
for a in sys.argv[3:]:
    kt, fs = a.split("="); k, t = kt.split(":"); f1, f2 = fs.split(","); A, B = load(f1, k), load(f2, k); o = OUT[k] = {}
    for nm, d in (("split_supported", A[A["split_" + k].astype(bool) & (A.y == 0)]), ("other_supported", B[~B["split_" + k].astype(bool) & (B.y == 0)]), ("unsupported", B[B.y == 1])):
        m = d.support.map(max); S = {"max": m, "noisy_or": d.support.map(lambda p: 1 - np.prod([1 - q for q in p])), "joint2": d.joint, "max_or_joint": np.maximum(m, d.joint), "whole": d.whole}
        fl = {q: ((1 - v) >= float(t)).values.astype(float) for q, v in S.items()}
        o[nm] = dict(n=len(d), passages=int(d.cl.nunique()), rate={q: ci(d, v) for q, v in fl.items()}, diff={q: ci(d, v - fl["max"]) for q, v in fl.items()})
json.dump(OUT, open(sys.argv[2], "w"), indent=1); print(json.dumps(OUT))
