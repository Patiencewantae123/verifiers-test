"""Compare evidence-aggregation rules on the chunk scores saved by aggregation_run.py (reviewer comment 4).
Usage: python aggregation_analysis.py SENTENCES.csv SCREENING.csv OUT.json KEY=FILE.jsonl ...
Intervals: 95% percentile bootstrap, 2,000 draws over source passages; differences are paired with the maximum rule."""
import sys, json, numpy as np, pandas as pd
keep = ["ragtruth_test", "faithbench"]   # HaluEval sentences almost never need a second chunk
rd = lambda p: pd.read_csv(p).query("eval_set in @keep").set_index("example_id")
sent, scr = rd(sys.argv[1]), rd(sys.argv[2]); OUT = {}
def auc(x, y, W):
    o = np.argsort(x, kind="stable"); x, y, W = x[o], y[o], W[:, o]; at = np.flatnonzero(np.r_[True, x[1:] != x[:-1]])
    p = np.add.reduceat(W * y, at, 1).astype(float); n = np.add.reduceat(W * ~y, at, 1).astype(float)
    with np.errstate(all="ignore"): return (p * (np.cumsum(n, 1) - n / 2)).sum(1) / (p.sum(1) * n.sum(1))
def W_for(cl, D=2000, seed=17):
    u, inv = np.unique(np.asarray(cl, str), return_inverse=True); g = np.random.default_rng(seed)
    return np.stack([np.ones(len(u), int), *[np.bincount(g.integers(0, len(u), len(u)), minlength=len(u)) for _ in range(D)]]).astype(np.float32)[:, inv]
r3 = lambda b: [round(float(b[0]), 4), *[round(float(v), 4) for v in np.nanpercentile(b[1:], [2.5, 97.5])]]
RULES = {"max": lambda r: max(r.support), "mean": lambda r: np.mean(r.support), "noisy_or": lambda r: 1 - np.prod([1 - s for s in r.support]),
         "joint2": lambda r: r.joint, "whole": lambda r: r.whole, "max_or_joint": lambda r: max(max(r.support), r.joint)}
NLI = {f"conflict_{l}": (lambda r, l=l: max(r.support) - l * max(r.contra)) for l in (.25, .5, 1.)}
for a in sys.argv[3 + 1:]:
    k, f = a.split("="); d = pd.DataFrame([json.loads(x) for x in open(f)]); d = d.join(sent[["cl"] + [c for c in sent if c == "split_" + k]], on="example_id")
    rules = dict(RULES); rules.update(NLI if d.contra.iloc[0][0] is not None else {})
    rel = d.released if d.released.notna().any() else d.example_id.map(scr.get("score_" + k)).astype(float); q = rel.notna(); m = 1 - d.support.map(max)
    o = OUT[k] = dict(n=len(d), chunks=round(float(d.support.map(len).mean()), 2), check=dict(n=int(q.sum()), max_abs_diff=round(float((m - rel)[q].abs().max()), 4), median_abs_diff=round(float((m - rel)[q].abs().median()), 5)), sets={})
    for e, g in [("ALL", d), *d.groupby("eval_set")]:
        g = g.reset_index(drop=True); y = g.y.values.astype(bool); W = W_for(g.cl); S = {n: -np.array([fn(r) for r in g.itertuples()], float) for n, fn in rules.items()}
        def pooled(x, keep=None):   # pairs are compared only inside the same set
            nu = de = 0; keep = np.ones(len(g), bool) if keep is None else keep
            for s in g.eval_set.unique():
                m_ = ((g.eval_set == s) & (y | keep)).values; w = W[:, m_]; c = (w * y[m_]).sum(1) * (w * ~y[m_]).sum(1); nu = nu + np.nan_to_num(auc(x[m_], y[m_], w)) * c; de = de + c
            with np.errstate(all="ignore"): return nu / de
        t = o["sets"][e] = dict(n=[int(y.sum()), int((~y).sum())], auc={}, diff={})
        B = {n: pooled(x) for n, x in S.items()}
        for n in S: t["auc"][n] = r3(B[n]); t["diff"][n] = r3(B[n] - B["max"])
        if "split_" + k in g:
            sp = g["split_" + k].astype(bool).values
            for nm, kp in (("split", sp), ("single", ~sp)):
                B = {n: pooled(x, kp) for n, x in S.items()}; t[nm] = dict(n=int((~y & kp).sum()), auc={n: r3(b) for n, b in B.items()}, diff={n: r3(b - B["max"]) for n, b in B.items()})
json.dump(OUT, open(sys.argv[3], "w"), indent=1)
for k, o in OUT.items():
    print(k, o["n"], o["chunks"], o["check"])
    for e, t in o["sets"].items():
        print(" ", e, t["n"], {n: (t["auc"][n], t["diff"][n]) for n in t["auc"]}); [print("    ", z, t[z]["n"], {n: (t[z]["auc"][n][0], t[z]["diff"][n]) for n in t["auc"]}) for z in ("split", "single") if z in t]
