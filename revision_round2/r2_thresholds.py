"""Comment 3: thresholds from all distinct score boundaries, cross-fitted by source document."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
exec(open(HERE + "/common.py", encoding="utf-8").read())
from scipy.stats import norm as N01
NREP, NBOOT, NSPL = 25, 1000, 5   # p-values: gain / bootstrap standard error against the normal distribution, so that Holm's correction over all verifiers and sets is not limited by the number of draws
R = dict(repeats=NREP, bootstrap=NBOOT, splits_per_draw=NSPL)
def prep(x, y):
    """Sorted scores and the candidate cuts: midway between every two adjacent distinct scores, plus flag-all and flag-none."""
    o = np.argsort(x, kind="stable"); xs = x[o]; at = np.flatnonzero(np.r_[True, xs[1:] != xs[:-1]]); u = xs[at]
    return o, at, np.r_[-np.inf, (u[1:] + u[:-1]) / 2, np.inf], y[o]
def ba_at_cuts(pr, W):
    """Balanced accuracy of 'flag if score > cut' at every cut, one row per weight vector."""
    o, at, cuts, y = pr; w = W[:, o]; p = np.add.reduceat(w * y, at, 1).astype(float); n = np.add.reduceat(w * ~y, at, 1).astype(float)
    below = lambda q: np.c_[np.zeros(len(q)), np.cumsum(q, 1)] / q.sum(1)[:, None]
    return (1 - below(p) + below(n)) / 2
def pick_all(pr, W): return pr[2][np.argmax(ba_at_cuts(pr, W) + 0., 1)]
def pick_grid(x, pr, W):
    """The study's original rule: 101 evenly spaced thresholds between the lowest and highest tuning score."""
    o, at, cuts, y = pr; xs = x[o]; B = ba_at_cuts(pr, W); t = np.empty(len(W)); u = xs[at]
    for i in range(len(W)):
        q = xs[W[i, o] > 0]; g = np.linspace(q[0], q[-1], 101); k = np.searchsorted(u, g, "left"); t[i] = g[np.argmax(B[i, k])]   # flag if score >= g
    return t
def ba(x, y, t, W):
    f = x[None] > t[:, None]; return ((W * f * y).sum(1) / (W * y).sum(1) + (W * ~f * ~y).sum(1) / (W * ~y).sum(1)) / 2
def halves(cl, y, n, seed):
    """n random halvings of the documents."""
    u, inv = np.unique(np.asarray(cl, str), return_inverse=True); g = np.random.default_rng(seed); return np.stack([(g.permutation(len(u)) < len(u) // 2)[inv] for _ in range(n)])
def cross(x, y, H, W, how="all"):
    """Tune on each half, score on the other, average the two."""
    pr = prep(x, y); o = 0
    for a in (H, ~H): t = pick_all(pr, W * a) if how == "all" else pick_grid(x, pr, W * a); o = o + ba(x, y, t, (W * ~a).astype(np.float32)) / 2
    return o
for run, d0, vs in (("screening", s, F25), ("expanded", c, FAIR9)):
    for e in SETS4:
        d = sub(d0, e); y = d.y.values; one = np.ones((NREP, len(d)), np.float32); H = halves(d.doc, y, NREP, 11)
        W = weights(d.doc, NBOOT, 23); HB = halves(d.doc, y, NBOOT * NSPL, 29); WB = np.repeat(W, NSPL, 0); src_ = sub(d0, "ragtruth_test"); o = R[f"{run}/{e}"] = {}
        for v in vs:
            x = d["score_" + v].values.astype(float); f = d["flag_" + v].values.astype(bool); pub = lambda w: ((w * f * y).sum(1) / (w * y).sum(1) + (w * ~f * ~y).sum(1) / (w * ~y).sum(1)) / 2
            b0 = pub(one[:1])[0]; al, gr = cross(x, y, H, one).mean(), cross(x, y, H, one, "grid").mean()
            B = cross(x, y, HB, WB).reshape(NBOOT, NSPL).mean(1) - pub(W)
            xs = src_["score_" + v].values.astype(float); ts = pick_all(prep(xs, src_.y.values), np.ones((1, len(xs)), np.float32)); tg = pick_grid(xs, prep(xs, src_.y.values), np.ones((1, len(xs)), np.float32))
            pr = prep(x, y); best = ba_at_cuts(pr, one[:1])[0].max(); gridbest = ba(x, y, pick_grid(x, pr, one[:1]) - 1e-12, one[:1])[0]
            o[v] = dict(auc=r3(auc(x, y))[0], published=r3(b0)[0], all=r3(al)[0], grid=r3(gr)[0], gain=r3([al - b0, *(al - b0 + np.percentile(B - B.mean(), [2.5, 97.5]))]), p=float(2 * N01.sf(abs(al - b0) / B.std())), all_minus_grid=r3(al - gr)[0],
                        in_sample_best=r3(best)[0], in_sample_grid=r3(gridbest)[0], source_all=r3(ba(x, y, ts, one[:1]))[0], source_grid=r3(ba(x, y, tg - 1e-12, one[:1]))[0], distinct=int(len(np.unique(x))))
    ks = [(e, v) for e in SETS4 for v in vs]
    for (e, v), h in zip(ks, holm([R[f"{run}/{e}"][v]["p"] for e, v in ks])): R[f"{run}/{e}"][v]["p_holm"] = float(h)
    for e in SETS4:
        t = pd.DataFrame(R[f"{run}/{e}"]).T; g = np.array([z[0] for z in t.gain]); lo = np.array([z[1] for z in t.gain]); hi = np.array([z[2] for z in t.gain])
        S_ = R[f"{run}/{e}/summary"] = dict(n=len(t), mean_published=r3(t.published.mean())[0], mean_all=r3(t["all"].mean())[0], mean_best=r3(t.in_sample_best.mean())[0], median_gain=r3(np.median(g))[0], iqr=r3(np.percentile(g, [25, 75])), rng=r3([g.min(), g.max()]), above02=int((g > .02).sum()), lo_pos=int((lo > 0).sum()), hi_neg=int((hi < 0).sum()), holm=[v for v in t.index if t.p_holm[v] < .05],
                 grid_diff=r3([t.all_minus_grid.median(), t.all_minus_grid.min(), t.all_minus_grid.max()]), grid_worst=t.all_minus_grid.astype(float).idxmax(), insample_miss=r3([(t.in_sample_best - t.in_sample_grid).median(), (t.in_sample_best - t.in_sample_grid).max()]), median_published=r3(t.published.median())[0], median_all=r3(t["all"].median())[0], median_auc=r3(t.auc.median())[0], src_all_minus_grid=r3([(t.source_all - t.source_grid).median(), (t.source_all - t.source_grid).abs().max()]))
        print(run, e, S_); print(t.sort_values("gain", key=lambda z: [-q[0] for q in z])[["published", "all", "grid", "gain", "p_holm", "in_sample_best"]].head(5 if run == "screening" else 9).to_string())
dump(R, "r2_thresholds.json")
