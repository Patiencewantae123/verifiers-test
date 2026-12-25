"""Comment 2 (and 4): document-level uncertainty, simultaneous comparisons with the best, multiple tests."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
exec(open(HERE + "/common.py", encoding="utf-8").read())
from scipy.stats import kendalltau, spearmanr, t as tdist
R = {"n_draws": NB}
BASE = ["lexical", "length"]
A_ = {}
for run, d0, vs in (("screening", s, F25 + sorted(TRAINED) + BASE), ("expanded", c, VS + BASE)):
    for e in SETS4:
        d = sub(d0, e); W = weights(d.doc); y = d.y.values
        A_[run, e] = {v: (auc(d["score_" + v], y)[0], auc(d["score_" + v], y, W)) for v in vs}
def best_set(a, vs):
    """Which verifiers can still be the best (multiple comparisons with the best, Hsu; bootstrap max-t).
    For the truly best verifier i, max_j (theta_j - theta_i)/se_ij exceeds its critical value with
    probability 5%, so the set contains the best one with 95% confidence whichever one happened to win."""
    o = {}
    for i in vs:
        t, T = [], []
        for j in vs:
            if j == i: continue
            dd = a[j][1] - a[i][1]; pt = a[j][0] - a[i][0]; se = dd.std()
            t.append(pt / se); T.append((dd - pt) / se)
        T = np.max(T, 0); o[i] = float((np.sum(T >= max(t)) + 1) / (len(T) + 1))
    return o
def honest(d, vs, n=500, seed=5):
    """Choose the winner on a random half of the documents, score it on the other half."""
    u = np.unique(d.doc); g = np.random.default_rng(seed); y = d.y.values; hit, val, app = [], [], []
    X = {v: d["score_" + v].values for v in vs}
    for _ in range(n):
        m = d.doc.isin(set(g.permutation(u)[:len(u) // 2])).values
        a = {v: auc(X[v][m], y[m])[0] for v in vs}; w = max(a, key=a.get); hit.append(w); app.append(a[w]); val.append(auc(X[w][~m], y[~m])[0])
    k, n_ = np.unique(hit, return_counts=True)
    return dict(winner_share={a: r3(b / n)[0] for a, b in sorted(zip(k, n_), key=lambda z: -z[1])}, apparent=r3(np.mean(app))[0], held_out=r3(np.mean(val))[0])
for run, d0, vs in (("screening", s, F25), ("expanded", c, FAIR9)):
    for e in SETS4:
        a = A_[run, e]; d = sub(d0, e); ps = best_set(a, vs); w = max(vs, key=lambda v: a[v][0])
        R[f"{run}/{e}"] = dict(n=[int(d.y.sum()), int((~d.y).sum())], docs=int(d.doc.nunique()), auc={v: r3([a[v][0], *ci(a[v][1])]) for v in a}, winner=w,
            p_best=ps, best_set=[v for v in sorted(vs, key=lambda v: -a[v][0]) if ps[v] >= .05], half=float(np.median([np.diff(ci(a[v][1]))[0] / 2 for v in a if v not in BASE])),
            selection=honest(d, vs), lead={v: r3([a[w][0] - a[v][0], *ci(a[w][1] - a[v][1])]) for v in a if v != w})
        print(run, e, R[f"{run}/{e}"]["docs"], NAMES[w], a[w][0].round(3), "| 95% set:", [f"{NAMES[v]} {a[v][0]:.3f}" for v in R[f'{run}/{e}']["best_set"]], R[f"{run}/{e}"]["selection"])
# headline contrasts: one Holm family
H = [("ragtruth_test", "bespoke_minicheck_q4", "factcg"), ("ragtruth_test", "bespoke_minicheck_q4", "lexical"), ("halu_eval_single", "deberta_long_nli", "factcg"), ("halu_eval_single", "length", "deberta_long_nli"), ("halu_eval_single", "length", "factcg"), ("faithbench", "factcg", "bespoke_minicheck_q4"), ("faithbench", "factcg", "hhem"), ("faithbench", "factcg", "lexical"), ("faithbench", "factcg", "length")]
o = []
for e, a, b in H:
    q = A_["expanded", e]; x = q[a][1] - q[b][1]; o.append(dict(set=e, a=a, b=b, diff=r3([q[a][0] - q[b][0], *ci(x)]), p=bp(x)))
    if e == "faithbench":   # few documents: check with a delete-one-document jackknife and t(74)
        d = sub(c, e); u = d.doc.unique(); y = d.y.values; f = lambda m: auc(d["score_" + a].values[m], y[m])[0] - auc(d["score_" + b].values[m], y[m])[0]
        J = np.array([f((d.doc != k).values) for k in u]); se = np.sqrt((len(u) - 1) / len(u) * ((J - J.mean()) ** 2).sum()); o[-1]["jackknife"] = r3([o[-1]["diff"][0] - tdist.ppf(.975, len(u) - 1) * se, o[-1]["diff"][0] + tdist.ppf(.975, len(u) - 1) * se])
for x, h in zip(o, holm([x["p"] for x in o])): x["p_holm"] = float(h); print(x)
R["headline"] = o
# transfer: mean AUROC and rank order of the 25
rt = A_["screening", "ragtruth_test"]; bs = {}
for k, e in enumerate(SETS4): d = sub(s, e); W = weights(d.doc, seed=100 + k); bs[e] = {v: auc(d["score_" + v], d.y, W) for v in F25}
mu = {e: np.mean([A_["screening", e][v][0] for v in F25]) for e in SETS4}; mb = {e: np.mean([bs[e][v] for v in F25], 0) for e in SETS4}
R["mean25"] = {e: r3([mu[e], *ci(mb[e])]) for e in SETS4}; x = {e: mb["ragtruth_test"] - mb[e] for e in SETS4[1:]}; h = holm([bp(v) for v in x.values()])
R["drop25"] = {e: dict(diff=r3([mu["ragtruth_test"] - mu[e], *ci(v)]), p=bp(v), p_holm=float(q)) for (e, v), q in zip(x.items(), h)}
from scipy.stats import norm as N01
def tau(vs, A0, e, B0, B1, n=4000):
    p0 = kendalltau([A0["ragtruth_test"][v] for v in vs], [A0[e][v] for v in vs])[0]; M0 = np.array([B0[v][:n] for v in vs]); M1 = np.array([B1[v][:n] for v in vs])
    b = np.array([kendalltau(M0[:, i], M1[:, i])[0] for i in range(n)]); z = N01.ppf(np.clip((b < p0).mean() + (b == p0).mean() / 2, 1 / n, 1 - 1 / n)); q = N01.cdf(2 * z + N01.ppf([.025, .975])) * 100
    return r3([p0, *np.percentile(b, q)]), r3(np.median([kendalltau(M1[:, i], M1[:, i + n // 2])[0] for i in range(n // 2)]))[0]
DED = [v for v in F25 if v != "llm_judge"]       # Llama-3.1-8B once (its better reading), for rank and size analyses
pt = {e: {v: A_["screening", e][v][0] for v in F25} for e in SETS4}; R["tau"] = {}
for nm, vs in (("fair25", F25), ("distinct24", DED)):
    R["tau"][nm] = {}
    for e in SETS4[1:]:
        t_, ce = tau(vs, pt, e, bs["ragtruth_test"], bs[e]); rk = lambda q: sorted(vs, key=lambda v: -pt[q][v]); w0, w1 = rk("ragtruth_test")[0], rk(e)[0]
        R["tau"][nm][e] = dict(tau=t_, ceiling=ce, src_best_rank=rk(e).index(w0) + 1, best=w1, best_src_rank=rk("ragtruth_test").index(w1) + 1, top5=len(set(rk(e)[:5]) & set(rk("ragtruth_test")[:5])))
print(R["drop25"], R["tau"])
# size
PAIRS = [("alignscore_base", "alignscore_large"), ("qwen3_small_judge", "qwen3_judge"), ("deberta_base_nli", "deberta_large_nli"), ("minicheck_roberta", "minicheck_deberta"), ("minicheck_deberta", "minicheck_flan_t5"), ("minicheck_flan_t5", "bespoke_minicheck_q4")]
JD = {"qwen25_judge", "qwen3_small_judge", "qwen3_judge", "granite_guardian", "bespoke_minicheck_q4", "llm_judge_logprob", "llm_judge"}
o, sp = [], []
for e in ("ragtruth_test", "halu_eval_single", "faithbench"):
    a = A_["screening", e]
    for lo, hi in PAIRS: x = a[hi][1] - a[lo][1]; o.append(dict(set=e, hi=hi, lo=lo, diff=r3([a[hi][0] - a[lo][0], *ci(x)]), p=bp(x)))
    for nm, vs in (("all", DED), ("encoders", [v for v in DED if v not in JD]), ("judges", [v for v in DED if v in JD])):
        g = np.random.default_rng(3); sz = np.array([PARAM[v] for v in vs]); au = np.array([a[v][0] for v in vs]); ba = np.array([np.mean([sub(s, e)["flag_" + v][sub(s, e).y].mean(), 1 - sub(s, e)["flag_" + v][~sub(s, e).y].mean()]) for v in vs])
        ix = g.integers(0, len(vs), (4000, len(vs))); b = np.array([spearmanr(sz[i], au[i])[0] if len(set(sz[i])) > 1 and len(set(au[i])) > 1 else np.nan for i in ix])
        rho = spearmanr(sz, au)[0]; perm = np.array([spearmanr(sz, g.permutation(au))[0] for _ in range(10000)]); sp.append(dict(set=e, group=nm, n=len(vs), rho=r3([rho, *ci(b)]), p=float((np.sum(abs(perm) >= abs(rho) - 1e-12) + 1) / 10001), rho_ba=r3(spearmanr(sz, ba)[0])[0], p_ba=float(spearmanr(sz, ba)[1])))
for x, h in zip(o, holm([x["p"] for x in o])): x["p_holm"] = float(h); print(e, x)
for x, h in zip(sp, holm([x["p"] for x in sp])): x["p_holm"] = float(h); print(x)
R["pairs"], R["spearman"] = o, sp
# judge configurations
o = []
for e in SETS4:
    a = A_["screening", e]
    for lo, hi in (("llm_judge", "llm_judge_logprob"), ("llm_judge_logprob", "bespoke_minicheck_q4")): x = a[hi][1] - a[lo][1]; o.append(dict(set=e, hi=hi, lo=lo, diff=r3([a[hi][0] - a[lo][0], *ci(x)]), p=bp(x)))
for x, h in zip(o, holm([x["p"] for x in o])): x["p_holm"] = float(h); print(x)
R["judges"] = o
# comment 4: sentences and documents that the screening sample never used
R["unseen"] = {}
for e in ("ragtruth_test", "halu_eval_single", "faithbench"):
    z = s[s.eval_set.str.startswith(e[:4])]; g = sub(c, e); nd, nsn = ~g.doc.isin(set(z.doc)), ~g.example_id.isin(set(z.example_id)); o = R["unseen"][e] = {}
    for k, m in (("documents", nd), ("sentences", nsn)):
        d = g[m].reset_index(drop=True)
        if not len(d): o[k] = dict(n=[0, 0], docs=0); continue
        W = weights(d.doc); a = {v: (auc(d["score_" + v], d.y)[0], auc(d["score_" + v], d.y, W)) for v in VS + BASE}; ps = best_set(a, FAIR9); w = max(FAIR9, key=lambda v: a[v][0])
        f = {v: [d["flag_" + v][d.y].mean(), d["flag_" + v][~d.y].mean()] for v in VS}
        o[k] = dict(n=[int(d.y.sum()), int((~d.y).sum())], docs=int(d.doc.nunique()), auc={v: r3([a[v][0], *ci(a[v][1])]) for v in a}, ba={v: r3((f[v][0] + 1 - f[v][1]) / 2)[0] for v in VS}, winner=w, best_set=[v for v in sorted(FAIR9, key=lambda v: -a[v][0]) if ps[v] >= .05],
                    tau_full=r3(kendalltau([a[v][0] for v in FAIR9], [A_["expanded", e][v][0] for v in FAIR9])[0])[0]); print(e, k, o[k]["n"], o[k]["docs"], NAMES[w], a[w][0], [NAMES[v] for v in o[k]["best_set"]], "tau", o[k]["tau_full"])
dump(R, "r2_uncertainty.json")
