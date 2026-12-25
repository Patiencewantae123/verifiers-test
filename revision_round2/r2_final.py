"""AUPRC and precision-recall curves by document, ensembles fitted without validation scores, HaluEval by task."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
exec(open(HERE + "/common.py", encoding="utf-8").read())
from sklearn.linear_model import LogisticRegression
NB = 4000; R = {}
def pr(x, y, w, pi):
    """Precision-recall steps and average precision; w: draws x sentences. Within a class the draw weights are normalised, then the
    supported class is weighted so that unsupported sentences make up the share pi."""
    o = np.argsort(-x, kind="mergesort"); xs = x[o]; last = np.r_[np.flatnonzero(np.diff(xs)), len(xs) - 1]
    w = w[:, o].astype(np.float64); yy = y[o]
    tp = np.cumsum(w * yy, 1)[:, last]; fp = np.cumsum(w * ~yy, 1)[:, last]; tp /= tp[:, -1:]; fp /= fp[:, -1:]
    P_ = pi * tp / np.maximum(pi * tp + (1 - pi) * fp, 1e-300)
    return tp, P_, (np.diff(np.c_[np.zeros(len(tp)), tp], axis=1) * P_).sum(1)
GRID = np.linspace(.02, 1, 99)
for e in ("ragtruth_test", "faithbench", "halu_eval_single"):
    d = sub(c, e); y = d.y.values; pi = float(SETS[e].uns.mean()); W = weights(d.doc, NB, 71); Q = R["auprc/" + e] = {"pi": pi, "docs": int(d.doc.nunique())}
    for v in VS + ["lexical", "length"]:
        x = d["score_" + v].values.astype(float); r0, p0, a0 = pr(x, y, np.ones((1, len(x))), pi); b = []; band = []
        for i in range(0, NB, 500):
            rr, pp, aa = pr(x, y, W[i:i + 500], pi); b.append(aa)
            if i < 1000: band += [np.interp(GRID, a_, b_) for a_, b_ in zip(rr, pp)]
        b = np.concatenate(b); q = Q[v] = dict(auprc=r3([a0[0], *ci(b)]), recall=r3(GRID), precision=r3(np.interp(GRID, r0[0], p0[0])), lo=r3(np.quantile(band, .025, axis=0)), hi=r3(np.quantile(band, .975, axis=0)))
        if v in ("bespoke_minicheck_q4", "factcg"): Q["_" + v] = b
        if "flag_" + v in d:
            f = d["flag_" + v].values.astype(bool); tp, fp = f[y].mean(), f[~y].mean(); bt, bf = rate(f[y], W[:, y]), rate(f[~y], W[:, ~y]); g = lambda a, b_: pi * a / np.maximum(pi * a + (1 - pi) * b_, 1e-12)
            q.update(tuned_recall=r3([tp, *ci(bt)]), tuned_fpr=r3([fp, *ci(bf)]), tuned_precision=r3([g(tp, fp), *ci(g(bt, bf))]))
        print(e, v, q["auprc"], q.get("tuned_precision"), q.get("tuned_recall"), flush=True)
    a, b = Q.pop("_bespoke_minicheck_q4"), Q.pop("_factcg"); Q["bespoke_minus_factcg"] = r3([Q["bespoke_minicheck_q4"]["auprc"][0] - Q["factcg"]["auprc"][0], *ci(a - b)]); print("diff", Q["bespoke_minus_factcg"])
# HaluEval by task, mean of the 25 verifiers
for e in ("halu_eval", "halu_eval_single"):
    for t in ("QA", "Dialogue", "Summary"):
        d = sub(s, e); d = d[d.task == t]
        if min(d.y.sum(), (~d.y.astype(bool)).sum()) < 10: continue
        W = weights(d.doc, 2000, 73); m = [auc(d["score_" + v].values, d.y.values) for v in F25]; b = np.mean([auc(d["score_" + v].values, d.y.values, W) for v in F25], 0); q = R.setdefault("by_task", {}).setdefault(e, {})[t] = dict(n=[int(d.y.sum()), int((~d.y.astype(bool)).sum())], mean25=r3([np.mean(m), *ci(b)])); print(e, t, q)
# ensembles: the paper's three rules, fitted on the RAGTruth test sample because the validation scores were not kept
_k = open(REPO + "/src/ragverifier/paper_layout.py", encoding="utf-8").read(); exec(_k[_k.index("KINDS = ("):_k.index("# Sizes of models")])   # the paper's model families
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
def fit(tr, names):
    y = tr.y.values.astype(bool); a = {v: auc(tr["score_" + v].values, y)[0] for v in names}; top = sorted(names, key=lambda v: -a[v])[:3]
    fam = [max(m, key=a.get) for _, ids in KINDS if (m := [v for v in ids if v in a])]; ref = {v: np.sort(tr["score_" + v].values) for v in names}
    pc = lambda d, vs: np.mean([np.searchsorted(ref[v], d["score_" + v].values, side="right") / len(ref[v]) for v in vs], 0)
    X = lambda d: np.column_stack([lg(d["score_" + v].values.astype(float)) for v in names]); mu, sd = X(tr).mean(0), X(tr).std(0) + 1e-9
    m = LogisticRegression(C=.1, max_iter=5000).fit((X(tr) - mu) / sd, y)
    return top, fam, {"top3": lambda d: pc(d, top), "stacked": lambda d: m.decision_function((X(d) - mu) / sd), "family": lambda d: pc(d, fam), "single": lambda d: d["score_" + top[0]].values}
src_ = sub(s, "ragtruth_test").reset_index(drop=True)
for lab, names in (("all24", [v for v in F25 if v != "llm_judge"]), ("without_pyes", [v for v in F25 if v not in ("llm_judge", "llm_judge_logprob")])):
    top, fam, M = fit(src_, names); E = R["ensemble/" + lab] = {"top3": top, "family": fam}; print(lab, top, fam); ps = []
    for e in SETS4:
        d = sub(s, e).reset_index(drop=True); y = d.y.values.astype(bool); W = weights(d.doc, 10000, 79)
        if e == "ragtruth_test":      # in domain: scored out of fold, 25 random halves of the documents
            u = np.unique(d.doc); acc = {k: np.zeros((25, len(d))) for k in M}; G = {k: [] for k in M}; Bt = {k: 0 for k in M}
            for r in range(25):
                h = d.doc.isin(set(np.random.default_rng(3000 + r).permutation(u)[:len(u) // 2])).values
                for a_, b_ in ((h, ~h), (~h, h)):
                    m = fit(d[a_], names)[2]
                    for k in M:
                        x = m[k](d[b_]); G[k].append(auc(x, y[b_])[0]); Bt[k] = Bt[k] + auc(x, y[b_], W[:2000][:, b_]) / 50
            val = {k: (np.mean(G[k]), Bt[k]) for k in M}
        else: val = {k: (auc(M[k](d), y)[0], auc(M[k](d), y, W)) for k in M}
        for k in M:
            q = E.setdefault(e, {})[k] = dict(auc=r3([val[k][0], *ci(val[k][1])]))
            if k != "single":
                dd = val[k][1] - val["single"][1]; est_ = val[k][0] - val["single"][0]; z = est_ / dd.std(); q.update(gain=r3([est_, *ci(dd)]), p=float(2 * __import__("scipy.stats").stats.norm.sf(abs(z)))); ps.append((e, k, q["p"]))
        E[e]["oracle"] = r3(max(auc(d["score_" + v].values, y)[0] for v in names))[0]
    for (e, k, _), h in zip(ps, holm(np.array([p for *_, p in ps]))): E[e][k]["p_holm"] = float(h)
    for e in SETS4: print(e, {k: (v["auc"][0], v.get("gain"), v.get("p_holm") and round(v["p_holm"], 4)) for k, v in E[e].items() if k != "oracle"}, "oracle", E[e]["oracle"])
dump(R, "r2_final.json")
