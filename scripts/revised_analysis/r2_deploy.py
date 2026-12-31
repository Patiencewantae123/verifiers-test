"""Strict source support, precision and recall over prevalences and thresholds."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
exec(open(HERE + "/common.py", encoding="utf-8").read())
NB = 4000; R = {}
# (a) strict source support: a true sentence that the evidence does not state counts as unsupported
rt = SETS["ragtruth_test"]; R["population"] = dict(sentences=len(rt), hallucinated=int(rt.uns.sum()), implicit_only=int(rt.implicit.sum()), rate=r3(rt.uns.mean())[0], strict_rate=r3((rt.uns | rt.implicit).mean())[0])
z = [q for q in map(json.loads, open(DS + "/ragtruth/response.jsonl", encoding="utf-8")) if q["split"] == "test"]; R["implicit_spans"] = [int(sum(l["implicit_true"] for q in z for l in q["labels"])), int(sum(len(q["labels"]) for q in z))]
I = pd.read_csv(HERE + "/../../results_revised/saved_outputs/implicit_factcg.csv").set_index("example_id"); d = sub(c, "ragtruth_test"); im = d.implicit.astype(bool).values & ~d.y.values
R["sampled_implicit"] = int(im.sum()); k = (~d.y.values & ~im).sum(); pop_sup = int((~rt.uns).sum()); W = weights(d.doc, NB, 51); y = d.y.values; o = R["strict"] = {}
for v in VS + ["lexical", "length"]:
    x = d["score_" + v].values; q = [auc(x, y)[0], auc(x[~im], y[~im])[0]]
    # sampled supported sentences stand for pop_sup / 1500 sentences each; hallucinated ones were all scored
    w = np.where(y, 1., pop_sup / (~y).sum()).astype(np.float32); s1 = auc(x, y | im, w[None])[0]; b = auc(x, y | im, W * w) - auc(x, y, W)
    o[v] = dict(main=r3(q[0])[0], dropped=r3(q[1])[0], strict=r3(s1)[0], change=r3([s1 - q[0], *ci(b)]))
# exact for FactCG, for which all 105 such sentences were scored
ids = rt[rt.implicit]; xf = I.score_factcg.loc[ids.example_id].values; g = d[~im]; xx = np.r_[g.score_factcg.values, xf]; yy = np.r_[g.y.values, np.ones(len(xf), bool)]; dd = np.r_[g.doc.values, [doc_of(e_, k_) for e_, k_ in zip(["ragtruth_test"] * len(ids), ids.cl)]]; WW = weights(dd, NB, 53); isI = np.r_[np.zeros(len(g), bool), np.ones(len(xf), bool)]
a0 = auc(xx[~isI], yy[~isI])[0]; a1 = auc(xx, yy)[0]; R["factcg_exact"] = dict(main_without_implicit=r3(a0)[0], strict=r3(a1)[0], change=r3([a1 - a0, *ci(auc(xx, yy, WW) - auc(xx[~isI], yy[~isI], WW[:, ~isI]))]))
R["strict_leader"] = max(FAIR9, key=lambda v: o[v]["strict"]); R["strict_tau"] = r3(__import__("scipy.stats").stats.kendalltau([o[v]["main"] for v in FAIR9], [o[v]["strict"] for v in FAIR9])[0])[0]
fb = json.load(open(DS + "/faithbench/batch_1.json", encoding="utf-8")); ben = Counter_ = {"benign_only": 0, "questionable_or_mixed": 0}
for bn in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 15, 16]:
    for q in json.load(open(f"{DS}/faithbench/batch_{bn}.json", encoding="utf-8"))["samples"]:
        sp = [(int(a["summary_start"]), int(a["summary_end"]), set(a["label"])) for a in q["annotations"]]
        for t, b_, e_ in split(q["summary"]):
            L = [l for x in sp if b_ < x[1] and e_ > x[0] for l in x[2]]
            if L and not any(l.startswith("Unwanted") for l in L): ben["benign_only" if all(l.startswith("Benign") for l in L) else "questionable_or_mixed"] += 1
R["faithbench_excluded"] = ben; print(R)
# (b) precision and recall over prevalence and threshold
PI = [.01, .02, .05, .077, .10, .20, .30, .50]; R["prevalence"] = {"pi": PI}
for e in ("ragtruth_test", "halu_eval_single", "faithbench"):
    d = sub(c, e); y = d.y.values; W = weights(d.doc, NB, 57); src_ = sub(c, "ragtruth_test"); Q = R["prevalence"][e] = {}
    for v in VS + ["lexical", "length"]:
        x = d["score_" + v].values.astype(float); cuts = {}
        if "flag_" + v in d: cuts["tuned"] = d["flag_" + v].values.astype(bool)
        for nm, base in (("target", d), ("source", src_)):
            neg = np.sort(base["score_" + v].values[~base.y.values])[::-1]
            for al in (.01, .05, .10):
                t = neg[int(np.floor(al * len(neg)))]; cuts[f"{nm}_fpr{int(al*100)}"] = x > t
        for nm, f in cuts.items():
            tp, fp = f[y].mean(), f[~y].mean(); bt, bf = rate(f[y], W[:, y]), rate(f[~y], W[:, ~y]); pr = [p * tp / (p * tp + (1 - p) * fp) if tp + fp else np.nan for p in PI]
            pb = [np.where(bt + bf > 0, p * bt / np.maximum(p * bt + (1 - p) * bf, 1e-12), np.nan) for p in PI]
            Q.setdefault(v, {})[nm] = dict(recall=r3([tp, *ci(bt)]), fpr=r3([fp, *ci(bf)]), precision=[r3([a, *ci(b)]) for a, b in zip(pr, pb)])
    for nm in ("tuned", "target_fpr10", "target_fpr5", "target_fpr1"): print(e, nm, "median recall", np.median([Q[v][nm]["recall"][0] for v in FAIR9]).round(3), "median precision", [np.median([Q[v][nm]["precision"][i][0] for v in FAIR9]).round(2) for i in range(len(PI))], "| Bespoke", Q["bespoke_minicheck_q4"][nm]["recall"][0], [q[0] for q in Q["bespoke_minicheck_q4"][nm]["precision"]], "| FactCG", Q["factcg"][nm]["recall"][0], [q[0] for q in Q["factcg"][nm]["precision"]])
dump(R, "r2_deploy.json")
