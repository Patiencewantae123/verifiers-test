"""Comment 1: HaluEval with a length baseline, control for task and length, and an automatic partial relabelling."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
exec(open(HERE + "/common.py", encoding="utf-8").read())
NB = 4000; R = {}; o_, x_ = sub(s, "halu_eval"), sub(s, "halu_eval_single")
fa = [(d["doc"].values, d) for d in (o_, x_)]; J = pd.concat([o_.assign(ver="output"), x_.assign(ver="exact")], ignore_index=True)
# documents are shared between the two samples, so they are resampled together
WJ = weights(J.doc, NB, 41); wo, wx = WJ[:, (J.ver == "output").values], WJ[:, (J.ver == "exact").values]
def mean_auc(fn, vs, *a): return np.mean([fn(v, *a) for v in vs], 0)
VV = F25 + ["length", "lexical"]
R["length_auc"] = {e: r3([auc(sub(d0, e).len, sub(d0, e).y)[0], *ci(auc(sub(d0, e).len, sub(d0, e).y, weights(sub(d0, e).doc, NB)))]) for d0, e in ((c, "ragtruth_test"), (c, "halu_eval"), (c, "halu_eval_single"), (c, "faithbench"))}
R["length_auc_population"] = {}
for e in ("halu_eval", "halu_eval_single"):
    for t in ("QA", "Dialogue", "Summary"):
        q = SETS[e][SETS[e].task == t]; R["length_auc_population"][f"{e}/{t}"] = [int(q.uns.sum()), int((~q.uns).sum()), r3(auc(q.len, q.uns))[0]]
# within-task contrast of label versions, then within task and length, with the SAME weights for both versions
BIN = lambda n: pd.cut(n, [0, 3, 6, 9, 12, 16, 22, 10**6], labels=False).astype(int).astype(str)
for d in (o_, x_): d["g_task"] = d.task; d["g_tl"] = d.task + "|" + BIN(d.len)
def std(d, v, col, w, W=None):
    """AUROC averaged over strata with fixed weights."""
    a = 0
    for g, k in w.items(): m = (d[col] == g).values; a = a + k * np.nan_to_num(auc(d["score_" + v].values[m], d.y.values[m], None if W is None else W[:, m]), nan=.5)
    return a
R["contrast"] = {}
for col in ("crude", "g_task", "g_tl"):
    if col == "crude": o_["crude"] = x_["crude"] = "all"
    a, b = [d.groupby(col).y.agg(["sum", "size"]) for d in (o_, x_)]; w = {}
    for g in a.index.intersection(b.index):
        n = [a["sum"][g], a["size"][g] - a["sum"][g], b["sum"][g], b["size"][g] - b["sum"][g]]
        if min(n) >= 5: w[g] = 1 / (1 / n[0] + 1 / n[1] + 1 / n[2] + 1 / n[3])
    t = sum(w.values()); w = {g: float(k / t) for g, k in w.items()}; q = {}
    used = [int(d[col].isin(w).sum()) for d in (o_, x_)]
    for nm, vs in (("mean25", F25), ("length", ["length"]), ("lexical", ["lexical"])):
        p = [np.mean([std(d, v, col, w)[0] for v in vs]) for d in (o_, x_)]; B = [np.mean([std(d, v, col, w, W) for v in vs], 0) for d, W in ((o_, wo), (x_, wx))]
        q[nm] = dict(output=r3([p[0], *ci(B[0])]), exact=r3([p[1], *ci(B[1])]), diff=r3([p[1] - p[0], *ci(B[1] - B[0])]), p=bp(B[1] - B[0]))
    q["per_model_up"] = int(sum(std(x_, v, col, w)[0] > std(o_, v, col, w)[0] for v in F25)); R["contrast"][col] = dict(strata=w, sentences=used, **q); print(col, len(w), used, q)
# verifiers against the length baseline inside task and length (exact labels, expanded run)
d = sub(c, "halu_eval_single"); W = weights(d.doc, NB, 43); g = (d.task + d.fine).values; R["matched_exact"] = {}
for v in VS + ["length", "lexical"]:
    x = d["score_" + v]; R["matched_exact"][v] = dict(crude=r3([auc(x, d.y)[0], *ci(auc(x, d.y, W))]), task=r3([sauc(x, d.y, d.task)[0], *ci(sauc(x, d.y, d.task, W))]), task_length=r3([sauc(x, d.y, g)[0], *ci(sauc(x, d.y, g, W))]))
R["matched_pairs"] = int(sum((d.y & (g == k)).sum() * (~d.y & (g == k)).sum() for k in np.unique(g))); print(pd.DataFrame({k: {a: b[a][0] for a in b} for k, b in R["matched_exact"].items()}).T)
# the same original outputs, corrected as far as identity allows: a sentence that also occurs word for word in the paired correct output, or in the evidence itself, is supported
H = P[P.set == "halu_eval"].copy(); nm = H.sentence.map(norm).str.lower(); right = H[~H.uns].assign(z=nm[~H.uns]).groupby("cl").z.apply(set).to_dict()
H["copy_right"] = [z in right.get(k, ()) for z, k in zip(nm, H.cl)]; H["copy_ev"] = [len(z.split()) >= 5 and z.strip(' ."') in norm(x).lower() for z, x in zip(nm, H.ctx)]; H["copy"] = H.uns & (H.copy_right | H.copy_ev); u = H[H.uns & (H.nout > 1)]
R["copies"] = {t: dict(n=int((u.task == t).sum()), right=int(u.copy_right[u.task == t].sum()), evidence=int(u.copy_ev[u.task == t].sum()), either=int(u["copy"][u.task == t].sum())) for t in ("QA", "Dialogue", "Summary")}
R["copies"]["single"] = [int((H.uns & (H.nout == 1)).sum()), int((H["copy"] & (H.nout == 1)).sum())]
o_["copy"] = H.set_index("example_id")["copy"].loc[o_.example_id].values; o_["nout"] = H.set_index("example_id").nout.loc[o_.example_id].values; W = weights(o_.doc, NB, 47); R["relabel"] = {}
for nm_, mask in (("all", np.ones(len(o_), bool)), *((t, (o_.task == t).values) for t in ("QA", "Dialogue", "Summary"))):
    y0 = o_.y.values[mask]; k = o_["copy"].values[mask]; y1 = y0 & ~k; w = W[:, mask]; z = {}
    if k.sum() == 0: R["relabel"][nm_] = dict(n=int(mask.sum()), changed=0); continue
    A0, A1 = [np.array([auc(o_["score_" + v].values[mask], y)[0] for v in F25]) for y in (y0, y1)]; B = np.mean([auc(o_["score_" + v].values[mask], y1, w) - auc(o_["score_" + v].values[mask], y0, w) for v in F25], 0)
    R["relabel"][nm_] = dict(n=int(mask.sum()), uns=int(y0.sum()), changed=int(k.sum()), before=r3(A0.mean())[0], after=r3(A1.mean())[0], diff=r3([A1.mean() - A0.mean(), *ci(B)]))
R["multi"] = {t: [int((o_.y & (o_.nout > 1) & (o_.task == t)).sum()), int((o_.y & (o_.task == t)).sum())] for t in ("QA", "Dialogue", "Summary")}
R["multi_outputs"] = int(o_[o_.y & (o_.nout > 1)].example_id.str.rsplit(":", n=1).str[0].nunique())
print(R["length_auc"], R["copies"], R["relabel"], R["multi"], R["multi_outputs"], sep="\n")
dump(R, "r2_halueval.json")
