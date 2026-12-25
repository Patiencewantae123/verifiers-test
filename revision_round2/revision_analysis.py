"""Analyses added for the reviewer's eight comments. No verifier is re-run here.

Inputs: the public repository (branch test-2) and the three datasets at the commits pinned in
configs/01_diagnose.yaml. Usage: python revision_analysis.py REPO DATASETS OUTDIR
Intervals: 95% percentile bootstrap, 2,000 draws, resampling source passages, not sentences.
"""
import sys, re, json, types, importlib, itertools, hashlib, os, warnings
from functools import lru_cache
import numpy as np, pandas as pd, statsmodels.api as sm
from statsmodels.stats.proportion import proportion_confint
warnings.filterwarnings("ignore")
REPO, DS, OUT = sys.argv[1:4]; os.makedirs(OUT, exist_ok=True)
pkg = types.ModuleType("rv"); pkg.__path__ = [REPO + "/src/ragverifier"]; sys.modules["rv"] = pkg
llm = types.ModuleType("rv.llm"); llm.CachedChatClient = object; sys.modules["rv.llm"] = llm
S = importlib.import_module("rv.sentences"); T = importlib.import_module("rv.taxonomy"); V_ = importlib.import_module("rv.verifiers")
split, terms = S.split_sentences_with_offsets, T._content_terms
ct = lru_cache(None)(lambda x: terms(x)); D = 2000; RES = {}
def r3(x): return [round(float(v), 4) for v in np.atleast_1d(x)]

# ------------------------------------------------------------ data: every sentence, with span cover
WT = re.compile(r"\w+(?:[-'’.,]\w+)*")
def cover(text, b, e, spans):
    t = [(b + m.start(), b + m.end()) for m in WT.finditer(text[b:e])]
    return sum(any(x < f and y > s for s, f in spans) for x, y in t), len(t)
def passages(si):
    if isinstance(si, str): return si
    for k in ("passages", "context", "document", "source"):
        if si.get(k):
            q = si.get("question"); return f"Question: {q}\n\n{si[k]}" if q else str(si[k])
    return json.dumps(si, ensure_ascii=False, sort_keys=True)
md5 = lambda x: hashlib.md5(x.encode()).hexdigest()
src = {x["source_id"]: x for x in map(json.loads, open(DS + "/ragtruth/source_info.jsonl", encoding="utf-8"))}
rows = []
for q in map(json.loads, open(DS + "/ragtruth/response.jsonl", encoding="utf-8")):
    so = src[q["source_id"]]; ctx = passages(so["source_info"])
    for i, (t, b, e) in enumerate(split(q["response"])):
        ov = [l for l in q["labels"] if b < l["end"] and e > l["start"]]; un = [l for l in ov if not l["implicit_true"]]
        k, n = cover(q["response"], b, e, [(l["start"], l["end"]) for l in un])
        rows.append(dict(set="ragtruth_" + q["split"], example_id=f"ragtruth:{q['id']}:{i}", cl=str(q["source_id"]), task=so["task_type"], sentence=t, uns=bool(un), k=k, n=n, types="|".join(sorted({l["label_type"] for l in un})), implicit=bool(ov) and not un, due_null=any(l["due_to_null"] for l in un), spans=[(max(l["start"], b) - b, min(l["end"], e) - b) for l in un], ctx=ctx))
for bn in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 15, 16]:
    for q in json.load(open(f"{DS}/faithbench/batch_{bn}.json", encoding="utf-8"))["samples"]:
        sp = [(int(a["summary_start"]), int(a["summary_end"]), set(a["label"])) for a in q["annotations"]]
        for i, (t, b, e) in enumerate(split(q["summary"])):
            ov = [x for x in sp if b < x[1] and e > x[0]]; un = [x for x in ov if any(l.startswith("Unwanted") for l in x[2])]
            if ov and not un: continue
            k, n = cover(q["summary"], b, e, [x[:2] for x in un])
            rows.append(dict(set="faithbench", example_id=f"faithbench:{bn}:{q['sample_id']}:{i}", cl=md5(str(q["source"])), task="Summary", sentence=t, uns=bool(un), k=k, n=n, types="|".join(sorted({l.split(".")[-1] for x in un for l in x[2] if l.startswith("Unwanted.")})), implicit=False, due_null=False, spans=[(max(x[0], b) - b, min(x[1], e) - b) for x in un], ctx=str(q["source"])))
for task, nm in (("qa", "QA"), ("dialogue", "Dialogue"), ("summarization", "Summary")):
    for ix, row in enumerate(map(json.loads, open(f"{DS}/halu_eval/{task}_data.json", encoding="utf-8"))):
        p = (["Question: " + row["question"]] if row.get("question") else []) + (["Dialogue history: " + row["dialogue_history"]] if row.get("dialogue_history") else [])
        ctx = "\n\n".join(p + [str(row.get("knowledge", row.get("document", "")))]); tmp = []
        for f, sup in [(a + "_" + b, a == "right") for a in ("right", "hallucinated") for b in ("answer", "response", "summary")]:
            if row.get(f):
                ss = split(str(row[f]))
                tmp += [dict(set="halu_eval", example_id=f"halu_eval:{task}:{ix}:{f}:{i}", cl=f"{task}:{ix}", task=nm, sentence=t, uns=not sup, ctx=ctx, nout=len(ss)) for i, (t, _, _) in enumerate(ss)]
        ex = all(x["nout"] == 1 for x in tmp)
        for x in tmp: x["exact"] = ex
        rows += tmp
P = pd.DataFrame(rows); P["len"] = P.sentence.str.split().str.len()
P["nov"] = [(len(terms(t) - ct(x)) / len(terms(t)) if terms(t) else 0.) for t, x in zip(P.sentence, P.ctx)]
P["exact"] = P.exact.fillna(False).astype(bool)
SETS = {"ragtruth_test": P[P.set == "ragtruth_test"], "halu_eval": P[P.set == "halu_eval"], "halu_eval_single": P[P.exact], "faithbench": P[P.set == "faithbench"]}
c = pd.read_csv(REPO + "/outputs/merged/confirmatory_all_sets.csv"); s = pd.read_csv(REPO + "/outputs/merged/screening_all_sets.csv")
IX = P.set_index("example_id")
for n, d in (("confirmatory", c), ("screening", s)):
    j = IX.loc[d.example_id]; ok = (j.sentence.values == d.sentence.values) & (j.uns.values == (d.is_unsupported == 1).values) & (j.ctx.values == d.context.values)
    RES["match_" + n] = [int(ok.sum()), len(d)]; assert ok.all()
KEEP = ["cl", "k", "n", "types", "implicit", "due_null", "nout", "len", "nov"]
c = c.merge(IX[KEEP], left_on="example_id", right_index=True); s = s.merge(IX[KEEP], left_on="example_id", right_index=True)
LABS = ["1-10", "11-20", "21-30", ">30"]; CUT = lambda x: pd.cut(x, [0, 10, 20, 30, 10**6], labels=LABS)
for d in (c, s):
    d["y"] = d.is_unsupported == 1; d["lb"] = CUT(d.len); d["cov"] = d.k / d.n; d["cw"] = d.context.str.split().str.len(); d["task"] = d.task.replace("Summarization", "Summary")
    d["fine"] = pd.cut(d.len, [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 23, 26, 30, 40, 10**6]).astype(str)
VS = [x[6:] for x in c if x.startswith("score_")]; FAIR = [v for v in VS if v != "lettucedetect_large"]
F25 = [x[6:] for x in s if x.startswith("score_") and "lettucedetect" not in x]
NAME = dict(pd.read_csv(REPO + "/outputs/merged/confirmatory_verifiers.csv")[["verifier", "name"]].values)

# ------------------------------------------------------------ statistics
def W_for(cl, seed=17):
    u, inv = np.unique(np.asarray(cl, str), return_inverse=True); g = np.random.default_rng(seed)
    return np.stack([np.bincount(g.integers(0, len(u), len(u)), minlength=len(u)) for _ in range(D)]).astype(np.float32)[:, inv]
def auc(x, y, W=None):
    x = np.asarray(x, float); y = np.asarray(y, bool); W = np.ones((1, len(x)), np.float32) if W is None else W
    o = np.argsort(x, kind="stable"); x, y, W = x[o], y[o], W[:, o]; at = np.flatnonzero(np.r_[True, x[1:] != x[:-1]])
    p = np.add.reduceat(W * y, at, 1).astype(float); n = np.add.reduceat(W * ~y, at, 1).astype(float)
    with np.errstate(all="ignore"): return (p * (np.cumsum(n, 1) - n / 2)).sum(1) / (p.sum(1) * n.sum(1))
def sauc(x, y, g, W=None):
    """AUROC over pairs inside the same stratum only."""
    x = np.asarray(x, float); y = np.asarray(y, bool); g = np.asarray(g, str); W = np.ones((1, len(x)), np.float32) if W is None else W; a = b = 0
    for k in np.unique(g):
        q = g == k
        if y[q].any() and not y[q].all():
            m = (W[:, q] * y[q]).sum(1).astype(float) * (W[:, q] * ~y[q]).sum(1); a = a + np.nan_to_num(auc(x[q], y[q], W[:, q])) * m; b = b + m
    return a / b
def rate(f, W=None):
    f = np.asarray(f, float)
    with np.errstate(all="ignore"): return np.array([f.mean()]) if W is None else (W @ f) / W.sum(1)
ci = lambda x: np.nanpercentile(x, [2.5, 97.5])
def est(fn, d, W, q=None, vs=FAIR, agg=np.median):
    """Median over verifiers of fn, with an interval."""
    q = np.ones(len(d), bool) if q is None else q; g = d[q]
    a = agg([fn(g, v, None) for v in vs], 0); b = agg([fn(g, v, W[:, q]) for v in vs], 0); return r3([a[0], *ci(b)])
A = lambda d, v, W: auc(d["score_" + v], d.y, W)
def Rc(d, v, W): q = d.y.values; return rate(d["flag_" + v].values[q], None if W is None else W[:, q])
def Fp(d, v, W): q = ~d.y.values; return rate(d["flag_" + v].values[q], None if W is None else W[:, q])
sub = lambda d, e: d[d.eval_set == e].reset_index(drop=True)

# ------------------------------------------------------------ comment 1: length
R = RES["length"] = {}
for e, d in SETS.items():
    W = W_for(d.cl) if len(d) < 30000 else None; d = d.assign(lb=CUT(d.len)); o = {}
    for l in LABS:
        q = (d.lb == l).values; u = d.uns.values[q]; o[l] = dict(n=int(q.sum()), uns=int(u.sum()), rate=r3([u.mean(), *(ci(rate(u, W[:, q])) if W is not None else proportion_confint(u.sum(), q.sum(), method="wilson"))]))
    o["length_auc_all"] = r3(auc(d.len, d.uns)); R[e] = dict(freq=o)
for e in SETS:
    d = sub(c, e); W = W_for(d.cl); o = R[e]; o["length_auc_sample"] = r3([auc(d.len, d.y)[0], *ci(auc(d.len, d.y, W))]); o["det"] = {}
    for l in LABS:
        q = (d.lb == l).values; o["det"][l] = dict(n=[int((q & d.y).sum()), int((q & ~d.y).sum())], auc=est(A, d, W, q), recall=est(Rc, d, W, q), fpr=est(Fp, d, W, q))
    g = (d.task + d.fine).values; o["matched"] = {}
    for v in VS:
        x = d["score_" + v]; b = sauc(x, d.y, g, W); a0 = auc(x, d.y); a1 = sauc(x, d.y, g)
        o["matched"][v] = dict(crude=r3(a0), matched=r3([a1[0], *ci(b)]), diff=r3([a1[0] - a0[0], *ci(b - auc(x, d.y, W))]), bins=[r3(auc(x[d.lb == l], d.y[d.lb == l]))[0] for l in LABS])
    o["matched_median"] = r3([np.median([auc(d["score_" + v], d.y)[0] for v in FAIR]), np.median([sauc(d["score_" + v], d.y, g)[0] for v in FAIR])])

# ------------------------------------------------------------ comment 2: hallucinated share of the sentence
R = RES["share"] = {}
GR = ["<=1/3", "1/3-2/3", "2/3-<1", "entire"]
for e in ("ragtruth_test", "faithbench"):
    d = sub(c, e); W = W_for(d.cl); y = d.y.values; g = pd.cut(d["cov"], [-.01, 1/3, 2/3, .9999, 1], labels=GR).astype(str).values; o = R[e] = {"groups": {}, "verifiers": {}}
    M = {k: y & (g == k) for k in GR}; M["partial"] = y & (g != "entire")
    for k, m in M.items():
        q = m | ~y; o["groups"][k] = dict(n=int(m.sum()), med_len=float(d.len[m].median()), med_nov=float(d.nov[m].median()), recall=est(Rc, d, W, q), auc=est(A, d, W, q))
    kw = d.k.values.astype(float)
    for v in VS:
        f = d["flag_" + v].values.astype(float); en, pa = M["entire"], M["partial"]; b = rate(f[en], W[:, en]) - rate(f[pa], W[:, pa]); wr = (W[:, y] @ (kw * f)[y]) / (W[:, y] @ kw[y])
        o["verifiers"][v] = dict(partial=r3(f[pa].mean())[0], entire=r3(f[en].mean())[0], diff=r3([f[en].mean() - f[pa].mean(), *ci(b)]), recall=r3(f[y].mean())[0], content_recall=r3([(kw * f)[y].sum() / kw[y].sum(), *ci(wr)]), rec=[r3(f[M[k]].mean())[0] for k in GR])
    o["median_recall"], o["median_content_recall"] = [r3(np.median([o["verifiers"][v][k] if k == "recall" else o["verifiers"][v][k][0] for v in FAIR]))[0] for k in ("recall", "content_recall")]
    u = SETS[e]; u = u[u.uns]; cv = u.k / u.n; RES["share"][e]["population"] = dict(n=len(u), entire=r3((cv > .9999).mean())[0], median=r3(cv.median())[0], mean=r3(cv.mean())[0])
h = P[(P.set == "halu_eval") & (P.task == "Dialogue") ]; ri = h[~h.uns].groupby("cl").sentence.apply(set).to_dict(); m = h[h.uns & (h.nout > 1)]
RES["dialogue_verbatim_noise"] = [int(sum(a in ri.get(b, ()) for a, b in zip(m.sentence, m.cl))), len(m)]

# ------------------------------------------------------------ comment 3: datasets
R = RES["data"] = {}
cwf = lru_cache(None)(lambda x: len(x.split()))
def desc(d):
    cx = [cwf(x) for x in d.drop_duplicates("cl").ctx]; u, p = d[d.uns], d[~d.uns]
    return dict(n=len(d), rate=r3(d.uns.mean())[0], evidence=int(d.cl.nunique()), ctx=r3(np.percentile(cx, [50, 25, 75])), len=[float(u.len.median()), float(p.len.median())], nov=r3([u.nov.median(), p.nov.median()]), nov_auc=r3(auc(d.nov, d.uns))[0], len_auc=r3(auc(d.len, d.uns))[0])
for e, d in SETS.items():
    R[e] = {"all": desc(d)}
    for t, g in d.groupby("task"): R[e][t] = desc(g)
R = RES["by_task"] = {}
for e in SETS:
    d = sub(c, e); W = W_for(d.cl); z = sub(s, e); Wz = W_for(z.cl); R[e] = {}
    for t in ["ALL", *sorted(d.task.unique())]:
        q = np.ones(len(d), bool) if t == "ALL" else (d.task == t).values; qz = np.ones(len(z), bool) if t == "ALL" else (z.task == t).values
        if d.y[q].sum() < 10: continue
        R[e][t] = dict(n=[int((q & d.y).sum()), int((q & ~d.y).sum())], auc=est(A, d, W, q), recall=est(Rc, d, W, q), fpr=est(Fp, d, W, q), mean25=est(A, z, Wz, qz, F25, np.mean))
z = sub(s, "halu_eval"); Wz = W_for(z.cl)
RES["dialogue_output"] = {k: est(A, z, Wz, ((z.task == "Dialogue") & q).values, F25, np.mean) for k, q in (("one", z.nout == 1), ("multi", z.nout > 1))}
d = c[c.eval_set.isin(["ragtruth_test", "faithbench"])].copy(); d["conflict"] = d.types.fillna("").str.contains("Conflict|Intrinsic").astype(int); d["fb"] = (d.eval_set == "faithbench").astype(int)
d["loglen"] = np.log2(d.len); d["logctx"] = np.log2(d.cw); d["typed"] = (d.error_type.isin(["NUMERIC", "ENTITY", "NEGATION"])).astype(int); d["d2t"] = (d.task == "Data2txt").astype(int); d["qa"] = (d.task == "QA").astype(int); d["nov10"] = d.nov * 10; d["cov10"] = d["cov"] * 10
def fit(g, cols, show=None):
    L = pd.concat([g[cols + ["cl"]].assign(f=g["flag_" + v].values, v=v) for v in FAIR]); X = pd.concat([L[cols].astype(float), pd.get_dummies(L.v).astype(float)], axis=1)
    m = sm.GLM(L.f, X, family=sm.families.Binomial()).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(L.cl)[0]})
    return {k: dict(OR=r3([np.exp(m.params[k]), *np.exp(m.conf_int().loc[k])]), p=float(m.pvalues[k])) for k in (show or cols)}
u = d[d.y & d["cov"].notna()]; p = d[~d.y]
RES["reg"] = dict(rt_recall=fit(u[u.fb == 0], ["cov10", "loglen", "nov10", "conflict", "typed", "d2t", "qa"]), fb_recall=fit(u[u.fb == 1], ["cov10", "loglen", "nov10", "conflict", "typed"]), rt_fpr=fit(p[p.fb == 0], ["loglen", "nov10", "logctx", "d2t", "qa"]), fb_fpr=fit(p[p.fb == 1], ["loglen", "nov10", "logctx"]),
    gap_crude=fit(u[u.task == "Summary"], ["fb"]), gap_adj=fit(u[u.task == "Summary"], ["fb", "loglen", "nov10", "cov10", "conflict", "typed", "logctx"], ["fb"]))

# ------------------------------------------------------------ comment 4: evidence split over chunks
CH = dict(minicheck_flan_t5=lambda x: V_.split_into_chunks(x, 500, V_.word_count), factcg=lambda x: V_.split_into_chunks(x, 550, V_.word_token_count, joiner="\n"), alignscore_large=V_.alignscore_chunks)
CH = {k: lru_cache(None)(f) for k, f in CH.items()}
def parts(t, ps):
    a = terms(t)
    if not a: return 1., 1.
    cs = [a & ct(x) for x in ps]; return max(map(len, cs)) / len(a), len(set().union(*cs)) / len(a)
R = RES["split"] = {"share_multi": {k: {e: r3(np.mean([len(f(x)) > 1 for x in sub(c, e).context]))[0] for e in SETS} for k, f in CH.items()}}
d = c[c.eval_set.isin(["ragtruth_test", "faithbench", "halu_eval"]) & ~c.y & (c.task != "Data2txt")].reset_index(drop=True)
for k, f in CH.items():
    q = np.array([len(f(x)) > 1 for x in d.context]); g = d[q].reset_index(drop=True); cp = np.array([parts(t, f(x)) for t, x in zip(g.sentence, g.context)]); dp = cp[:, 1] > cp[:, 0]; W = W_for(g.cl); o = R[k] = dict(n=[int(dp.sum()), int((~dp).sum())]); base = None
    for v in [k, "bespoke_minicheck_q4", "deberta_long_nli", "modernbert_large_zeroshot", "lettucedetect_large"]:
        x = g["flag_" + v].values.astype(float); b = rate(x[dp], W[:, dp]) - rate(x[~dp], W[:, ~dp]); a = x[dp].mean() - x[~dp].mean(); base = base or (a, b) if base is None else base
        X = sm.add_constant(pd.DataFrame(dict(split=dp * 1., unc=1 - cp[:, 1], len=np.log2(g.len), fb=(g.eval_set == "faithbench") * 1., he=(g.eval_set == "halu_eval") * 1.)))
        m = sm.GLM(x, X, family=sm.families.Binomial()).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(g.cl)[0]})
        o[v] = dict(split=r3(x[dp].mean())[0], single=r3(x[~dp].mean())[0], diff=r3([a, *ci(b)]), did=r3([base[0] - a, *ci(base[1] - b)]), aOR=r3([np.exp(m.params["split"]), *np.exp(m.conf_int().loc["split"])]))

# ------------------------------------------------------------ comment 5: weights and fixed FPR
PI = {e: float(SETS[e].uns.mean()) for e in SETS}; RES["pi"] = PI
def tpr_at(x, y, a):
    o = np.argsort(-x, kind="stable"); z = x[o]; tp = np.cumsum(y[o]) / y.sum(); fp = np.cumsum(~y[o]) / (~y).sum(); l = np.r_[z[1:] != z[:-1], True]; q = l & (fp <= a + 1e-12)
    return (float(tp[q].max()), float(z[q].min())) if q.any() else (0., np.inf)
def draws(cl, n=1000, seed=17):
    u, inv = np.unique(np.asarray(cl, str), return_inverse=True); ix = [np.flatnonzero(inv == i) for i in range(len(u))]; g = np.random.default_rng(seed)
    return [np.concatenate([ix[j] for j in g.integers(0, len(u), len(u))]) for _ in range(n)]
R = RES["fixed_fpr"] = {}; rt = sub(c, "ragtruth_test")
for e in ("ragtruth_test", "halu_eval_single", "faithbench"):
    d = sub(c, e); y = d.y.values; B = draws(d.cl); R[e] = {}
    for v in VS:
        x = d["score_" + v].values; R[e][v] = {str(a): r3([tpr_at(x, y, a)[0], *ci([tpr_at(x[i], y[i], a)[0] for i in B])]) for a in (.01, .05, .1, .2)}
        th = tpr_at(rt["score_" + v].values, rt.y.values, .05)[1]; R[e][v]["transfer5"] = r3([(x >= th)[~y].mean(), (x >= th)[y].mean()])
WG = [.1, .2, .3, .4, .5, .6, .7, .8, .9]; O = {e: sub(c, e) for e in ("halu_eval_single", "faithbench")}; uq = np.unique(rt.cl); y = rt.y.values; sp = [rt.cl.isin(set(np.random.default_rng(1000 + r).permutation(uq)[:len(uq) // 2])).values for r in range(25)]
R = RES["weights"] = {v: {} for v in FAIR}
for v in FAIR:
    x = rt["score_" + v].values; acc = {w: [] for w in WG}; oth = {w: {e: [] for e in O} for w in WG}
    for g in sp:
        fl = {w: np.zeros(len(x), bool) for w in WG}
        for tr, te in ((g, ~g), (~g, g)):
            u = np.unique(x[tr]); cs = np.r_[-np.inf, (u[1:] + u[:-1]) / 2, np.inf]   # every distinct score boundary, plus flag-all and flag-none, as in r2_thresholds.py
            tp = 1 - np.searchsorted(np.sort(x[tr & y]), cs, "right") / (tr & y).sum(); tn = np.searchsorted(np.sort(x[tr & ~y]), cs, "right") / (tr & ~y).sum()   # flag if score > cut
            for w in WG:
                th = cs[int(np.argmax(w * tp + (1 - w) * tn))]; fl[w][te] = x[te] > th
                for e, o in O.items(): f = o["score_" + v].values > th; oth[w][e].append((f[o.y].mean(), f[~o.y].mean()))
        for w in WG: acc[w].append((fl[w][y].mean(), fl[w][~y].mean()))
    for w in WG: R[v][str(w)] = dict(ragtruth_test=r3(np.mean(acc[w], 0)), **{e: r3(np.mean(oth[w][e], 0)) for e in O})
pi = PI["ragtruth_test"]; prec = lambda t, f, p=pi: p * t / (p * t + (1 - p) * f)
RES["weight_summary"] = {}
def rank_of(v, e, w): z = {k: w * R[k][str(w)][e][0] + (1 - w) * (1 - R[k][str(w)][e][1]) for k in FAIR}; return 1 + sum(z[k] > z[v] for k in FAIR)   # rank by the weighted criterion, with the RAGTruth threshold
for w in WG:
    m = np.median([R[v][str(w)]["ragtruth_test"] for v in FAIR], 0); b = R["bespoke_minicheck_q4"][str(w)]["ragtruth_test"]; ob = {v: w * R[v][str(w)]["ragtruth_test"][0] + (1 - w) * (1 - R[v][str(w)]["ragtruth_test"][1]) for v in FAIR}
    RES["weight_summary"][str(w)] = dict(cost_ratio=r3(w / (1 - w) * (1 - pi) / pi)[0], median=r3([*m, prec(*m)]), bespoke=r3([*b, prec(*b)]), top3=sorted(ob, key=lambda k: -ob[k])[:3], bespoke_rank={e: rank_of("bespoke_minicheck_q4", e, w) for e in ("ragtruth_test", *O)}, **{e: r3(np.median([R[v][str(w)][e] for v in FAIR], 0)) for e in O})

# ------------------------------------------------------------ comment 6: tagger
# This script checks the tagger of the published runs, so it keeps that version of the MULTI_PASSAGE rule: it starts
# from the best single passage and reads the passages from text markers. r2_tagger.py checks the corrected rule.
PM = re.compile(r"(?im)(?:^|\n)\s*passage\s*\d+\s*:")
def published_multi_passage(t, x):
    b = list(PM.finditer(x)); a = terms(t)
    if len(b) < 2 or len(a) < 4: return False
    c_ = sorted((a & terms(x[m.end():(b[i + 1].start() if i + 1 < len(b) else len(x))]) for i, m in enumerate(b)), key=len, reverse=True)
    return len(c_[0]) / len(a) <= 0.6 and len(c_[0] | c_[1]) / len(a) >= 0.8 and len(c_[1] - c_[0]) >= 2
NUM, ENT = T._numbers, T._unseen_entities; RL = ["NUMERIC", "ENTITY", "NEGATION", "MULTI"]
def fire(t, x): t = T._LEADING_MARKER.sub("", t); return bool(NUM(t, T._CLAIM_NUMBER_WORD) - NUM(x)), bool(ENT(t, x)), bool(T._negation_conflict(t, x)), bool(published_multi_passage(t, x))
Q = P[P.set.isin(["ragtruth_test", "faithbench"])].reset_index(drop=True); Q[RL] = np.array([fire(t, x) for t, x in zip(Q.sentence, Q.ctx)])
def inside(q, rule):
    hit = lambda m: any(m.start() < e and m.end() > s_ for s_, e in q.spans); t = T._LEADING_MARKER.sub("", q.sentence)
    if rule == "NUMERIC":
        bad = NUM(t, T._CLAIM_NUMBER_WORD) - NUM(q.ctx); ms = [m for rx in (T._NUMBER, T._CLAIM_NUMBER_WORD) for m in rx.finditer(q.sentence) if NUM(m.group(0), T._CLAIM_NUMBER_WORD) & bad]
    else: ms = [m for b in ENT(t, q.ctx) for m in re.finditer(re.escape(b), q.sentence)]
    return any(map(hit, ms)) if ms else None
wil = lambda k, n: r3([k / n, *proportion_confint(k, n, method="wilson")]); first = lambda M, o: np.array([next((r for r in o if a[RL.index(r)]), "UNRESOLVED") for a in M])
R = RES["tagger"] = {}
for e, d in Q.groupby("set"):
    u, p = d[d.uns], d[~d.uns]; M = u[RL].values; fin = first(M, RL); o = R[e] = dict(n=[len(u), len(p)], multi_match=int((M.sum(1) > 1).sum()), typed=r3((M.sum(1) > 0).mean())[0], max_change=r3(max((first(M, o_) != fin).mean() for o_ in itertools.permutations(RL)))[0])
    for r in RL: o[r] = dict(uns=[int(u[r].sum()), *wil(u[r].sum(), len(u))], sup=[int(p[r].sum()), *wil(p[r].sum(), len(p))])
    for r in RL[:2]: z = [x for x in (inside(q, r) for q in u[u[r]].itertuples()) if x is not None]; o[r]["in_span"] = [int(sum(z)), len(z), *wil(sum(z), len(z))]
    rel = c[(c.eval_set == e) & c.y].set_index("example_id").error_type; o["agrees_with_release"] = bool((rel.values == pd.Series(fin, u.example_id).reindex(rel.index).values).all())
def neg(t, x, th):
    t = T._LEADING_MARKER.sub("", t); a = terms(t); bt = frozenset(); bn = None
    if len(a) < 3: return False
    for ut, ng in T._evidence_units(x):
        if len(a & ut) > len(a & bt): bt, bn = ut, ng
    sh = len(a & bt)
    if sh < 2 or sh / len(a) < th: return False
    cn = bool(T._NEGATION.search(t)); return bool(T._negated_terms(t) & bt) if cn and bn is None else bool(bn & a) if (not cn and bn is not None) else False
ps_ = lru_cache(None)(lambda x: [x[m.end():n] for m, n in zip(PM.finditer(x), [q.start() for q in PM.finditer(x)][1:] + [len(x)])])
def mpr(t, x, lo, hi):
    a = terms(t); ps = ps_(x)
    if len(ps) < 2 or len(a) < 4: return False
    cs = sorted([a & ct(q) for q in ps], key=len, reverse=True); return len(cs[0]) / len(a) <= lo and len(cs[0] | cs[1]) / len(a) >= hi and len(cs[1] - cs[0]) >= 2
d = Q[Q.set == "ragtruth_test"]; qa = d[d.task == "QA"]; cnt = lambda z, g: [int(z[g.uns.values].sum()), int(z[~g.uns.values].sum())]
R["negation_sweep"] = {str(t): cnt(np.array([neg(a, b, t) for a, b in zip(d.sentence, d.ctx)]), d) for t in (.3, .4, .5, .6, .7)}
R["multi_sweep"] = {f"{lo}/{hi}": cnt(np.array([mpr(a, b, lo, hi) for a, b in zip(qa.sentence, qa.ctx)]), qa) for lo, hi in ((.5, .8), (.6, .8), (.6, .7), (.7, .7), (.8, .8), (.9, .9))}; R["qa_n"] = [int(qa.uns.sum()), int((~qa.uns).sum())]

# ------------------------------------------------------------ comment 7: unresolved
R = RES["unresolved"] = {}; FL = ["flag_" + v for v in FAIR]; c["nf"] = c[FL].sum(axis=1); med = lambda g: r3(np.median(g[FL].mean()))[0] if len(g) else None
for e in SETS:
    d = sub(c, e); d = d[d.y].reset_index(drop=True); U = (d.error_type == "UNRESOLVED").values; o = R[e] = {}; W = W_for(d.cl)
    for k, m in (("unresolved", U), ("typed", ~U)):
        g = d[m]; o[k] = dict(n=len(g), len=float(g.len.median()), nov=r3(g.nov.median())[0], ctx=float(g.cw.median()), recall=est(lambda q, v, w: rate(q["flag_" + v], w), d, W, m), none=r3([(g.nf == 0).mean(), *ci(rate((g.nf == 0), W[:, m]))]), all9=r3((g.nf == 9).mean())[0], split=r3(g.nf.between(3, 6).mean())[0])
        if e in ("ragtruth_test", "faithbench"):
            cf, bs = g.types.str.contains("Conflict|Intrinsic"), g.types.str.contains("Baseless|Extrinsic"); o[k].update(conflict_only=[int((cf & ~bs).sum()), med(g[cf & ~bs])], baseless_only=[int((bs & ~cf).sum()), med(g[bs & ~cf])], both=[int((cf & bs).sum()), med(g[cf & bs])], untyped=int((~cf & ~bs).sum()), subtle=r3(g.types.str.contains("Subtle").mean())[0], entire=r3((g["cov"] > .9999).mean())[0])
    lo = U & (d.nov <= .25).values; hi = U & (d.nov > .25).values; b = np.median([rate(d["flag_" + v].values[lo], W[:, lo]) - rate(d["flag_" + v].values[hi], W[:, hi]) for v in FAIR], 0); o["novelty"] = dict(low=[int(lo.sum()), med(d[lo])], high=[int(hi.sum()), med(d[hi])], diff_ci=r3(ci(b)))
    o["by_task"] = {t: [len(g), med(g), r3((g.nf == 0).mean())[0]] for t, g in d[U].groupby("task")}; o["supported_split"] = r3(c[(c.eval_set == e) & ~c.y].nf.between(3, 6).mean())[0]
g = sub(c, "ragtruth_test"); g = g[g.y & (g.error_type == "UNRESOLVED")]; dn = g.due_null.astype(bool); R["due_null"] = dict(n=int(dn.sum()), of=len(g), share_d2t=r3(dn[g.task == "Data2txt"].mean())[0], recall=[med(g[dn]), med(g[~dn & (g.task == "Data2txt")])])
g = g[g.task == "QA"]; bu = np.array([parts(t, ps_(x))[1] for t, x in zip(g.sentence, g.context)]); R["qa_coverage"] = dict(low=[int((bu < .5).sum()), med(g[bu < .5])], high=[int((bu >= .5).sum()), med(g[bu >= .5])])

# ------------------------------------------------------------ comment 8: evidence that is silent on a true claim
d = sub(c, "ragtruth_test"); im = (d.implicit.astype(bool) & ~d.y).values; ot = ~d.y.values & ~im; W = W_for(d.cl)
RES["implicit"] = dict(test=[int(SETS["ragtruth_test"].implicit.sum()), int((~SETS["ragtruth_test"].uns).sum())], train=int(P[P.set == "ragtruth_train"].implicit.sum()), scored=int(im.sum()), fpr_implicit=med(d[im]), fpr_other=med(d[ot]), diff_ci=r3(ci(np.median([rate(d["flag_" + v].values[im], W[:, im]) - rate(d["flag_" + v].values[ot], W[:, ot]) for v in FAIR], 0))))

# ------------------------------------------------------------ headline comparisons with passage-level intervals
R = RES["clustered"] = {}
for e in ("ragtruth_test", "halu_eval_single", "faithbench"):
    d = sub(c, e); W = W_for(d.cl); a = {v: (auc(d["score_" + v], d.y)[0], auc(d["score_" + v], d.y, W)) for v in VS}; a["lexical"] = (auc(d.nov, d.y)[0], auc(d.nov, d.y, W)); best = max(FAIR, key=lambda v: a[v][0])
    R[e] = dict(passages=int(d.cl.nunique()), best=best, auc={v: r3([a[v][0], *ci(a[v][1])]) for v in a}, best_minus={v: r3([a[best][0] - a[v][0], *ci(a[best][1] - a[v][1])]) for v in a if v != best})
def m25(e, W=None): d = sub(s, e); return np.mean([auc(d["score_" + v], d.y, W) for v in F25], 0)
bs = {e: m25(e, W_for(sub(s, e).cl, 17 + i)) for i, e in enumerate(SETS)}
R["mean25"] = {e: r3([m25(e)[0], *ci(bs[e])]) for e in SETS}; R["drop25"] = {e: r3([m25("ragtruth_test")[0] - m25(e)[0], *ci(bs["ragtruth_test"] - bs[e])]) for e in list(SETS)[1:]}
# covariates that the aggregation analysis needs
m = c[["example_id", "eval_set", "cl", "y", "len", "nov"]].copy()
for k, f in {**CH, "deberta_base_nli": None}.items():
    if f: cp = [parts(t, f(x)) for t, x in zip(c.sentence, c.context)]; m["split_" + k] = [u_ > o_ for o_, u_ in cp]
m.to_csv(OUT + "/sentences.csv", index=False)
json.dump(RES, open(OUT + "/results.json", "w"), indent=1); P[P.implicit & (P.set == "ragtruth_test")][["example_id", "sentence", "ctx", "task"]].to_csv(OUT + "/implicit_test.csv", index=False)
print("done")
