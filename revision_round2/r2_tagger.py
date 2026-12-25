"""Error rules: corrected passage-pair rule, rule order, lexical novelty as a continuous variable."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
exec(open(HERE + "/common.py", encoding="utf-8").read())
import scipy.stats as st_
R = {}; NB = 2000
pk = types.ModuleType("rw"); pk.__path__ = [REPO + "/src/ragverifier"]; sys.modules["rw"] = pk; sys.modules["rw.llm"] = llm
ds_ = types.ModuleType("datasets"); ds_.load_dataset = None; sys.modules.setdefault("datasets", ds_)  # only the loader uses it
T2 = importlib.import_module("rw.taxonomy"); D2 = importlib.import_module("rw.data")
PASS = {k: D2._passage_list(v["source_info"]) for k, v in src.items()}
# The rule of the published runs, kept here for comparison: it starts from the best single passage, looks for one
# partner and finds the passages by their text markers.
PM_ = re.compile(r"(?im)(?:^|\n)\s*passage\s*\d+\s*:")
def published_multi_passage(t, x):
    b = list(PM_.finditer(x)); a = T2._content_terms(t)
    if len(b) < 2 or len(a) < 4: return False
    c_ = sorted((a & T2._content_terms(x[m.end():(b[i + 1].start() if i + 1 < len(b) else len(x))]) for i, m in enumerate(b)), key=len, reverse=True)
    return len(c_[0]) / len(a) <= 0.6 and len(c_[0] | c_[1]) / len(a) >= 0.8 and len(c_[1] - c_[0]) >= 2
def fires(sen, ctx, cl, rag):
    q = T2._LEADING_MARKER.sub("", sen); pl = PASS[cl] if rag else (ctx,)  # HaluEval and FaithBench give one evidence text
    si, pa, ad = T2.best_passage_pair(q, pl); nt = len(T2._content_terms(q))
    o = dict(NUMERIC=bool(T2._numbers(q, T2._CLAIM_NUMBER_WORD) - T2._numbers(ctx)), ENTITY=bool(T2._unseen_entities(q, ctx)), NEGATION=T2._negation_conflict(q, ctx),
             MULTI_PASSAGE=T2._has_multi_passage_evidence(q, pl), M_OLD=published_multi_passage(q, ctx), npass=len(pl), single=si, pair=pa, added=ad, nt=nt)
    o["old"] = next((k for k in ("NUMERIC", "ENTITY", "NEGATION") if o[k]), "MULTI_PASSAGE" if o["M_OLD"] else "UNRESOLVED")
    return o
cache_ = {}
def add(d, rag):
    o = []
    for e, a, b, k in zip(d.example_id, d.sentence, d.ctx if "ctx" in d else d.context, d.cl):
        if e not in cache_: cache_[e] = fires(a, b, k, rag)
        o.append(cache_[e])
    return pd.concat([d.reset_index(drop=True), pd.DataFrame(o)], axis=1)
TY = ["NUMERIC", "ENTITY", "NEGATION", "MULTI_PASSAGE"]
def tag(d, order): 
    r = np.full(len(d), "UNRESOLVED", object)
    for t in order[::-1]: r[d[t].values.astype(bool)] = t
    return r
FL = {}
for run, d0, F in (("expanded", c, FAIR9), ("screening", s, FAIR25)):
    for e in SETS4:
        d = add(sub(d0, e), e.startswith("rag")); d["tag"] = tag(d, TY); FL[run, e] = d; u = d[d.y]
        o = R[f"{run}/{e}"] = dict(n=len(u), docs=int(u.doc.nunique()), tag=u.tag.value_counts().to_dict(), old=u.old.value_counts().to_dict(), changed=int((u.tag != u.old).sum()), fire={t: int(u[t].sum()) for t in TY}, multi_any=int((u[TY].sum(axis=1) > 1).sum()), unres=r3(prop := (u.tag == "UNRESOLVED").mean())[0])
        W = weights(u.doc, NB, 61); z = (u.tag == "UNRESOLVED").values; o["unres_ci"] = r3(ci((W * z).sum(1) / W.sum(1)))
        H = np.stack([u["flag_" + v].values.astype(bool) for v in F]); mr = lambda m: float(np.median(H[:, m].mean(1))) if m.sum() else None
        o["recall"] = {t: [int((u.tag == t).sum()), mr((u.tag == t).values)] for t in TY + ["UNRESOLVED"]}
        GS = [tag(u, p) for p in itertools.permutations(TY)]; o["orders"] = {}
        for t in TY + ["UNRESOLVED"]:
            rc = [q for q in (mr(g == t) for g in GS) if q is not None]; ns = [int((g == t).sum()) for g in GS]; o["orders"][t] = dict(n=[min(ns), max(ns)], rec=r3([min(rc), max(rc)]) if rc else None)
        print(run, e, {k: o[k] for k in ("n", "tag", "old", "changed", "fire", "multi_any", "unres", "unres_ci", "recall")}); print("   orders", o["orders"])
# corrected passage rule on every sentence with two or more passages
A = SETS["ragtruth_test"]; A = A[A.cl.map(lambda k: len(PASS[k]) > 1)]; A = add(A, True); R["multi"] = m = dict(n=[int(A.uns.sum()), int((~A.uns).sum())], docs=int(A.cl.nunique()), npass=A.npass.value_counts().to_dict())
for nm, f in (("old", A.M_OLD), ("new", A.MULTI_PASSAGE)): m[nm] = [int((f & A.uns).sum()), int((f & ~A.uns).sum())]
m["grid"] = {f"{a}/{b}": [int((g & A.uns).sum()), int((g & ~A.uns).sum())] for a, b in ((.6, .8), (.7, .8), (.6, .7), (.7, .7), (.8, .8), (.5, .6)) for g in [(A.nt >= 4) & (A.single <= a) & (A["pair"] >= b) & (A.added >= 2)]}
m["cover"] = {k: r3([g.single.median(), g["pair"].median(), (g.single > .6).mean(), (g["pair"] < .8).mean()]) for k, g in (("unsupported", A[A.uns & (A.nt >= 4)]), ("supported", A[~A.uns & (A.nt >= 4)]))}
m["samples"] = {k: int(((d.npass > 1) & d.y).sum()) for (r_, k), d in FL.items() if r_ == "expanded"}
print("MULTI", m); print(A[A.MULTI_PASSAGE][["example_id", "uns", "sentence", "single", "pair", "NUMERIC", "ENTITY", "NEGATION"]].to_string()[:3500])
# novelty: binned differences with document intervals, then one model with novelty continuous
def irls(X, y, w, it=25):
    b = np.zeros(X.shape[1])
    for _k in range(it):
        p = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30))); g = X.T @ (w * (y - p)) - 1e-4 * b; h = (X * (w * p * (1 - p))[:, None]).T @ X + 1e-4 * np.eye(len(b)); dlt = np.linalg.solve(h, g); b = b + dlt
        if np.abs(dlt).max() < 1e-6: break
    return b
R["novelty"] = {}
for e in SETS4:
    u = FL["expanded", e]; u = u[u.y]; ty = (u.tag != "UNRESOLVED").values; nov = u.nov.values; H = np.stack([u["flag_" + v].values.astype(bool) for v in FAIR9]).astype(np.float32); W = weights(u.doc, NB, 67); o = R["novelty"][e] = {}
    mean_ = lambda m, w: (w[:, m] @ H[:, m].T) / np.maximum(w[:, m].sum(1), 1e-9)[:, None]
    for nm, m in (("all", np.ones(len(u), bool)), ("0", nov == 0), ("0-25", (nov > 0) & (nov <= .25)), ("25-50", (nov > .25) & (nov <= .5)), (">50", nov > .5)):
        a, b = m & ty, m & ~ty
        if min(a.sum(), b.sum()) < 1: o[nm] = dict(n=[int(a.sum()), int(b.sum())]); continue
        one = np.ones((1, len(u)), np.float32); q = (np.median(mean_(a, one), 1) - np.median(mean_(b, one), 1))[0]; mm = (mean_(a, one).mean(1) - mean_(b, one).mean(1))[0]
        ok = (W[:, a].sum(1) > 0) & (W[:, b].sum(1) > 0); bm = (mean_(a, W).mean(1) - mean_(b, W).mean(1))[ok]
        o[nm] = dict(n=[int(a.sum()), int(b.sum())], docs=[int(u.doc[a].nunique()), int(u.doc[b].nunique())], median=[r3(np.median(mean_(x, one), 1))[0] for x in (a, b)], mean=[r3(mean_(x, one).mean())[0] for x in (a, b)], diff=r3([mm, *ci(bm)]))
    # logistic model: detected ~ rule-typed + novelty + novelty^2 + log length + task + verifier
    tk = pd.get_dummies(u.task).iloc[:, 1:].values.astype(float); L = np.log(u.len.values); L = (L - L.mean()) / L.std(); nz = (nov - nov.mean()) / nov.std(); base = np.c_[ty.astype(float), nz, nz ** 2, L, tk]; k = len(FAIR9)
    X = np.concatenate([np.c_[base, np.eye(k)[np.full(len(u), i)]] for i in range(k)]); Y = np.concatenate([H[i] for i in range(k)])
    def eff(w):
        w9 = np.tile(w, k); b = irls(X, Y, w9); X1, X0 = X.copy(), X.copy(); X1[:, 0] = 1; X0[:, 0] = 0; sg = lambda q: 1 / (1 + np.exp(-(q @ b))); 
        Xh, Xl = X.copy(), X.copy(); qh, ql = [(np.quantile(nov, t) - nov.mean()) / nov.std() for t in (.75, .25)]; Xh[:, 1], Xh[:, 2], Xl[:, 1], Xl[:, 2] = qh, qh ** 2, ql, ql ** 2
        return [b[0], np.average(sg(X1) - sg(X0), weights=w9), np.average(sg(Xh) - sg(Xl), weights=w9)]
    pt = eff(np.ones(len(u))); B = np.array([eff(w.astype(float)) for w in W[:500]]); o["model"] = dict(logodds=r3([pt[0], *ci(B[:, 0])]), ame_typed=r3([pt[1], *ci(B[:, 1])]), p=float(2 * st_.norm.sf(abs(pt[0]) / B[:, 0].std())), ame_novelty_iqr=r3([pt[2], *ci(B[:, 2])]), iqr=r3(np.quantile(nov, [.25, .75])))
    print(e, o)
# number of clusters per sample
def ids(d, e):
    q = d.example_id.str.rsplit(":", n=1).str[0]; return dict(sentences=[int(d.y.sum()), int((~d.y).sum())], outputs=int(q.nunique()), docs=int(d.doc.nunique()), contexts=int(d.context.nunique()), max_per_doc=int(d.doc.value_counts().max()), mean_per_doc=r3(len(d) / d.doc.nunique())[0])
R["clusters"] = {f"{r_}/{e}": ids(sub(d0, e), e) for r_, d0 in (("screening", s), ("expanded", c)) for e in SETS4}
for k, v in R["clusters"].items(): print(k, v)
# same panels in both runs: mean AUROC loss from RAGTruth
R["panel"] = {}
P8 = [v for v in FAIR9]
for r_, d0 in (("screening", s), ("expanded", c)):
    for pn, F in (("25", FAIR25), ("9", FAIR9)):
        if pn == "25" and r_ == "expanded": continue
        z = {}
        for i, e in enumerate(SETS4): d = sub(d0, e); w = weights(d.doc, 4000, 71 + i); z[e] = (np.mean([auc(d["score_" + v], d.y)[0] for v in F]), np.mean([auc(d["score_" + v], d.y, w) for v in F], 0))
        R["panel"][f"{r_}/{pn}"] = {e: dict(mean=r3([z[e][0], *ci(z[e][1])]), loss=r3([z["ragtruth_test"][0] - z[e][0], *ci(z["ragtruth_test"][1] - z[e][1])])) for e in SETS4}; print(r_, pn, R["panel"][f"{r_}/{pn}"])
nw = c[~c.example_id.isin(set(s.example_id))]; z = {}
for i, e in enumerate(["ragtruth_test", "halu_eval_single", "faithbench"]): d = sub(nw, e); w = weights(d.doc, 4000, 81 + i); z[e] = (np.mean([auc(d["score_" + v], d.y)[0] for v in FAIR9]), np.mean([auc(d["score_" + v], d.y, w) for v in FAIR9], 0), len(d))
R["panel"]["additional sentences/9"] = {e: dict(n=z[e][2], mean=r3([z[e][0], *ci(z[e][1])]), loss=r3([z["ragtruth_test"][0] - z[e][0], *ci(z["ragtruth_test"][1] - z[e][1])])) for e in z}; print(R["panel"]["additional sentences/9"])
dump(R, "r2_tagger.json"); pd.concat([d.assign(run=k[0])[["run", "eval_set", "example_id", "y", "tag", "old", "npass"]] for k, d in FL.items()]).to_csv(OUT + "/tags.csv", index=False)
