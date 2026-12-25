"""Shared loading code for the second-round analyses: REPO DATASETS OUTDIR on the command line.

It runs the loading part of revision_analysis.py (every sentence of the three datasets, matched to the
released scores) and adds `doc`, the identity of the evidence text itself. Two HaluEval items that
use the same knowledge text are therefore one source document. All intervals resample documents.
"""
import os, sys
HERE = globals().get("HERE") or os.path.dirname(os.path.abspath(__file__))
_p = HERE + "/revision_analysis.py"
_text = open(_p, encoding="utf-8").read()
exec(_text.split("# ------------------------------------------------------------ comment 1: length")[0])
norm = lambda x: re.sub(r"\s+", " ", str(x)).strip()
_know = {}
for _t in ("qa", "dialogue", "summarization"):
    for _i, _r in enumerate(map(json.loads, open(f"{DS}/halu_eval/{_t}_data.json", encoding="utf-8"))):
        _know[f"{_t}:{_i}"] = md5(norm(_r.get("knowledge", _r.get("document", ""))))
_rag = {k: md5(norm(passages(v["source_info"]))) for k, v in src.items()}
def doc_of(e, k): return _know[k] if e.startswith("halu") else _rag[k] if e.startswith("rag") else k
P["doc"] = [doc_of(e, k) for e, k in zip(P.set, P.cl)]
for _d in (c, s):
    _d["doc"] = [doc_of(e, k) for e, k in zip(_d.eval_set, _d.cl)]
    _d["score_lexical"] = _d.nov; _d["score_length"] = _d.len.astype(float)
SETS4 = ["ragtruth_test", "halu_eval", "halu_eval_single", "faithbench"]
NAMES = dict(pd.concat([pd.read_csv(f"{REPO}/outputs/merged/{f}_verifiers.csv")[["verifier", "name"]] for f in ("screening", "confirmatory")]).values)
NAMES.update(lexical="Lexical novelty baseline", length="Length-only baseline")
PARAM = pd.read_csv(REPO + "/outputs/merged/screening_verifiers.csv").set_index("verifier").params
PARAM = {k: float(v[:-1]) * (1000 if v.endswith("B") else 1) for k, v in PARAM.items()}
TRAINED = {"lettucedetect_large", "lettucedetect_v2"}      # trained on RAGTruth: excluded from every average, rank and test
FAIR25 = F25; FAIR9 = FAIR; NB = 10000
def weights(cl, n=None, seed=17):
    n = n or NB; u, inv = np.unique(np.asarray(cl, str), return_inverse=True); g = np.random.default_rng(seed)
    p = np.stack([np.bincount(g.integers(0, len(u), len(u)), minlength=len(u)) for _ in range(n)]).astype(np.float32)
    return p[:, inv]
def bp(x):
    """Two-sided bootstrap p-value for no difference."""
    x = x[~np.isnan(x)]; return float(min(1., 2 * (min((x <= 0).sum(), (x >= 0).sum()) + 1) / (len(x) + 1)))
def holm(ps):
    o = np.argsort(ps); a = np.empty(len(ps)); r = 0
    for k, i in enumerate(o): r = max(r, min(1., (len(ps) - k) * ps[i])); a[i] = r
    return a
def dump(o, f): json.dump(o, open(f"{OUT}/{f}", "w"), indent=1, default=float)
