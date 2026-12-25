"""Write the LaTeX table bodies from results.json (and aggregation.json, when present).
Usage: python make_tables.py RESULTS.json AGG.json OUT.json [SPLIT.json]"""
import json, os, sys
r = json.load(open(sys.argv[1])); T = {}
SETS = [("ragtruth_test", "RAGTruth test"), ("halu_eval", "HaluEval (output labels)"), ("halu_eval_single", "HaluEval (exact labels)"), ("faithbench", "FaithBench")]
NAME = {"bespoke_minicheck_q4": "Bespoke-MiniCheck-7B (Q4)", "lettucedetect_large": r"LettuceDetect-large\dg", "factcg": "FactCG-DeBERTa", "minicheck_flan_t5": "MiniCheck-Flan-T5", "minicheck_deberta": "MiniCheck-DeBERTa", "alignscore_large": "AlignScore-large", "hhem": "HHEM-2.1-Open", "modernbert_large_zeroshot": "ModernBERT-large zero-shot v2", "deberta_large_zeroshot": "DeBERTa-large zero-shot v2", "deberta_long_nli": "DeBERTa-base long NLI"}
f2 = lambda x: f"{x:.2f}"; f3 = lambda x: f"{x:.3f}"; pc = lambda x: f"{100*x:.1f}\\%"
ci = lambda t, f=f2: f"{f(t[0])} [{f(t[1])}, {f(t[2])}]"
num = lambda n: f"{n:,}" if n >= 10000 else str(n)
rev = lambda *c: " & ".join(r"\rev{" + str(x) + "}" for x in c) + r" \\"
def body(rows): return "\n".join(x if x == r"\midrule" else rev(*x) for x in rows)
def groups(gs): 
    out = []
    for i, g in enumerate(gs): out += ([r"\midrule"] if i else []) + g
    return body(out)
TASKS = {"Data2txt": "Data-to-text", "QA": "Question answering", "Summary": "Summarisation", "Dialogue": "Dialogue"}
P = []
for s, nm in SETS:
    ts = [t for t in r["data"][s] if t != "all"]; g = []
    for i, t in enumerate(ts):
        d = r["data"][s][t]; m = r["by_task"][s].get(t)
        g.append([nm if not i else "", TASKS[t], num(d["n"]), pc(d["rate"]), f"{d['ctx'][0]:.0f}", f"{d['len'][0]:.0f} / {d['len'][1]:.0f}", f"{f2(d['nov'][0])} / {f2(d['nov'][1])}", f3(d["len_auc"]), ci(m["mean25"], f3) if m and d["n"] > 100 else "--"])
    P.append(g)
T["PROFILE"] = groups(P)
G = []
for s, nm in SETS:
    g = []
    for i, b in enumerate(["1-10", "11-20", "21-30", ">30"]):
        a, d = r["length"][s]["freq"][b], r["length"][s]["det"][b]; ok = min(d["n"]) >= 10
        g.append([nm if not i else "", b.replace("-", "--").replace(">30", "$>$30"), num(a["n"]), " ".join([pc(a["rate"][0]), f"[{100*a['rate'][1]:.1f}, {100*a['rate'][2]:.1f}]"]), f"{d['n'][0]} + {d['n'][1]}", *[ci(d[k], f3 if k == "auc" else f2) if ok else "--" for k in ("auc", "recall", "fpr")]])
    G.append(g)
T["LENGTH"] = groups(G)
W = []
for w in [f"{i/10:.1f}" for i in range(1, 10)]:
    d = r["weight_summary"][w]; W.append([w, f"{d['cost_ratio']:.1f}", *map(f2, d["median"]), *map(f2, d["bespoke"]), *map(f2, d["halu_eval_single"]), *map(f2, d["faithbench"])])
T["WEIGHTS"] = body(W)
F = r["fixed_fpr"]; order = sorted(F["ragtruth_test"], key=lambda v: -F["ragtruth_test"][v]["0.05"][0])
T["FPR"] = body([[NAME[v], *[ci(F[s][v]["0.05"]) for s in ("ragtruth_test", "halu_eval_single", "faithbench")], f3(F["halu_eval_single"][v]["transfer5"][0]), f3(F["faithbench"][v]["transfer5"][0])] for v in order])
RT, FB = r["tagger"]["ragtruth_test"], r["tagger"]["faithbench"]; rows = []
_c = os.path.join(os.path.dirname(os.path.abspath(sys.argv[1])), "r2_tagger.json")   # corrected MULTI_PASSAGE rule, from r2_tagger.py
if os.path.exists(_c):
    m = json.load(open(_c))["multi"]["new"][1]; RT["MULTI"]["sup"] = [m, m / (r["data"]["ragtruth_test"]["all"]["n"] - 1454)]
for k, nm in (("NUMERIC", "NUMERIC"), ("ENTITY", "ENTITY"), ("NEGATION", "NEGATION"), ("MULTI", r"MULTI\_PASSAGE")):
    c = [nm]
    for t in (RT, FB):
        x = t[k]
        if k == "MULTI" and t is FB: c += ["--"] * 3; continue
        c += [f"{x['uns'][0]} ({pc(x['uns'][1])})", f"{x['sup'][0]} ({pc(x['sup'][1])})"]
        c.append(f"{x['in_span'][0]}/{x['in_span'][1]} = {100*x['in_span'][2]:.0f}\\% [{100*x['in_span'][3]:.0f}, {100*x['in_span'][4]:.0f}]" if "in_span" in x else "--")
    rows.append(c)
T["TAGGER"] = body(rows)
U = r["unresolved"]; cols = [(s, t) for s, _ in SETS for t in ("typed", "unresolved")]
def line(lbl, fn): return [lbl, *[fn(U[s][t]) for s, t in cols]]
has = lambda k, f: (lambda d: f(d) if k in d else "--")
nshare = lambda k: has(k, lambda d: f"{100*d[k][0]/d['n']:.0f}\\%")
T["UNRES"] = body([line("Sentences", lambda d: d["n"]), line("Median words", lambda d: f"{d['len']:.0f}"), line("Median lexical novelty", lambda d: f2(d["nov"])),
    line(r"Contradicts evidence only", nshare("conflict_only")), line("Adds information only", nshare("baseless_only")), line("Entirely hallucinated", has("entire", lambda d: f"{100*d['entire']:.0f}\\%")),
    line("Median recall", lambda d: f2(d["recall"][0])), line(r"\quad 95\% interval", lambda d: f"{f2(d['recall'][1])}--{f2(d['recall'][2])}"),
    line("Missed by all nine", lambda d: pc(d["none"][0])), line("Caught by all nine", lambda d: pc(d["all9"])), line("Disputed (3--6 of 9)", lambda d: pc(d["split"]))])
if os.path.exists(sys.argv[2]):
    a = json.load(open(sys.argv[2])); keys = [k for k in ("factcg", "minicheck_flan_t5", "deberta_base_nli") if k in a]
    lab = [("max", r"Maximum (Equation~(\ref{eq:chunk}))"), ("mean", "Mean"), ("noisy_or", "Noisy-or"), ("joint2", "Best two chunks jointly"), ("max_or_joint", r"Maximum or joint (Equation~(\ref{eq:joint}))"), ("whole", "All chunks as one input"), ("conflict_0.25", r"Conflict-aware, $\lambda = 0.25$"), ("conflict_0.5", r"Conflict-aware, $\lambda = 0.5$"), ("conflict_1.0", r"Conflict-aware, $\lambda = 1$")]
    R = []
    for k, nm in lab:
        c = [nm]
        for v in keys:
            t = a[v]["sets"]["ALL"]; c += [f3(t["auc"][k][0]), "--" if k == "max" else f"{t['diff'][k][0]:+.3f} [{t['diff'][k][1]:+.3f}, {t['diff'][k][2]:+.3f}]".replace("-", "$-$").replace("+", "$+$")] if k in t["auc"] else ["--", "--"]
        R.append(c)
    T["AGGROWS"] = body(R)
if len(sys.argv) > 4:   # false alarms at the tuned threshold, from split_analysis.py
    q = json.load(open(sys.argv[4])); iv = lambda v: f"{f2(v[0])} [{f2(v[1])}, {f2(v[2])}]"
    T["AGGSPLIT"] = body([[nm] + [iv(q[v][g]["rate"][k]) for v in ("factcg", "minicheck_flan_t5") for g in ("split_supported", "other_supported", "unsupported")] for k, nm in lab if k in q["factcg"]["split_supported"]["rate"]])
json.dump(T, open(sys.argv[3], "w"), indent=1)
