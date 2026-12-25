"""LaTeX tables of the revised manuscript. Usage: python tables_round2.py REPO RESULTS OUT.json"""
import sys, json, re, yaml, pandas as pd, numpy as np
REPO, RES, OUTF = sys.argv[1:4]; J = {k: json.load(open(RES + f"/r2_{k}.json")) for k in "uncertainty thresholds halueval tagger deploy final".split()}
U, H, G, D, F, TH = J["uncertainty"], J["halueval"], J["tagger"], J["deploy"], J["final"], J["thresholds"]
M = pd.read_csv(REPO + "/outputs/merged/screening_verifiers.csv").set_index("verifier")
NM = {k: v.replace(" (Llama-3.1-8B, 4-bit)", "").replace("LLM judge, P(Yes)", "Llama-3.1-8B P(Yes)").replace("LLM judge (Llama-3.1-8B, local)", "Llama-3.1-8B typed") for k, v in M.name.items()}
NM.update(lexical="Lexical novelty baseline", length="Length-only baseline")
SETS = ["ragtruth_test", "halu_eval", "halu_eval_single", "faithbench"]
SN = dict(ragtruth_test="RAGTruth test", halu_eval="HaluEval (output labels)", halu_eval_single="HaluEval (exact labels)", faithbench="FaithBench")
r = lambda s: "\\rev{" + s + "}"
def sg(x, k=3): return ("$-$" if round(x, k) < 0 else "$+$") + f"{abs(x):.{k}f}"
def neg(x, k=3): return ("$-$" if round(x, k) < 0 else "") + f"{abs(x):.{k}f}"
def civ(v, k=3, f=neg): return f"[{f(v[1], k)}, {f(v[2], k)}]"
def p_(p): return "$<$0.001" if p < .001 else f"{p:.3f}" if p < .1 else f"{min(p, 1):.2f}"
def row(*c): return " & ".join(r(str(x)) if str(x) else "" for x in c) + r" \\"
T = {}
def table(name, cap, spec, head, rows, wide=True, size="footnotesize", note="", pos="!htb"):
    w = r"\fulllength" if wide else r"\textwidth"
    a, z = (r"\begin{adjustwidth}{-\extralength}{0cm}" + "\n", "\n" + r"\end{adjustwidth}") if wide else ("", "")
    T[name] = f"\\begin{{table}}[{pos}]\n\\caption{{\\rev{{{cap}}}\\label{{tab:{name}}}}}\n{a}\\centering\n\\{size}\n\\setlength{{\\tabcolsep}}{{0pt}}\n\\begin{{tabular*}}{{{w}}}{{@{{\\extracolsep{{\\fill}}}}{spec}}}\n\\toprule\n{head}\n\\midrule\n" + "\n".join(rows) + f"\n\\bottomrule\n\\end{{tabular*}}{z}\n\\end{{table}}"
def tx(name, cap, spec, head, rows, wide=True, size="footnotesize", pos="!htb"):
    """tabularx, for tables with running text"""
    w = r"\fulllength" if wide else r"\textwidth"
    a, z = (r"\begin{adjustwidth}{-\extralength}{0cm}" + "\n", "\n" + r"\end{adjustwidth}") if wide else ("", "")
    T[name] = f"\\begin{{table}}[{pos}]\n\\caption{{\\rev{{{cap}}}\\label{{tab:{name}}}}}\n{a}\\centering\n\\{size}\n\\setlength{{\\tabcolsep}}{{4pt}}\n\\begin{{tabularx}}{{{w}}}{{@{{}}{spec}@{{}}}}\n\\toprule\n{head}\n\\midrule\n" + "\n".join(rows) + f"\n\\bottomrule\n\\end{{tabularx}}{z}\n\\end{{table}}"
L = r">{\raggedright\arraybackslash}X"
Lw = lambda q: r">{\hsize=" + str(q) + r"\hsize\raggedright\arraybackslash}X"
# ---- earlier evaluations
tx("previous", "Earlier evaluations of faithfulness metrics and hallucination detectors, as described in the cited papers, and this study. Thr.: how the decision threshold is chosen. Tests: statistical comparison of detectors. Error types: whether detection is broken down by type of error.",
   Lw(1.12) + Lw(1.12) + Lw(.72) + Lw(1.08) + Lw(1.0) + Lw(1.02) + Lw(.94), "Study & Detectors & Test sets & Label unit & Thr. & Tests & Error types \\\\", [row(*x) for x in [
    (r"FRANK~\cite{pagnoni2021frank}", "9 metrics", "2", "Summary sentence, 3 crowd annotators", "None (correlation with labels)", "Partial correlation, Williams test", "Yes, human typology"),
    (r"SummaC~\cite{laban2022summac}", "8 methods", "6", "Summary", "Per set, on validation data", "Bootstrap, Bonferroni", "No"),
    (r"AggreFact~\cite{tang2023aggrefact}", "9 metrics", "9", "Summary", "Per set and model group, or one", "Paired bootstrap, 95\\% CI", "Yes, intrinsic or extrinsic, noun phrase or predicate"),
    (r"MiniCheck / LLM-AggreFact~\cite{tang2024minicheck}", "10 specialised, 8 LLMs", "10", "Claim (sentence)", "Fixed at 0.5; tuned in an appendix", "Paired bootstrap", "No"),
    (r"FaithBench~\cite{bao2025faithbench}", "12 detectors", "1", "Human spans, pooled to the summary", "Not stated", "None", "No"),
    (r"FaithJudge~\cite{tamber2025faithjudge}", "7 fine-tuned, 6 LLMs", "4", "Response", "Not stated", "None", "No"),
    (r"TRIVIA+~\cite{chen2026trivia}", "5 detectors", "4", "Sentence, pooled to the response", "Maximum F1", "Fisher's exact test", "Contradicted or not mentioned"),
    (r"OpenHalDet~\cite{li2026openhaldet}", "16 detectors", "17", "Response, labelled by an LLM", "None (AUROC)", "None", "No"),
    ("This study", "27 configurations and 2 baselines", "4 (3 sources)", "Sentence, from human spans on RAGTruth and FaithBench", "One per verifier, on RAGTruth validation; re-estimated in each set", "Document-cluster bootstrap, Holm, multiple comparisons with the best", "Rule-based indicators and the sets' own span labels")]], size="scriptsize")
# ---- clusters
C = G["clusters"]; rows = []
for run, lab in (("screening", "Screening"), ("expanded", "Expanded")):
    for i, e in enumerate(SETS):
        q = C[f"{run}/{e}"]; rows.append(row(lab if i == 0 else "", SN[e], f"{q['sentences'][0]} + {q['sentences'][1]}", f"{q['outputs']:,}", f"{q['docs']:,}", f"{sum(q['sentences'])/q['docs']:.1f}", q["max_per_doc"]))
    if run == "screening": rows.append(r"\midrule")
table("clusters", "Independent units behind each sample. Output: one response or summary. Document: one evidence text; sentences checked against the same text form one cluster in the bootstrap. The output-label HaluEval sample was not expanded.", "llrrrrr", r"Run & Set & Sentences & Outputs & Documents & Mean per document & Largest cluster \\", rows, wide=False)
# ---- models in each analysis
tx("panels", "Which configurations enter which analysis. The two Llama-3.1-8B configurations share the same weights and are counted as two configurations but one model.", Lw(.95) + "r" + Lw(1.05), r"Analysis & $n$ & Configurations \\", [row(*x) for x in [
    (r"All scored (Table~\ref{tab:verifiers})", 27, "25 not trained on RAGTruth and 2 LettuceDetect models"),
    ("Averages, ranks, thresholds, comparisons with the best (screening)", 25, "All except the 2 LettuceDetect models; both Llama configurations"),
    ("Size correlations", 24, "As above, with Llama-3.1-8B once, read as P(Yes): 18 encoders, 6 judges"),
    ("Ensembles", 24, "The same 24"),
    ("Expanded evaluation: scored", 10, "Ten verifiers selected after the screening run"),
    ("Expanded evaluation: medians, ranks, comparisons with the best", 9, "The ten without LettuceDetect-large"),
    ("Baselines", 2, "Lexical novelty and sentence length; never ranked")]], wide=False)
# ---- expanded run
def under(run, e): return set(U[f"{run}/{e}"]["best_set"])
order = ["factcg", "bespoke_minicheck_q4", "lettucedetect_large", "deberta_long_nli", "minicheck_flan_t5", "modernbert_large_zeroshot", "deberta_large_zeroshot", "minicheck_deberta", "hhem", "alignscore_large", "lexical", "length"]
Mc = pd.read_csv(REPO + "/outputs/merged/confirmatory_verifiers.csv").set_index("verifier"); C_ = pd.read_csv(REPO + "/outputs/merged/confirmatory_all_sets.csv")
# balanced accuracy at the RAGTruth-validation threshold in the expanded evaluation (unchanged from the published run)
BA = {'FactCG-DeBERTa': ['0.798', '0.807', '0.596'], 'Bespoke-MiniCheck-7B (4-bit)': ['0.815', '0.771', '0.562'], 'LettuceDetect-large': ['0.848', '0.658', '0.596'], 'DeBERTa-base long NLI': ['0.739', '0.778', '0.556'], 'MiniCheck-Flan-T5': ['0.776', '0.746', '0.542'], 'ModernBERT-large zeroshot v2': ['0.717', '0.771', '0.547'], 'DeBERTa-v3-large zeroshot v2': ['0.730', '0.756', '0.551'], 'MiniCheck-DeBERTa': ['0.770', '0.714', '0.581'], 'HHEM-2.1-Open': ['0.726', '0.709', '0.579'], 'AlignScore-large': ['0.726', '0.756', '0.558'], 'Lexical novelty baseline': ['0.653', '0.549', '0.520']}
rows = []
E3 = ["ragtruth_test", "halu_eval_single", "faithbench"]
for v in order:
    c = [NM[v] + (r"$^\dagger$" if "lettuce" in v else "")]
    for k, e in enumerate(E3):
        a = U["expanded/" + e]["auc"][v]; bs = U["expanded/" + e]["best_set"]; x = f"{a[0]:.3f}"
        x = r"\textbf{" + x + "}" if bs and v == U["expanded/" + e]["winner"] else r"\underline{" + x + "}" if v in bs else x
        ba = BA.get(NM[v], [""] * 3)[k] or "--"
        c += [x + " {\\tiny " + f"[{a[1]:.3f}, {a[2]:.3f}]" + "}", ba]
    if v == "lexical": rows.append(r"\midrule")
    rows.append(row(*c))
table("confirm", r"Expanded evaluation: AUROC with 95\% intervals from resampling source documents, and BA at the RAGTruth-validation threshold. Samples: RAGTruth 1454 + 1500 sentences (444 documents), HaluEval (exact labels) 1000 + 1000 (1929), FaithBench 664 + 700 (75). Bold: highest among the nine verifiers not trained on RAGTruth; underlined: cannot be excluded as the best at the 95\% level (multiple comparisons with the best). $^\dagger$~Trained on RAGTruth.",
      "lcccccc", r""" & \multicolumn{2}{c}{RAGTruth test} & \multicolumn{2}{c}{HaluEval (exact)} & \multicolumn{2}{c}{FaithBench} \\
\cmidrule(lr){2-3} \cmidrule(lr){4-5} \cmidrule(lr){6-7}
Verifier & AUROC [95\% CI] & BA & AUROC [95\% CI] & BA & AUROC [95\% CI] & BA \\""", rows)
# ---- headline contrasts
hn = {"bespoke_minicheck_q4": "Bespoke-MiniCheck-7B", "factcg": "FactCG-DeBERTa", "deberta_long_nli": "DeBERTa-base long NLI", "hhem": "HHEM-2.1-Open", "lexical": "lexical baseline", "length": "length baseline"}
rows = []; last = None
for x in U["headline"]:
    rows.append(row(SN[x["set"]] if x["set"] != last else "", hn[x["a"]][0].upper() + hn[x["a"]][1:] + " $-$ " + hn[x["b"]], sg(x["diff"][0]), civ(x["diff"], f=sg), p_(x["p"]), p_(x["p_holm"]))); last = x["set"]
table("headline", "Main AUROC contrasts of the expanded evaluation. Intervals and two-sided $p$ values come from a paired bootstrap over source documents; $p_{\\mathrm{Holm}}$ is corrected over the nine contrasts. An interval that includes zero means that no difference was detected, not that the two are equivalent.", "llcccc", r"Set & Contrast & $\Delta$AUROC & 95\% CI & $p$ & $p_{\mathrm{Holm}}$ \\", rows, wide=False)
# ---- same panel
P = G["panel"]; rows = []
for k, a, b in (("screening/25", "Screening", "25"), ("screening/9", "Screening", "9"), ("expanded/9", "Expanded", "9"), ("additional sentences/9", "Additional sentences only", "9")):
    q = P[k]; f = lambda e: f"{sg(-q[e]['loss'][0])} [{sg(-q[e]['loss'][2])}, {sg(-q[e]['loss'][1])}]" if e in q else "--"
    rows.append(row(a, b, f"{q['ragtruth_test']['mean'][0]:.3f}", f("halu_eval"), f("halu_eval_single"), f("faithbench")))
table("panel", r"Mean AUROC change from RAGTruth for fixed panels of verifiers, with 95\% intervals from resampling source documents. The nine verifiers are the same in the last three rows, so these rows differ only in the sentences.", "lccccc", r"Sample & Verifiers & RAGTruth mean & HaluEval (output) & HaluEval (exact) & FaithBench \\", rows)
# ---- unseen documents
rows = []
for e in E3:
    for k, lab in (("documents", "New documents"), ("sentences", "New sentences")):
        q = U["unseen"][e][k]
        if not q["docs"]: rows.append(row(SN[e], lab, "0 + 0", "0", "--", "--", "--")); continue
        w = q["winner"]; rows.append(row(SN[e] if k == "documents" else "", lab, f"{q['n'][0]} + {q['n'][1]}", f"{q['docs']:,}", NM[w].replace(" (4-bit)", ""), f"{q['auc'][w][0]:.3f} {civ(q['auc'][w])}", ", ".join(NM[v].replace(" (4-bit)", "").replace("-DeBERTa", "") for v in q["best_set"] if v != w) or "none"))
table("unseen", r"Expanded evaluation restricted to material that the screening sample did not contain. New documents: evidence texts absent from the screening sample. Not excluded: other verifiers that could be the best at the 95\% level.", "llccccl", r"Set & Subset & Sentences & Documents & Highest AUROC & AUROC [95\% CI] & Not excluded \\", rows)
# ---- thresholds: summary and per model
rows = []
for run, lab in (("screening", "Screening"), ("expanded", "Expanded")):
    for i, e in enumerate(SETS):
        q = TH[f"{run}/{e}/summary"]; t = TH[f"{run}/{e}"]; w = max(t, key=lambda v: t[v]["gain"][0])
        rows.append(row(lab if i == 0 else "", SN[e], q["n"], f"{q['mean_published']:.3f}", f"{q['mean_all']:.3f}", sg(q["median_gain"]), f"[{sg(q['iqr'][0])}, {sg(q['iqr'][1])}]", f"{q['above02']}", len(q["holm"]), NM[w].replace(" (4-bit)", "") + f" ({sg(t[w]['gain'][0])})"))
    if run == "screening": rows.append(r"\midrule")
table("threshold", r"Balanced accuracy with the RAGTruth-validation threshold and with a threshold re-estimated inside each set. The re-estimated threshold is the best of all distinct score boundaries on one half of the source documents and is scored on the other half (25 random halvings, both directions). Gain: re-estimated minus RAGTruth threshold. Holm: verifiers with a significant gain after correction over all verifiers and sets of the run. Table~\ref{tab:thresholdall} gives every verifier.", "llrccccccl", r""" & & & \multicolumn{2}{c}{Mean BA} & \multicolumn{4}{c}{Gain} & \\
\cmidrule(lr){4-5} \cmidrule(lr){6-9}
Run & Set & $n$ & RAGTruth & In-set & Median & IQR & $>$0.02 & Holm & Largest gain \\""", rows, size="scriptsize")
o = sorted(TH["screening/ragtruth_test"], key=lambda v: -TH["screening/ragtruth_test"][v]["auc"]); rows = []
for v in o:
    c = [NM[v].replace(" (4-bit)", "")]
    for e in SETS:
        q = TH[f"screening/{e}"][v]; g = sg(q["gain"][0]); g = r"\textbf{" + g + "}" if q["p_holm"] < .05 else g; c += [f"{q['published']:.3f}", f"{g} {{\\tiny {civ(q['gain'], f=sg)}}}"]
    rows.append(row(*c))
table("thresholdall", r"Gain in balanced accuracy from re-estimating the threshold inside each set, by verifier (screening run). BA: with the RAGTruth-validation threshold. Gain [95\% interval over source documents]: all distinct score boundaries, cross-fitted by document. Bold: significant after Holm correction over the 100 comparisons.", "l" + "cc" * 4, r""" & \multicolumn{2}{c}{RAGTruth test} & \multicolumn{2}{c}{HaluEval (output)} & \multicolumn{2}{c}{HaluEval (exact)} & \multicolumn{2}{c}{FaithBench} \\
\cmidrule(lr){2-3} \cmidrule(lr){4-5} \cmidrule(lr){6-7} \cmidrule(lr){8-9}
Verifier & BA & Gain & BA & Gain & BA & Gain & BA & Gain \\""", rows, size="scriptsize", pos="H")
# ---- rank transfer
rows = []
for k, lab in (("fair25", "25 configurations"), ("distinct24", "24 distinct models")):
    for i, e in enumerate(SETS[1:]):
        q = U["tau"][k][e]; rows.append(row(lab if i == 0 else "", SN[e], f"{q['tau'][0]:.2f}", civ(q["tau"], 2), f"{q['ceiling']:.2f}", q["src_best_rank"], f"{NM[q['best']]} ({q['best_src_rank']})", f"{q['top5']} of 5"))
    if k == "fair25": rows.append(r"\midrule")
table("rank", r"Agreement of the ranking on RAGTruth with the ranking on each other set (screening run): Kendall's $\tau$~\cite{kendall1938new} between AUROCs, with bias-corrected 95\% intervals from resampling source documents. Ceiling: median $\tau$ between two bootstrap replicates of the same set. RAGTruth's highest-ranked verifier is Bespoke-MiniCheck-7B.", "llccccll", r"Verifiers & Set & $\tau$ & 95\% CI & Ceiling & Bespoke's rank & Highest AUROC (rank on RAGTruth) & Top five shared \\", rows, size="scriptsize")
# ---- HaluEval matched
rows = []
for v in ["bespoke_minicheck_q4", "factcg", "modernbert_large_zeroshot", "deberta_long_nli", "alignscore_large", "minicheck_flan_t5", "deberta_large_zeroshot", "minicheck_deberta", "hhem", "lexical", "length"]:
    q = H["matched_exact"][v]; rows += ([r"\midrule"] if v == "lexical" else []) + [row(NM[v], *(f"{q[k][0]:.3f} {civ(q[k])}" for k in ("crude", "task", "task_length")))]
table("matched", r"AUROC on HaluEval with exact labels (expanded evaluation) over all sentence pairs, over pairs from the same task, and over pairs from the same task with nearly the same length. Intervals: 95\%, over source documents.", "lccc", r"Scorer & All pairs & Same task & Same task and length \\", rows, wide=False)
# ---- novelty
rows = []; hd = {"all": "all", "0": "0 (every word in evidence)", "0-25": "0--25\\%", "25-50": "25--50\\%", ">50": "over 50\\%"}
for e in SETS:
    for k, lab in hd.items():
        q = G["novelty"][e][k]; d = q.get("diff"); m = q["median"]; mn = q["mean"]
        rows.append(row(SN[e] if k == "all" else "", lab, q["n"][0], q["n"][1], f"{m[0]:.2f}", f"{m[1]:.2f}", (f"{sg(d[0], 2)} {civ(d, 2, sg)}" if d and min(q["n"]) >= 10 else "--")))
    a = G["novelty"][e]["model"]["ame_typed"]; rows.append(row("", "model, novelty continuous", "", "", "", "", f"{sg(a[0], 2)} {civ(a, 2, sg)}"))
    if e != "faithbench": rows.append(r"\midrule")
table("novelty", r"Recall on rule-typed and unresolved unsupported sentences within bins of lexical novelty (share of content words absent from the evidence), over the nine verifiers not trained on RAGTruth (expanded evaluation). Difference: mean recall over the nine, typed minus unresolved, with 95\% intervals over source documents; not given where a group has fewer than ten sentences. Model: average change in the probability of detection for a typed sentence in a logistic regression with novelty, its square, log length, task and verifier.", "llrrccc", r""" & & \multicolumn{2}{c}{Sentences} & \multicolumn{2}{c}{Median recall} & \\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}
Set & Lexical novelty & Typed & Unresolved & Typed & Unresolved & Difference [95\% CI] \\""", rows, pos="H")
# ---- size
rows = []; g = {"all": "Spearman, all 24", "encoders": "Spearman, 18 encoders", "judges": "Spearman, 6 judges"}
note = {("alignscore_large", "alignscore_base"): "same training data", ("qwen3_judge", "qwen3_small_judge"): "same prompt", ("deberta_large_nli", "deberta_base_nli"): "large model has more training data", ("minicheck_deberta", "minicheck_roberta"): "same training data, other backbone", ("minicheck_flan_t5", "minicheck_deberta"): "same training data, other backbone", ("bespoke_minicheck_q4", "minicheck_flan_t5"): "other training data and backbone"}
for e in E3:
    for i, x in enumerate(z for z in U["spearman"] if z["set"] == e): rows.append(row(SN[e] if i == 0 else "", g[x["group"]], "", neg(x["rho"][0], 2), civ(x["rho"], 2), p_(x["p"]), p_(x["p_holm"])))
    for x in (z for z in U["pairs"] if z["set"] == e): rows.append(row("", NM[x["hi"]].replace(" (4-bit)", "") + " $-$ " + NM[x["lo"]].replace(" judge", ""), note[x["hi"], x["lo"]], sg(x["diff"][0]), civ(x["diff"], f=sg), p_(x["p"]), p_(x["p_holm"])))
    if e != "faithbench": rows.append(r"\midrule")
table("size", r"Model size and AUROC (screening run). Rank correlations over the 24 distinct models not trained on RAGTruth (bootstrap over models, permutation $p$) and paired differences within model families (bootstrap over source documents, two-sided $p$). $p_{\mathrm{Holm}}$: corrected over the 9 correlations and, separately, over the 18 differences.", "lllcccc", r"Set & Comparison & What else differs & $\rho$ or $\Delta$AUROC & 95\% CI & $p$ & $p_{\mathrm{Holm}}$ \\", rows, size="scriptsize", pos="H")
# ---- judges
q = {(x["set"], x["hi"]): x for x in U["judges"]}; dis = {"ragtruth_test": (6, 800), "halu_eval": (8, 800), "halu_eval_single": (5, 800), "faithbench": (6, 790)}; rows = []
for e in SETS:
    a, b = q[e, "llm_judge_logprob"], q[e, "bespoke_minicheck_q4"]; rows.append(row(SN[e], f"{dis[e][0]} / {dis[e][1]}", sg(a["diff"][0]), civ(a["diff"], f=sg), p_(a["p_holm"]), sg(b["diff"][0]), civ(b["diff"], f=sg), p_(b["p_holm"])))
table("judge", r"Two comparisons of complete judge configurations (screening run, all 4-bit). Left: Llama-3.1-8B with the yes/no prompt, scored by P(Yes), minus the same weights asked to write a probability in JSON; prompt, response format and scoring differ together. Right: Bespoke-MiniCheck-7B (backbone InternLM2.5-7B) minus Llama-3.1-8B P(Yes); backbone, fine-tuning and a prompt suffix differ together. 95\% intervals over source documents; $p$ Holm-corrected over eight comparisons. Distinct: number of score values (typed / P(Yes)). The P(Yes) configuration was added after the main results were known.", "lccccccc", r""" & \multicolumn{4}{c}{P(Yes) $-$ typed (Llama-3.1-8B)} & \multicolumn{3}{c}{Bespoke-MiniCheck-7B $-$ Llama P(Yes)} \\
\cmidrule(lr){2-5}\cmidrule(lr){6-8}
Set & Distinct & $\Delta$AUROC & 95\% CI & $p$ & $\Delta$AUROC & 95\% CI & $p$ \\""", rows)
# ---- precision and recall at the natural rate
A, Bf = F["auprc/ragtruth_test"], F["auprc/faithbench"]; o = ["lettucedetect_large"] + sorted([v for v in A if v in NM and v not in ("lettucedetect_large", "lexical", "length")], key=lambda v: -A[v]["auprc"][0]) + ["lexical", "length"]; rows = [row(r"Uninformative score", "0.077", "", "", "0.217", "", "")]
for v in o:
    c = [NM[v].replace(" (4-bit)", "") + (r"$^\dagger$" if "lettuce" in v else "")]
    for Q in (A, Bf):
        z = Q[v]; f = lambda k: f"{z[k][0]:.2f} {{\\tiny [{z[k][1]:.2f}, {z[k][2]:.2f}]}}" if k in z else "--"
        c += [f"{z['auprc'][0]:.3f} {{\\tiny [{z['auprc'][1]:.3f}, {z['auprc'][2]:.3f}]}}", f("tuned_precision"), f("tuned_recall")]
    rows += ([r"\midrule"] if v == "lexical" else []) + [row(*c)]
table("prevalence", r"Expanded evaluation reweighted to each set's natural rate of unsupported sentences (Equations~(\ref{eq:precision}) and~(\ref{eq:auprc})). Precision and recall use the RAGTruth-validation threshold. Intervals: 95\%, over source documents. HaluEval, whose rate of about 50\% is set by its construction, is omitted. $^\dagger$~Trained on RAGTruth.", "lcccccc", r""" & \multicolumn{3}{c}{RAGTruth test (7.7\% unsupported)} & \multicolumn{3}{c}{FaithBench (21.7\% unsupported)} \\
\cmidrule(lr){2-4} \cmidrule(lr){5-7}
Verifier & AUPRC & Precision & Recall & AUPRC & Precision & Recall \\""", rows)
# ---- precision over prevalence and operating point
pi = D["prevalence"]["pi"]; rows = []
for e, vs in (("ragtruth_test", ["bespoke_minicheck_q4", "factcg"]), ("faithbench", ["factcg", "bespoke_minicheck_q4"])):
    for i, v in enumerate(vs):
        for j, (k, lab) in enumerate((("tuned", "RAGTruth validation"), ("target_fpr10", "FPR 10\\%"), ("target_fpr5", "FPR 5\\%"), ("target_fpr1", "FPR 1\\%"))):
            z = D["prevalence"][e][v][k]; rows.append(row(SN[e] if i + j == 0 else "", NM[v].replace(" (4-bit)", "") if j == 0 else "", lab, f"{z['recall'][0]:.2f}", f"{z['fpr'][0]:.3f}", *(f"{x[0]:.2f}" for x in z["precision"])))
    if e == "ragtruth_test": rows.append(r"\midrule")
table("operating", r"Precision at eight assumed rates of unsupported sentences and four operating points, for the two verifiers with the highest AUROC on RAGTruth and FaithBench (expanded evaluation). Recall and false-positive rate (FPR) do not depend on the rate. The FPR thresholds are set on the test set itself. Intervals are in the released results file.", "lllcc" + "c" * 8, r""" & & & & & \multicolumn{8}{c}{Precision if the share of unsupported sentences is} \\
\cmidrule(lr){6-13}
Set & Verifier & Threshold & Recall & FPR & """ + " & ".join(f"{100*x:g}\\%" for x in pi) + r" \\", rows, size="scriptsize")
# ---- ensembles
Q = F["ensemble/all24"]; rows = [row("Bespoke-MiniCheck-7B alone", *sum(([f"{Q[e]['single']['auc'][0]:.3f}", "", ""] for e in SETS), []))]
for k, lab in (("top3", "Three best on RAGTruth, mean"), ("stacked", "Stacked logistic regression"), ("family", "One per model family, mean")):
    c = [lab]
    for e in SETS:
        z = Q[e][k]; s_ = sg(z["gain"][0]); s_ = r"\textbf{" + s_ + "}" if z["p_holm"] < .05 else s_; c += [f"{z['auc'][0]:.3f}", s_ + f" {{\\tiny {civ(z['gain'], f=sg)}}}", p_(z["p_holm"])]
    rows.append(row(*c))
rows += [r"\midrule", row("Highest single AUROC in this set", *sum(([f"{Q[e]['oracle']:.3f}", "", ""] for e in SETS), []))]
table("ensembles", r"Combining verifiers. All combinations are fitted on the RAGTruth test screening sample, because the validation scores were not stored; the RAGTruth values are cross-fitted by document, and the other three sets are unseen. Gain: AUROC difference from Bespoke-MiniCheck-7B [95\% interval over source documents]; $p$ Holm-corrected over the 12 comparisons; bold: $p < 0.05$. The three best are Bespoke-MiniCheck-7B, FactCG-DeBERTa and MiniCheck-Flan-T5.", "l" + "ccc" * 4, r""" & \multicolumn{3}{c}{RAGTruth test} & \multicolumn{3}{c}{HaluEval (output)} & \multicolumn{3}{c}{HaluEval (exact)} & \multicolumn{3}{c}{FaithBench} \\
\cmidrule(lr){2-4} \cmidrule(lr){5-7} \cmidrule(lr){8-10} \cmidrule(lr){11-13}
Method & AUROC & Gain & $p$ & AUROC & Gain & $p$ & AUROC & Gain & $p$ & AUROC & Gain & $p$ \\""", rows, size="scriptsize")
# ---- model identifiers
Y = yaml.safe_load(open(REPO + "/configs/01_diagnose.yaml"))["verifiers"]; rows = []
for v in M.index:
    m = M.model[v]; rv = str(M.revision[v]); y = Y.get(v, {})
    if v == "llm_judge": m, rv = Y["llm_judge_logprob"]["model"], Y["llm_judge_logprob"]["revision"]
    rv = rv.replace("sha256-", "sha256 "); rv = rv[:19] if rv.startswith("sha256") else rv[:12]
    rows.append(row(NM[v], r"\texttt{" + m.replace("_", r"\_") + "}", r"\texttt{" + rv + "}", f"{M.threshold[v]:.4f}"))
table("models", r"Model identifiers, revisions and tuned thresholds. Hugging Face commits are shortened to 12 characters and the digests of the local Ollama files to 12; the full values are in \texttt{configs/01\_diagnose.yaml}. Threshold: the unsupported score at or above which a sentence is flagged, tuned on RAGTruth validation.", "lllr", r"Configuration & Model identifier & Revision & Threshold \\", rows, size="scriptsize", pos="H")
json.dump(T, open(OUTF, "w"), indent=1)
print(len(T), "tables written:", ", ".join(T))
