"""Figures 3, 4, 8 and A2. Usage: python fig_auroc.py REPO RESULTS OUTDIR"""
import os, sys, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "axes.titlelocation": "left", "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "savefig.bbox": "tight", "pdf.fonttype": 42})
def check_figure(*a, **k): pass   # the layout check used while drawing is not needed to redraw
def panel_letter(ax, s, dx=-0.18, dy=1.02): ax.text(dx, dy, s, transform=ax.transAxes, fontweight="bold", fontsize=10)
REPO, RES, OUT = sys.argv[1:4]; os.makedirs(OUT, exist_ok=True)
import json, numpy as np, matplotlib.pyplot as plt, os
J = {k: json.load(open(f"{RES}/{k}.json")) for k in ("r2_uncertainty", "r2_halueval", "r2_final", "r2_deploy")}
import pandas as pd
_n = pd.concat([pd.read_csv(f"{REPO}/outputs/merged/{f}_verifiers.csv") for f in ("screening", "confirmatory")]).drop_duplicates("verifier").set_index("verifier")
SH = {"lexical": "Lexical novelty", "length": "Length only", "llm_judge": "Llama-3.1-8B, typed", "llm_judge_logprob": "Llama-3.1-8B, P(Yes)", "bespoke_minicheck_q4": "Bespoke-MiniCheck-7B", "crossencoder_deberta_base": "CrossEncoder DeBERTa-v3-base", "lettucedetect_large": "LettuceDetect-large†", "lettucedetect_v2": "LettuceDetect v2†", "granite_guardian": "Granite Guardian 3.2", "deberta_large_zeroshot": "DeBERTa-v3-large zero-shot v2", "modernbert_large_zeroshot": "ModernBERT-large zero-shot v2", "bge_m3_zeroshot": "BGE-M3 zero-shot v2"}
LB = lambda v: SH.get(v) or _n.name[v].rstrip("†")
S4 = [("ragtruth_test", "RAGTruth"), ("halu_eval", "HaluEval (output)"), ("halu_eval_single", "HaluEval (exact)"), ("faithbench", "FaithBench")]
CO = ["#0072B2", "#D55E00", "#009E73", "#8A4B7D"]
def save(fig, n, w=7.2):
    f = f"{OUT}/{n}.pdf"; fig.savefig(f); check_figure(fig, f, final_width_in=w, min_pt=7, pictures=False); fig.savefig(f"{OUT}/{n}.png", dpi=150); plt.close(fig)
# ---- AUROC by verifier
U = {s: J["r2_uncertainty"]["screening/" + s] for s, _ in S4}
F = [v for v in U["ragtruth_test"]["p_best"]]; F.sort(key=lambda v: U["ragtruth_test"]["auc"][v][0])
rows = ["length", "lexical", None, *F, None, "lettucedetect_v2", "lettucedetect_large"]
fig, axs = plt.subplots(1, 4, figsize=(7.05, 5.6), sharey=True, gridspec_kw=dict(wspace=.07))
for ax, (s, t), c in zip(axs, S4, CO):
    ax.axvline(.5, color="#BBBBBB", lw=.8, ls=":")
    for i, v in enumerate(rows):
        if v is None: continue
        a, l, h = U[s]["auc"][v]; full = v in U[s]["best_set"]; m = "o" if v in F else "s" if v.startswith("lett") else "D"; k = c if v in F else "#555555"
        ax.errorbar(a, i, xerr=[[a - l], [h - a]], color=k, marker=m, mfc=k if full else "white", ms=4.6, lw=1, capsize=0)
    ax.set(xlim=(.36, .98), xticks=[.4, .6, .8], ylim=(-.7, len(rows) - .3)); ax.set_xticks([.5, .7, .9], minor=True); ax.grid(axis="x", which="both", color="#EEEEEE", lw=.6); ax.set_axisbelow(True); ax.set_title(t, fontsize=9, loc="left")
axs[0].set(yticks=[i for i, v in enumerate(rows) if v], yticklabels=[LB(v) for v in rows if v]); axs[0].tick_params(axis="y", labelsize=8, length=0); fig.text(.5, .055, "AUROC", ha="center", fontsize=9)
# Shows: figure_auroc.pdf: AUROC by verifier: dot plot in four panels (RAGTruth, two HaluEval versions, FaithBench), 25 verifiers, two trained on RAGTruth and two baselines. The leader and the number of verifiers that could be the best differ between sets.
# Methods: figure_auroc.pdf
# 1. AUROC on 400 unsupported and 400 supported sentences per set (screening run).
# 2. Bars are 95% bootstrap intervals from resampling whole source documents.
# 3. Filled circles mark verifiers that could be the best one at the 95% level (multiple comparisons with the best).
# 4. The two verifiers trained on RAGTruth and the two baselines are shown but not compared.
save(fig, "figure_auroc")
# ---- HaluEval: where the difference between label versions comes from
fig, (a, b) = plt.subplots(1, 2, figsize=(7.9, 2.75), gridspec_kw=dict(width_ratios=[1, 1.1], wspace=.85)); bt = J["r2_final"]["by_task"]
T = ["QA", "Dialogue", "Summary"]
for j, (e, l, c, m) in enumerate((("halu_eval", "Output labels", CO[1], "s"), ("halu_eval_single", "Exact labels", CO[2], "o"))):
    x = [i + (j - .5) * .22 for i, t in enumerate(T) if t in bt[e]]; q = [bt[e][t]["mean25"] for t in T if t in bt[e]]
    a.errorbar(x, [v[0] for v in q], yerr=np.array([[v[0] - v[1], v[2] - v[0]] for v in q]).T, ls="", marker=m, color=c, ms=5.5, lw=1.2, capsize=2, label=l)
a.set(xticks=range(3), xticklabels=["Question\nanswering", "Dialogue", "Summaries"], xlim=(-.5, 2.5), ylim=(.5, .9), ylabel="Mean AUROC, 25 verifiers"); a.grid(axis="y", color="#EEEEEE", lw=.6); a.set_axisbelow(True); a.legend(loc="lower left", bbox_to_anchor=(-.04, .985), ncol=2, columnspacing=1, handletextpad=.3)
a.text(2.11, .66, "too few", fontsize=7, ha="center", color="#6B6B6B")
C = J["r2_halueval"]["contrast"]; R_ = J["r2_halueval"]["relabel"]["all"]["diff"]
q = [("All sentences", C["crude"]["mean25"]["diff"]), ("Same task", C["g_task"]["mean25"]["diff"]), ("Same task and length", C["g_tl"]["mean25"]["diff"]), ("Output-label sample,\ncopies relabelled", R_)]
b.axvline(0, color="#888888", lw=.8)
for i, (n, v) in enumerate(q[::-1]): b.errorbar(v[0], i, xerr=[[v[0] - v[1]], [v[2] - v[0]]], color="#0072B2", marker="o", mfc="#0072B2" if v[1] > 0 or v[2] < 0 else "white", ms=5.5, lw=1.2, capsize=2)
b.set(yticks=range(4), yticklabels=[n for n, _ in q[::-1]], ylim=(-.6, 3.5), xlabel="Difference in mean AUROC", xticks=[-.05, 0, .05, .1, .15]); b.tick_params(axis="y", labelsize=8); b.grid(axis="x", color="#EEEEEE", lw=.6); b.set_axisbelow(True)
panel_letter(a, "a", dx=-.24); panel_letter(b, "b", dx=-.72)
# Shows: figure_halueval.pdf: HaluEval label versions: dot plots of mean AUROC by task and of the difference between versions. The difference seen overall is not detected once task, or task and length, are held constant.
# Methods: figure_halueval.pdf
# 1. AUROC is averaged over the 25 verifiers not trained on RAGTruth, screening run.
# 2. The matched comparisons weight tasks, and length groups, equally in both label versions.
# 3. The last row relabels sentences of the output-label sample that are word-for-word copies of the paired correct output or of the evidence.
# 4. Bars are 95% bootstrap intervals from resampling source documents; filled points exclude zero.
save(fig, "figure_halueval")
# ---- precision-recall curves and precision by prevalence
P = [("lettucedetect_large", "#777777", (0, (1, 1))), ("bespoke_minicheck_q4", "#0072B2", "-"), ("factcg", "#D55E00", "--"), ("minicheck_flan_t5", "#009E73", "-."), ("hhem", "#8A4B7D", (0, (5, 1, 1, 1, 1, 1))), ("lexical", "#B98900", (0, (3, 2)))]
fig, axs = plt.subplots(1, 3, figsize=(7.9, 2.9), gridspec_kw=dict(wspace=.36))
for ax, (e, t) in zip(axs, (("ragtruth_test", "RAGTruth"), ("faithbench", "FaithBench"))):
    Q = J["r2_final"]["auprc/" + e]; ax.axhline(Q["pi"], color="#999999", lw=.8, ls=":")
    for v, c, ls in P:
        q = Q[v]; ax.plot(q["recall"], q["precision"], color=c, ls=ls, lw=1.4, label=LB(v))
        if v in ("bespoke_minicheck_q4", "factcg"): ax.fill_between(q["recall"], q["lo"], q["hi"], color=c, alpha=.15, lw=0)
        if "tuned_precision" in q: ax.plot(q["tuned_recall"][0], q["tuned_precision"][0], "o", color=c, ms=4.5, mec="black", mew=.6, zorder=5)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Recall", xticks=[0, .25, .5, .75, 1], xticklabels=["0", ".25", ".5", ".75", "1"]); ax.set_title(f"{t}, {100 * Q['pi']:.1f}% unsup.", fontsize=8, loc="left")
axs[0].set_ylabel("Precision"); D = J["r2_deploy"]["prevalence"]; pi = np.array(D["pi"]); ax = axs[2]
for v, c, ls in P[1:4]:
    q = np.array(D["ragtruth_test"][v]["tuned"]["precision"]); ax.plot(100 * pi, q[:, 0], color=c, ls=ls, lw=1.4, marker="o", ms=3); 
    if v == "bespoke_minicheck_q4": ax.fill_between(100 * pi, q[:, 1], q[:, 2], color=c, alpha=.15, lw=0)
q = np.array(D["ragtruth_test"]["bespoke_minicheck_q4"]["target_fpr1"]["precision"]); ax.plot(100 * pi, q[:, 0], color="#0072B2", lw=1, marker="^", ms=4, mfc="white"); 
ax.set_xscale("log"); ax.set(ylim=(0, 1), xlabel="Unsupported sentences (%)", xticks=[1, 2, 5, 10, 20, 50], xticklabels=["1", "2", "5", "10", "20", "50"]); ax.minorticks_off(); ax.set_title("RAGTruth thresholds", fontsize=8, loc="left")
ax.text(1.1, .60, "1% FPR", fontsize=7, color="#0072B2")
for ax, l in zip(axs, "abc"): panel_letter(ax, l, dx=-.2 if l != "c" else -.16, dy=1.06)
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="upper center", bbox_to_anchor=(.5, -.04), ncol=3)
# Shows: figure_pr.pdf: Precision-recall curves for six scorers on RAGTruth and FaithBench at the natural rate of unsupported sentences, and precision against that rate. Precision falls steeply as unsupported sentences become rarer.
# Methods: figure_pr.pdf
# 1. Supported sentences of the class-balanced sample are weighted so that unsupported ones make up their natural share of the set.
# 2. Bands are 95% bootstrap intervals from resampling source documents, for Bespoke-MiniCheck-7B and FactCG-DeBERTa.
# 3. Outlined dots mark each verifier's threshold tuned on RAGTruth validation.
# 4. The third panel applies fixed recall and false-positive rates from RAGTruth to other rates of unsupported sentences.
save(fig, "figure_pr")
# ---- size
PARAM = {k: float(v[:-1]) * (1000 if v.endswith("B") else 1) for k, v in _n.params.items()}
FAM = [("alignscore_base", "alignscore_large"), ("qwen3_small_judge", "qwen3_judge"), ("deberta_base_nli", "deberta_large_nli"), ("minicheck_deberta", "minicheck_flan_t5"), ("minicheck_flan_t5", "bespoke_minicheck_q4")]
JD = ["qwen25_judge", "qwen3_small_judge", "qwen3_judge", "granite_guardian", "llm_judge_logprob", "bespoke_minicheck_q4"]
fig, axs = plt.subplots(1, 3, figsize=(8.1, 2.8), sharey=True, gridspec_kw=dict(wspace=.07))
for ax, (s, t), c in zip(axs, (S4[0], S4[2], S4[3]), (CO[0], CO[2], CO[3])):
    for u, v in FAM: ax.plot([PARAM[u], PARAM[v]], [U[s]["auc"][w][0] for w in (u, v)], color="#BBBBBB", lw=1, zorder=1)
    for v in F:
        if v != "llm_judge": ax.plot(PARAM[v], U[s]["auc"][v][0], "s" if v in JD else "o", color=c, mfc="white" if v in JD else c, ms=5, mew=1.2)
    ax.set_xscale("log"); ax.set(xlim=(40, 12000), xticks=[100, 1000, 10000], xticklabels=["100M", "1B", "10B"], ylim=(.42, .95), xlabel="Parameters"); ax.set_title(t, fontsize=9, loc="left"); ax.grid(axis="y", color="#EEEEEE", lw=.6); ax.set_axisbelow(True)
axs[0].set_ylabel("AUROC"); axs[2].plot([], [], "o", color="#444444", label="Encoder"); axs[2].plot([], [], "s", color="#444444", mfc="white", mew=1.2, label="Prompted judge"); axs[2].plot([], [], color="#BBBBBB", label="Same family"); fig.legend(*axs[2].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.5, -.06), ncol=3)
# Shows: figure_size.pdf: Model size against AUROC: scatter plots for RAGTruth, HaluEval with exact labels and FaithBench, 18 encoders and 6 prompted judges. No correlation across all verifiers is significant after correction.
# Methods: figure_size.pdf
# 1. AUROC from the screening run; size is the published parameter count.
# 2. The two verifiers trained on RAGTruth are left out, and Llama-3.1-8B appears once, read out as P(Yes).
save(fig, "figure_size")
