"""Draw the new figures from results.json (and aggregation.json). Usage: python make_figures.py RESULTS.json AGG.json OUTDIR"""
import json, os, sys, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
r = json.load(open(sys.argv[1])); OUT = sys.argv[3]; os.makedirs(OUT, exist_ok=True)
if "check_figure" not in globals():        # plain matplotlib when the style helpers are not loaded
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "pdf.fonttype": 42, "savefig.bbox": "tight"})
    check_figure = lambda *a, **k: None; panel_letter = lambda ax, s: ax.text(-0.16, 1.04, s, transform=ax.transAxes, fontweight="bold", fontsize=10)
else: apply_figure_style(sizes=(9, 8, 7))
SETS = [("ragtruth_test", "RAGTruth", "#0072B2", "o", "-"), ("halu_eval", "HaluEval (output labels)", "#D55E00", "s", "--"), ("halu_eval_single", "HaluEval (exact labels)", "#009E73", "^", "-."), ("faithbench", "FaithBench", "#8A4B7D", "D", ":")]
NAME = {"bespoke_minicheck_q4": "Bespoke-MiniCheck-7B (Q4)", "lettucedetect_large": "LettuceDetect-large†", "factcg": "FactCG-DeBERTa", "minicheck_flan_t5": "MiniCheck-Flan-T5", "minicheck_deberta": "MiniCheck-DeBERTa", "alignscore_large": "AlignScore-large", "hhem": "HHEM-2.1-Open", "modernbert_large_zeroshot": "ModernBERT-large zero-shot v2", "deberta_large_zeroshot": "DeBERTa-large zero-shot v2", "deberta_long_nli": "DeBERTa-base long NLI"}
BINS = ["1-10", "11-20", "21-30", ">30"]; LAB = ["1–10", "11–20", "21–30", ">30"]
def err(t): return [[t[0] - t[1]], [t[2] - t[0]]]

fig = plt.figure(figsize=(8.15, 5.0)); g = fig.add_gridspec(2, 1, height_ratios=[1.05, 1], hspace=0.5)
ax = fig.add_subplot(g[0])
for i, (s, nm, c, m, ls) in enumerate(SETS):
    t = [r["length"][s]["freq"][b]["rate"] for b in BINS]; x = np.arange(4) + (i - 1.5) * 0.07
    ax.errorbar(x, [100 * v[0] for v in t], yerr=100 * np.hstack([err(v) for v in t]), color=c, marker=m, ls=ls, ms=4.5, lw=1.2, capsize=2, label=nm)
ax.set(xticks=range(4), xticklabels=LAB, ylim=(0, 100), xlabel="Sentence length (words)", ylabel="Unsupported (%)"); ax.legend(loc="lower center", bbox_to_anchor=(0.48, 1.0), ncol=4, columnspacing=1.2); ax.text(-0.075, 1.07, "a", transform=ax.transAxes, fontweight="bold", fontsize=10)
gb = g[1].subgridspec(1, 4, wspace=0.08); axs = []
MET = [("auc", "AUROC", "#222222", "o"), ("recall", "Recall", "#0072B2", "s"), ("fpr", "False-positive rate", "#D55E00", "^")]
for j, (s, nm, c, m, ls) in enumerate(SETS):
    ax = fig.add_subplot(gb[j]); axs.append(ax); D = r["length"][s]["det"]
    for k, (q, l, cc, mk) in enumerate(MET):
        ii = [i for i, b in enumerate(BINS) if min(D[b]["n"]) >= 10]; x = np.array(ii) + (k - 1) * 0.12; t = [D[BINS[i]][q] for i in ii]
        ax.errorbar(x, [v[0] for v in t], yerr=np.hstack([err(v) for v in t]), color=cc, marker=mk, ms=4, lw=1, capsize=1.5, label=l)
    ax.set(xticks=range(4), xticklabels=LAB, xlim=(-0.45, 3.45), ylim=(0, 1)); ax.set_title(nm, fontsize=8, loc="left")
    if j: ax.set_yticklabels([])
axs[0].set_ylabel("Median over verifiers"); axs[0].text(-0.36, 1.06, "b", transform=axs[0].transAxes, fontweight="bold", fontsize=10); fig.text(0.5, 0.015, "Sentence length (words)", ha="center", fontsize=9)
axs[1].legend(*axs[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(1.0, -0.28), ncol=3)
# Shows: Sentence length: line plots by length bin for four test sets. The unsupported rate climbs steeply only on the two HaluEval versions; on RAGTruth and FaithBench detection shows no consistent trend.
# Methods:
# 1. Shares of unsupported sentences use every sentence of each set, in four word-count bins.
# 2. AUROC, recall and false-positive rate are medians over nine confirmatory verifiers not trained on RAGTruth, at the RAGTruth-tuned threshold.
# 3. Bars are 95% bootstrap intervals over source passages (Wilson intervals for HaluEval in panel a).
# 4. Bins with fewer than ten sentences of either class are left out of panel b.
f = OUT + "/figure_length.pdf"; fig.savefig(f); check_figure(fig, f, final_width_in=7.2, min_pt=7, pictures=False); fig.savefig(OUT + "/figure_length.png", dpi=150); plt.close(fig)

V = r["share"]["ragtruth_test"]["verifiers"]; order = sorted(V, key=lambda v: V[v]["diff"][0])
fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.1), sharey=True, sharex=True, gridspec_kw={"wspace": 0.08})
for a, (s, nm) in zip(ax, (("ragtruth_test", "RAGTruth"), ("faithbench", "FaithBench"))):
    a.axvline(0, color="#888888", lw=0.8)
    for i, v in enumerate(order):
        t = r["share"][s]["verifiers"][v]["diff"]; sig = t[1] > 0 or t[2] < 0
        a.errorbar(t[0], i, xerr=err(t), color="#0072B2", marker="o", mfc="#0072B2" if sig else "white", ms=5, lw=1.1, capsize=2)
    a.set_title(nm, fontsize=9, loc="left"); a.set_xlabel("Recall difference (entire − partial)")
ax[0].set(yticks=range(len(order)), yticklabels=[NAME[v] for v in order], ylim=(-0.6, len(order) - 0.4)); panel_letter(ax[0], "a"); panel_letter(ax[1], "b")
# Shows: Hallucinated share: dot plot of recall on entirely minus partially hallucinated sentences, ten verifiers, RAGTruth and FaithBench. On RAGTruth four verifiers miss entire hallucinations more often and two catch them more often.
# Methods:
# 1. A sentence is entirely hallucinated when every word lies inside a human hallucination span, otherwise partially.
# 2. Recall is taken at each verifier's RAGTruth-tuned threshold in the confirmatory run.
# 3. Bars are 95% bootstrap intervals over source passages; filled points mark intervals that exclude zero.
f = OUT + "/figure_share.pdf"; fig.savefig(f); check_figure(fig, f, final_width_in=7.2, min_pt=7, pictures=False); fig.savefig(OUT + "/figure_share.png", dpi=150); plt.close(fig)

if os.path.exists(sys.argv[2]):
    A = json.load(open(sys.argv[2])); S = r["split"]; from math import sqrt
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.3), gridspec_kw={"width_ratios": [1, 1.25], "wspace": 0.75})
    ks = ["factcg", "minicheck_flan_t5", "alignscore_large"]
    def wil(p, n, z=1.96): c = (p + z*z/2/n) / (1 + z*z/n); h = z * sqrt(p*(1-p)/n + z*z/4/n/n) / (1 + z*z/n); return 100 * np.array([[p - (c - h)], [c + h - p]])
    for i, k in enumerate(ks):
        n = S[k]["n"]
        for j, (v, lab, mk) in enumerate(((k, "Verifier with maximum over chunks", "o"), ("bespoke_minicheck_q4", "Bespoke, whole context", "s"))):
            for w, (z, fc) in enumerate((("split", True), ("single", False))):
                p = S[k][v][z]; c = "#D55E00" if j == 0 else "#555555"
                a.errorbar(i + (-0.24, -0.1, 0.1, 0.24)[2 * j + w], 100 * p, yerr=np.abs(wil(p, n[w])), color=c, marker=mk, mfc=c if fc else "white", ms=5, lw=1, capsize=2, label=f"{lab}, {'split' if fc else 'not split'}" if i == 0 else None)
    a.set(xticks=range(3), xticklabels=["FactCG", "MiniCheck-\nFlan-T5", "AlignScore-\nlarge"], ylabel="False-positive rate (%)", ylim=(0, 36)); a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=7); panel_letter(a, "a")
    R = [("mean", "Mean"), ("noisy_or", "Noisy-or"), ("joint2", "Best two jointly"), ("max_or_joint", "Maximum or joint"), ("whole", "All chunks at once"), ("conflict_0.25", "Conflict-aware, λ = 0.25"), ("conflict_0.5", "Conflict-aware, λ = 0.5"), ("conflict_1.0", "Conflict-aware, λ = 1")]
    b.axvline(0, color="#888888", lw=0.8)
    for j, (k, nm, c, mk) in enumerate((("factcg", "FactCG", "#D55E00", "o"), ("minicheck_flan_t5", "MiniCheck-Flan-T5", "#0072B2", "s"), ("deberta_base_nli", "DeBERTa-v3-base NLI", "#009E73", "^"))):
        if k not in A: continue
        t = A[k]["sets"]["ALL"]["diff"]; first = True
        for i, (q, _) in enumerate(R):
            if q in t: b.errorbar(t[q][0], len(R) - 1 - i + (0.22, 0, -0.22)[j], xerr=np.abs(err(t[q])), color=c, marker=mk, ms=4.5, lw=1, capsize=1.5, label=nm if first else None); first = False
    b.set(yticks=range(len(R)), yticklabels=[l for _, l in R][::-1], ylim=(-0.6, len(R) - 0.4), xlabel="AUROC difference from the maximum rule"); b.legend(loc="upper center", bbox_to_anchor=(0.4, -0.2), ncol=3, fontsize=7, columnspacing=1); panel_letter(b, "b")
    # Shows: Evidence aggregation: false-positive rate for split and not-split support, and AUROC difference of each rule from the maximum. False alarms are higher on split support for all three chunking verifiers.
    # Methods:
    # 1. Panel a uses released scores of supported sentences with multi-chunk evidence; support is split when all chunks together cover the sentence's content words better than any one chunk.
    # 2. Panel b re-scores a fixed random sample of sentences with multi-chunk evidence and combines the chunk scores with each rule.
    # 3. Bars are 95% Wilson intervals in panel a and 95% paired bootstrap intervals over source passages in panel b.
    f = OUT + "/figure_aggregation.pdf"; fig.savefig(f); check_figure(fig, f, final_width_in=7.2, min_pt=7, pictures=False); fig.savefig(OUT + "/figure_aggregation.png", dpi=150); plt.close(fig)
