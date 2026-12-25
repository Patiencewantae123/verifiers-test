"""Figures 1 and 2 as vector graphics. Usage: python fig_schemes.py OUTDIR"""
import os, sys, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "axes.titlelocation": "left", "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "savefig.bbox": "tight", "pdf.fonttype": 42})
def check_figure(*a, **k): pass   # the layout check used while drawing is not needed to redraw
def panel_letter(ax, s, dx=-0.18, dy=1.02): ax.text(dx, dy, s, transform=ax.transAxes, fontweight="bold", fontsize=10)
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon
plt.rcParams["mathtext.fontset"] = "dejavusans"
BL, GN, RD, YL, GY = ("#DCE9F5", "#2F6DA8"), ("#DDF0DF", "#3C8D4A"), ("#FBE0DC", "#C2452D"), ("#FFF3CF", "#B98900"), ("#EFEFEF", "#7A7A7A")
def canvas(w, h):
    fig = plt.figure(figsize=(w, h)); ax = fig.add_axes([0, 0, 1, 1]); ax.set(xlim=(0, w), ylim=(0, h)); ax.axis("off"); return fig, ax
def box(ax, x, y, w, h, c, lw=1.0, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.05", fc=c[0], ec=c[1], lw=lw, ls=ls))
def txt(ax, x, y, s, size=8, ha="left", va="center", **k): return ax.text(x, y, s, fontsize=size, ha=ha, va=va, linespacing=1.25, **k)
def arrow(ax, *p, c="#444444"):
    for a, b in zip(p[:-2], p[1:-1]): ax.plot([a[0], b[0]], [a[1], b[1]], color=c, lw=1.1, solid_capstyle="round")
    ax.add_patch(FancyArrowPatch(p[-2], p[-1], arrowstyle="-|>", mutation_scale=9, color=c, lw=1.1, shrinkA=0, shrinkB=0))
B = dict(fontweight="bold")
# ---------------------------------------------------------------- Figure 1
fig, ax = canvas(7.2, 4.05); X = [0.05, 1.98, 3.76, 5.52]; T = 3.9
for x, w, l, t in zip(X, (1.72, 1.55, 1.55, 1.63), "abcd", ("Input", "Sentence labels", "Verification", "Evaluation")): txt(ax, x, T, f"({l}) {t}", 10, **B)
box(ax, X[0], 2.62, 1.72, 1.08, BL); txt(ax, .13, 3.56, "Evidence $c$", 8.5, **B)
txt(ax, .13, 3.41, "P1: The policy took\neffect on 1 March 2026.\nP2: Full-time staff accrue\n15 days of leave a year.", 7.6, va="top")
box(ax, X[0], 1.83, 1.72, .6, GY); txt(ax, .13, 2.28, "Question $q$ and generator", 8, **B); txt(ax, .13, 2.03, "How many days of leave?", 7.6)
box(ax, X[0], .30, 1.72, 1.32, ("white", "#444444")); txt(ax, .13, 1.47, "Response $y$", 8.5, **B)
box(ax, .12, .88, 1.58, .43, GN); txt(ax, .17, 1.095, "$s_1$: The policy took\neffect in March 2026.", 7.6)
box(ax, .12, .38, 1.58, .43, RD); txt(ax, .17, .595, "$s_2$: Full-time staff get\n25 days a year.", 7.6)
arrow(ax, (.91, 2.62), (.91, 2.44)); arrow(ax, (.91, 1.83), (.91, 1.63))
box(ax, X[1], 2.62, 1.55, 1.08, BL); txt(ax, 2.05, 3.56, "Split into sentences", 8, **B); txt(ax, 2.05, 3.41, "One rule-based splitter\nfor all sets; character\noffsets are kept", 7.6, va="top")
arrow(ax, (1.78, .95), (1.87, .95), (1.87, 3.15), (1.975, 3.15))
box(ax, X[1], 1.36, 1.55, 1.07, BL); txt(ax, 2.05, 2.29, "Label each sentence", 8, **B); txt(ax, 2.05, 2.14, "RAGTruth, FaithBench:\noverlap with human spans\nHaluEval: output label", 7.6, va="top")
arrow(ax, (2.75, 2.62), (2.75, 2.44))
box(ax, X[1], .88, 1.55, .31, GN); txt(ax, 2.755, 1.035, "$s_1$ supported", 8, "center"); box(ax, X[1], .42, 1.55, .31, RD); txt(ax, 2.755, .575, "$s_2$ unsupported", 8, "center")
arrow(ax, (2.75, 1.36), (2.75, 1.20))
box(ax, X[2], 2.93, 1.55, .77, BL); txt(ax, 3.83, 3.56, "Chunk the evidence", 8, **B); txt(ax, 3.83, 3.43, "$c^{(1)}, \\ldots, c^{(K)}$, each\nwithin the input limit", 7.6, va="top")
arrow(ax, (3.53, 3.42), (3.755, 3.42))
box(ax, X[2], 2.17, 1.55, .57, YL); txt(ax, 3.83, 2.6, "Verifier", 8, **B); txt(ax, 3.83, 2.34, "$P(\\mathrm{support}\\mid c^{(k)}, s)$", 8)
box(ax, X[2], 1.41, 1.55, .57, YL); txt(ax, 3.83, 1.84, "Aggregate", 8, **B); txt(ax, 3.83, 1.58, "$f = 1-\\max_k\\,P$", 8)
box(ax, X[2], .42, 1.55, .80, YL); txt(ax, 3.83, 1.08, "Flag if $f \\geq \\tau^{*}$", 8, **B); txt(ax, 3.83, .94, "$\\tau^{*}$ tuned once per verifier\non RAGTruth validation", 7.4, va="top")
for a, b in ((2.93, 2.75), (2.17, 1.99), (1.41, 1.23)): arrow(ax, (4.53, a), (4.53, b))
box(ax, X[3], 2.17, 1.63, 1.53, GY); txt(ax, 5.59, 3.56, "Error-type tagger", 8, **B); txt(ax, 5.59, 3.41, "First rule that matches:\n1  NUMERIC\n2  ENTITY\n3  NEGATION\n4  MULTI_PASSAGE\nelse  UNRESOLVED", 7.6, va="top")
arrow(ax, (3.53, .575), (3.645, .575), (3.645, .2), (5.415, .2), (5.415, 2.9), (5.515, 2.9), c=RD[1]); txt(ax, 4.53, .10, "sentences labelled unsupported", 7.4, "center", color=RD[1])
box(ax, X[3], .42, 1.63, 1.56, GN); txt(ax, 5.59, 1.84, "Compare flag and label", 8, **B); txt(ax, 5.59, 1.69, "AUROC and AUPRC\nBalanced accuracy\nPrecision at the natural\nrate of errors\nRecall by error type", 7.6, va="top")
arrow(ax, (5.31, .82), (5.515, .82)); arrow(ax, (6.33, 2.17), (6.33, 1.99))
# Shows: Diagnostic framework: flow diagram in four columns (input, sentence labels, verification, evaluation) that follows one supported and one unsupported example sentence.
# Methods:
# 1. Drawn by hand in code from the procedure of Section 3; the example is invented for illustration.
# 2. The error-type tagger receives the sentences whose label is unsupported, as in the released code.
fig.savefig(OUT + "/figure1_framework.pdf", bbox_inches=None); check_figure(fig, OUT + "/figure1_framework.pdf", final_width_in=7.2, min_pt=7, pictures=False); fig.savefig(OUT + "/figure1_framework.png", dpi=160, bbox_inches=None); plt.close(fig)
# ---------------------------------------------------------------- Figure 2
fig, ax = canvas(7.2, 3.9); W = 2.05; X = [.78, 2.96, 5.12]
heads = [("a", "Encoder classifier"), ("b", "Token classifier"), ("c", "Decoder judge")]
for y, l in ((3.2, "Input"), (2.38, "Model"), (1.47, "Output\nhead"), (.62, "Score")): txt(ax, .05, y, l, 8.5, **B)
cells = [["[CLS] chunk $c^{(k)}$ [SEP]\nsentence $s$ [SEP]", "prompt with question and\nevidence [SEP] sentence $s$", "prompt: document, claim,\n“answer Yes or No”"],
         ["Bidirectional encoder\n(DeBERTa, RoBERTa, ALBERT,\nModernBERT, XLM-R)", "Bidirectional encoder\n(ModernBERT, mmBERT)", "Causal decoder\n(Qwen, Granite, Llama 3.1,\nInternLM2.5)"], None,
         ["$f = 1-\\max_k P(\\mathrm{support})$", "$f = \\max_j\\; p_j$", "$f = \\dfrac{P(\\mathrm{No})}{P(\\mathrm{Yes})+P(\\mathrm{No})}$"]]
for i, (x, (l, t)) in enumerate(zip(X, heads)):
    txt(ax, x, 3.75, f"({l}) {t}", 9.5, **B)
    box(ax, x, 2.92, W, .56, BL); txt(ax, x + W / 2, 3.2, cells[0][i], 7.8, "center")
    box(ax, x, 2.05, W, .66, GY); txt(ax, x + W / 2, 2.38, cells[1][i], 7.8, "center")
    box(ax, x, 1.03, W, .80, YL); box(ax, x, .33, W, .52, GN); txt(ax, x + W / 2, .59, cells[3][i], 8.5, "center")
    for a, b in ((2.92, 2.73), (2.05, 1.85), (1.03, .87)): arrow(ax, (x + W / 2, a), (x + W / 2, b))
def bars(x, vals, labs, cols, w=.2, gap=.42):
    for j, (v, n, c) in enumerate(zip(vals, labs, cols)):
        ax.add_patch(plt.Rectangle((x + j * gap, 1.22), w, v, fc=c, ec="none")); txt(ax, x + j * gap + w / 2, 1.12, n, 7.4, "center")
G_, N_, R_ = GN[1], "#9A9A9A", RD[1]
bars(X[0] + .1, (.36, .14, .08), ("supp.", "neutral", "contr."), (G_, N_, R_), .2, .44); txt(ax, X[0] + 1.35, 1.52, "softmax over\nthe classes\nat [CLS]", 7.4)
bars(X[1] + .12, (.05, .08, .40, .12, .06), ("$t_1$", "$t_2$", "$t_3$", "$t_4$", "$t_5$"), (N_, N_, R_, N_, N_), .16, .23); txt(ax, X[1] + 1.35, 1.52, "$p_j$ for each\ntoken of the\nsentence", 7.4)
bars(X[2] + .2, (.16, .40), ("Yes", "No"), (G_, R_), .24, .45); txt(ax, X[2] + 1.22, 1.52, "probability of\nthe next token", 7.4)
txt(ax, X[0], .13, "Two-class heads: supported or not", 7.4); txt(ax, X[1], .13, "Trained on RAGTruth", 7.4); txt(ax, X[2], .13, "Granite: P(Yes) is the risk", 7.4)
# Shows: Verifier families: three columns (encoder classifier, token classifier, decoder judge), each from input over model and output head to the unsupported score.
# Methods:
# 1. Drawn by hand in code from the verifier implementations; bar heights are illustrative and are not data.
fig.savefig(OUT + "/figure2_architectures.pdf", bbox_inches=None); check_figure(fig, OUT + "/figure2_architectures.pdf", final_width_in=7.2, min_pt=7, pictures=False); fig.savefig(OUT + "/figure2_architectures.png", dpi=160, bbox_inches=None); plt.close(fig)
