# Claims check: manuscript v1 against the revised results

Every claim the reviewer highlighted, in the paper's order, with the number it now has.

**Source of the numbers.** Run `results/01_diagnose_20261116T034445Z`, finished on
2026-11-16. It scores every verifier on **400 unsupported + 400 supported sentences per
set**, twice the paper's 200 + 200. All 26 runnable verifiers finished. The confirmatory run
`results/01_diagnose_20261116T094503Z`, finished on 2026-11-17, scores the 10 pre-specified
verifiers on larger samples (see "Confirmatory run" below).

**Changes since manuscript v1:**

- **Label-exact HaluEval set added.** It contains items whose correct and hallucinated
  outputs are both one sentence, so each sentence's label is exact.
- **FaithBench added** as a second human-labelled domain. It contains news summaries from
  10 LLMs, with span labels from human annotators.
- **Two more models scored:** Bespoke-MiniCheck-7B (a 4-bit build) and a local
  Llama-3.1-8B judge.
- **Intervals and tests on every number.** Each has a 95% bootstrap interval. "Tied with the
  best" means not significantly below the best, by a paired bootstrap with Holm correction.

"Fair" means not trained on RAGTruth. That excludes the two LettuceDetect models, as in the
paper, and leaves 24 fair verifiers instead of 22.

**Where the files are.** All values are in `paper/section_numbers.json`, and the tables and
figures are in `paper/`. Rebuild everything with:

```
py scripts/03_paper.py --screening results/01_diagnose_20261116T034445Z --confirm results/01_diagnose_20261116T094503Z
py scripts/collect_outputs.py
```

The second command copies the graphs into `outputs/graphs`. The paper figures there are the
copies sized for Word.

**Still to come.** The numbers will move once more when the complete test sets have been
scored (GPU jobs, see the README) and Bespoke-MiniCheck-7B at full precision replaces the
4-bit build. Rerun `03_paper.py` then, and recheck this file.

**Verdicts:**

- **Holds:** the claim stands as written.
- **Revise:** the number or the conclusion changes.
- **Soften:** the direction holds, but the wording is too strong.
- **Done:** a stated limitation has been addressed.

## Abstract and the three findings

| Claim in v1 | v1 value | Now (400 + 400) | Verdict |
| --- | --- | --- | --- |
| Fair verifiers' mean BA falls from RAGTruth to HaluEval | 0.695 → 0.599 | Output-level labels: 0.702 → 0.615. **Exact labels: 0.702 → 0.710.** FaithBench: 0.702 → 0.546 | Revise |
| "AUROC falls by a similar 0.123, so the loss is in ranking" | −0.123 | Output-level: −0.112. **Exact labels: −0.007.** **FaithBench: −0.186** | Revise |
| "Parameter count does not predict accuracy" (Spearman ρ, size vs BA) | 0.15 (RAGTruth), 0.02 (HaluEval) | 0.10 (p = 0.66), 0.14 (p = 0.53), 0.25 on exact labels (p = 0.24), 0.10 on FaithBench (p = 0.63); n = 24 | Soften |
| A 184M long-context NLI model ranks best on HaluEval | AUROC 0.710 | Exact labels: still first, at 0.854 [0.828, 0.879]. It is tied with FactCG (0.846) and Granite Guardian (0.837). Output-level labels: second (0.699), behind DeBERTa-v3-large zeroshot (0.721), with seven verifiers tied | Holds, with a tie |
| Rule-typed errors are caught at median recall 0.80–0.94, unresolved ones at a mean of 0.71 / 0.54 | as stated | NUMERIC / ENTITY medians vs mean unresolved recall: RAGTruth 0.90 / 0.87 vs 0.70; HaluEval 0.85 / 0.96 vs 0.55; exact labels 0.98 / 0.95 vs 0.60. **FaithBench: 0.42 / 0.37 vs 0.24** | Holds for RAGTruth and HaluEval only |
| "Argue for verification layers that target relational and semantic errors" | — | The typed-vs-unresolved gap survives exact labels (0.96 vs 0.62) and holds at matched lexical novelty (table A2). For example, on RAGTruth sentences with 0–25% novel words: 0.83 vs 0.43 | Holds |

**Suggested new finding 1:** *"With HaluEval's output-level labels, the mean AUROC of fair
verifiers falls by 0.112 from RAGTruth, as in earlier work. On HaluEval items whose labels
are exact at the sentence level, it falls by only 0.007, and mean BA rises by 0.008. Most
of the apparent loss on HaluEval therefore comes from labelling every sentence of a
hallucinated output as unsupported. A real loss remains on FaithBench, whose labels come
from human annotators. There, mean AUROC falls by 0.186. Even the best verifier
(FactCG-DeBERTa) reaches only 0.687 on the confirmatory sample of 664 + 700 sentences, 0.08
above a word-overlap baseline."*

On the 400 + 400 sample, FactCG's lead over the word-overlap baseline was not significant
after Holm correction. On the larger confirmatory sample it is: +0.081 [0.044, 0.118]. Quote
the confirmatory number.

This replaces the single "cross-domain drop" story with two separate results:

1. On HaluEval, most of the drop is label noise.
2. On FaithBench, the drop is real.

**Caveats to state in the paper:**

- **What the exact set covers.** It contains only QA and dialogue, because HaluEval
  summaries are never one sentence. Recall on HaluEval's multi-sentence summaries is 0.43,
  against 1.00 on one-sentence dialogue outputs. Whether that gap is label noise or harder
  content is settled by the human audit, which includes 50 sentences from multi-sentence
  HaluEval outputs.
- **How FaithBench was built.** Its summaries were chosen where existing detectors
  disagreed, so low scores are partly by design. Check the wording against the FaithBench
  paper before you cite this.

## Section 4: setup

| Text in v1 | Now | Verdict |
| --- | --- | --- |
| "Bespoke-MiniCheck-7B requires a CUDA GPU" | Scored as a 4-bit (Q4_K_M) build through Ollama on CPU. Say it is not the bf16 reference model. A GPU job for the bf16 model is ready | Revise |
| "The API LLM judge requires credentials that were not configured" | A local Llama-3.1-8B judge was scored with the same prompt | Revise |
| Sampling: "200 supported and 200 unsupported" | **400 + 400 per set**. Samples are nested, so the paper's 200 are inside the 400 | Revise |
| "Python 3.10 … transformers ≥ 4.48" | The runs used Python 3.14.6 and transformers 5.21 | Revise (fact check) |
| Table 1 | `tables/table1_evaluation_sets.tex` adds the exact-label HaluEval row (26,098 sentences) and FaithBench (3,057 sentences, 664 unsupported) | Replace |
| Table 2 | `tables/table2_verifiers.tex`: Bespoke (4-bit) and the Llama judge go under *Prompted judges* | Replace |

## Section 5.1: in-domain

| Claim in v1 | v1 value | Now | Verdict |
| --- | --- | --- | --- |
| MiniCheck-DeBERTa has the best BA | 0.787 | Bespoke-MiniCheck-7B (4-bit): **0.816** [0.790, 0.842]. FactCG, MiniCheck-DeBERTa (0.778) and MiniCheck-Flan-T5 are tied with it | Revise |
| FactCG-DeBERTa has the best AUROC | 0.887 | Bespoke (4-bit): **0.897** [0.875, 0.918]. Only FactCG (0.884) is tied | Revise |
| LettuceDetect BA (trained on RAGTruth) | 0.853, 0.877 | LettuceDetect-large 0.871, v2 0.851. Still the two highest, as expected from in-domain training | Holds (check which v1 value belongs to which model) |
| CrossEncoder and Qwen2.5-0.5B are close to chance | AUROC 0.534, 0.578 | 0.557, 0.600 | Holds |

## Section 5.2: transfer to an unseen domain

| Claim in v1 | v1 value | Now | Verdict |
| --- | --- | --- | --- |
| "Every verifier loses accuracy on HaluEval" | 22/22 | Output-level: 23/24. **Exact labels: 9/24.** FaithBench: 24/24 | Revise |
| "The loss is mainly a ranking failure" | — | True for output-level HaluEval and for FaithBench. On exact-label HaluEval there is almost no loss | Revise |
| Spearman of BA between the two sets | 0.67 (p < 0.001) | Output-level 0.54 (p = 0.007); exact 0.55 (p = 0.005); FaithBench 0.74 (p < 0.001) | Soften |
| "Long-context binary-entailment models transfer best" (lose 0.095–0.103) | — | Exact labels: DeBERTa-base long NLI gains 0.045 AUROC, ModernBERT gains 0.010, DeBERTa-v3-large zeroshot loses 0.016. Granite Guardian (+0.058) and the Llama judge (+0.139) gain more, but they start lower. **FaithBench: DeBERTa-base long NLI loses 0.221**, about as much as the rest | Soften: holds on HaluEval only |
| Grounding classifiers lose about twice as much (≈0.21) | 0.21 | Output-level AUROC loss: FactCG 0.190, MiniCheck-Flan-T5 0.210, MiniCheck-DeBERTa 0.186, MiniCheck-RoBERTa 0.149, so v1 reproduces. Exact labels: 0.038, 0.092, 0.122, 0.063 | Soften |
| LettuceDetect drops most (0.29–0.30), "which shows how quickly in-domain training overfits" | 0.29–0.30 | Output-level: 0.300 and 0.279 (reproduced). Exact labels: LettuceDetect-large 0.187 (still the largest), v2 0.107. FaithBench: 0.257, 0.195 | Soften |

## Section 5.3: model size and cost

| Claim in v1 | v1 value | Now | Verdict |
| --- | --- | --- | --- |
| "Parameter count does not predict accuracy" | ρ 0.15 / 0.02 | ρ between 0.10 and 0.25 on all four sets, all p > 0.2, n = 24. Table A3 (AUROC, 25 models) gives intervals that reach about +0.5: RAGTruth 0.09 [−0.30, 0.47], exact labels 0.15 [−0.24, 0.51]. A moderate positive effect therefore cannot be ruled out | Soften |
| The two largest models rank 15th and 16th of 22 on RAGTruth BA | Granite, Qwen3-1.7B | The largest are now Llama-3.1-8B (20th of 24) and Bespoke 7.7B (**1st**). Granite (3.3B) is 11th. On output-level HaluEval the Llama judge is 2nd | Revise |
| "Mid-sized encoders … offer the best accuracy per unit of compute" | — | DeBERTa-base long NLI (184M, 1.3 sentences/s on CPU) leads exact-label HaluEval. FactCG (435M, 0.5/s) leads FaithBench. Bespoke 7.7B leads RAGTruth at 0.14/s | Holds |

**Suggested wording:** *"Between 59M and 8B parameters, size does not reliably predict
accuracy on any of the four sets (Spearman ρ 0.10–0.25, p > 0.2, 24 verifiers). The
intervals still allow a moderate positive relation. The largest grounding judge,
Bespoke-MiniCheck-7B, leads in domain but not elsewhere. On exact-label HaluEval a 184M
long-context NLI model is statistically tied for first, and on FaithBench a 435M grounding
classifier leads."*

## Section 5.4: error types

| Claim in v1 | v1 value | Now | Verdict |
| --- | --- | --- | --- |
| "No sentence met the MULTI_PASSAGE rule" | 0 | 0 in all four sets | Holds |
| Share of unsupported sentences that no rule types | 81.0% / 74.5% | RAGTruth 80.0%, HaluEval 77.5%, exact labels 49.5%, FaithBench 79.8% | Holds; add the new sets |
| "Surface errors are largely solved" | 0.93 / 0.87 (RAGTruth) | Medians 0.90 / 0.87 on RAGTruth; 0.98 / 0.95 on exact labels. **FaithBench: 0.42 / 0.37** | Revise: true for RAGTruth and HaluEval, not for FaithBench |
| Mean recall on UNRESOLVED | 0.71 / 0.54 | 0.70 / 0.55; 0.60 on exact labels; 0.24 on FaithBench | Holds |
| 19 of 22 catch ≥80% of ENTITY errors; only the two near-chance models catch >70% of UNRESOLVED | 19/22; 2 | ENTITY ≥ 0.80: RAGTruth 19/24, HaluEval 24/24, exact 23/24, FaithBench 1/24. UNRESOLVED > 0.70 on HaluEval: 3, all near chance (CrossEncoder, Qwen2.5-0.5B, RoBERTa-large MNLI). On exact labels: FactCG (0.80) and Qwen2.5-0.5B | Revise: on exact labels an accurate verifier (FactCG) recovers most unresolved errors |
| "Larger judges do worst on this class" (Granite 20%, Qwen3-1.7B 24%) | 0.20 / 0.24 | Output-level: Qwen3-1.7B 0.27 and Granite 0.33, still the two lowest. Exact labels: Qwen3-1.7B 0.30 is lowest, but Granite rises to 0.56 (mid-table) | Soften: say "Qwen3-1.7B does worst" |

## New: combining verifiers (Table 6, Figure 8)

All ensembles are fitted on RAGTruth validation only. Each is compared with the verifier
that has the best validation AUROC (Bespoke, 4-bit). Significance is Holm-corrected over
all 12 comparisons (4 sets × 3 methods).

| Set | Best single (chosen on validation) | Stacked | Gain [95% CI] | Significant after Holm? |
| --- | --- | --- | --- | --- |
| RAGTruth test | 0.897 | 0.911 | +0.015 [+0.001, +0.029] | No (p = 0.17) |
| HaluEval, output labels | 0.663 | 0.698 | +0.034 [+0.018, +0.050] | Yes (p = 0.012) |
| HaluEval, exact labels | 0.794 | 0.819 | +0.025 [+0.009, +0.042] | Yes (p = 0.036) |
| FaithBench | 0.658 | 0.696 | +0.038 [+0.011, +0.065] | No (p = 0.056) |

The one-per-family ensemble also gains significantly on both HaluEval sets (+0.029 and
+0.037). On exact-label HaluEval, though, every ensemble stays below the best single verifier
for that set (DeBERTa-base long NLI, 0.854). That verifier could only be picked with the test
labels.

**Suggested wording:** *"Combining verifiers protects against a poor in-domain choice: the
model that is best on RAGTruth validation transfers poorly to HaluEval, and a stacked
ensemble recovers 0.025–0.034 AUROC there. Ensembles do not beat the best verifier for a
given domain, and their gains on RAGTruth and FaithBench are not significant after
correction."* Keep this a secondary result, not a headline.

## Confirmatory run (Table 5, Figure 7)

The 10 verifiers were fixed before this run. The samples are larger than the screening ones
and contain them. HaluEval with output-level labels stays at 400 + 400.

| Set (sample) | Best fair verifier, AUROC [95% CI] | Tied with it (Holm) | Median interval half-width |
| --- | --- | --- | --- |
| RAGTruth test (1,454 + 1,500) | Bespoke-MiniCheck-7B (4-bit), 0.896 [0.885, 0.908] | none: FactCG (0.875) is now significantly below | ±0.015 |
| HaluEval, exact labels (1,000 + 1,000) | DeBERTa-base long NLI, 0.860 [0.843, 0.875] | FactCG-DeBERTa (0.851) | ±0.022 |
| FaithBench (664 + 700) | FactCG-DeBERTa, 0.687 [0.659, 0.716] | none; word-overlap baseline 0.606 | ±0.030 |
| HaluEval, output labels (400 + 400) | DeBERTa-v3-large zeroshot, 0.721 | 3 others | ±0.037 |

The screening conclusions hold. With the narrower intervals, each set now has one or two
clear leaders, and each is a different model. This supports the paper's point that no
single verifier is best across domains.

## Section 6.2: limitations, now addressed

| Limitation in v1 | Status |
| --- | --- |
| "Differences of a few points … are within sampling noise; confidence intervals … should be added" | **Done.** 95% intervals are on every number. At 400 + 400 the median half-width of AUROC is ±0.031 (RAGTruth), ±0.037 (HaluEval), ±0.034 (exact labels) and ±0.040 (FaithBench). Comparisons with the best verifier use a paired bootstrap with Holm correction. Figure 4 shows the intervals |
| Rule labels "have not yet been verified against human judgement" | **In progress: 1 of 200 labelled.** The blind audit tool and the fixed sample of 200 sentences are ready, and the labelling is yours to do. The local Llama tagger over-labels ENTITY, so it is excluded |
| "Part of the cross-domain drop may therefore reflect label noise" | **Confirmed for HaluEval** (Figure 6): with exact labels, AUROC rises for 25 of 26 verifiers, by a median of 0.107. **Not the explanation for FaithBench**, whose labels are human |
| LLM-AggreFact not available | Still needs `hf auth login`. FaithBench has been added as the second human-labelled domain |
| Bespoke-MiniCheck-7B and an API judge not run | Bespoke (4-bit) and a local 8B judge were run. The bf16 Bespoke job on a Hugging Face GPU is ready and needs a login. A frontier API judge still needs a key |
| Sample size | **Done.** All verifiers at 400 + 400, and the 10 pre-specified verifiers on every unsupported RAGTruth test sentence (1,454 + 1,500), 1,000 + 1,000 exact-label HaluEval and every unsupported FaithBench sentence (664 + 700). The GPU jobs would add the complete test sets |

## Items outside the results (also highlighted)

- Author email: `youremail@chosun.kr` is a placeholder.
- "Available in the authors' repository" needs the repository URL.
- Check the bibliographic details of [11] (LettuceDetect) and [37] (page numbers).

## Which file replaces what

| In v1 | Revised file (in `paper/`) |
| --- | --- |
| Table 1 | `tables/table1_evaluation_sets.tex` |
| Table 2 | `tables/table2_verifiers.tex` |
| Table 3 | `tables/table3_detection.tex`: adds exact-label HaluEval, FaithBench, Bespoke and the Llama judge. Underlined values are tied with the best (Holm) |
| Table 4 | `tables/table4_recall_by_error_type.tex`: adds exact-label HaluEval and FaithBench |
| Figure 4 (BA bars) | `figures/figure4_auroc.pdf`: AUROC with 95% intervals on four sets. The balanced-accuracy version is `figure4b_balanced_accuracy.pdf` |
| Figure 5 | `figures/figure5_error_types.pdf` |
| New Figure 6 | `figures/figure6_halueval_label_noise.pdf`: each verifier's HaluEval AUROC with output-level and with exact labels |
| New Table 6, Figure 8 | `tables/table6_ensembles.tex`, `figures/figure8_ensembles.pdf`: combining verifiers |
| New Table 7 | `tables/table7_improvement.tex`: v1 headline numbers next to the revised ones |
| Appendix | `tableA1_native_types` (RAGTruth's own human labels), `tableA2_typed_vs_unresolved` (matched lexical novelty), `tableA3_size`, `figureA1_native_labels`, `figureA2_size` |

The figures are drawn at their printed size: full width is 7 in, with 7.5–8 pt text. The PDF
files embed their fonts, so they stay sharp at any zoom.
