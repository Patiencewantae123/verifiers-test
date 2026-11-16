# Claims check: manuscript v1 against the revised results

Every claim the reviewer highlighted, in the paper's order, with the number it now has.
The new numbers come from run `results/01_diagnose_20261113T014418Z`, which uses the same
200 + 200 sample per set as the paper. Three things changed:

- A label-exact HaluEval set was added (items whose correct and hallucinated outputs are
  both one sentence).
- Two models are now scored: Bespoke-MiniCheck-7B (as a 4-bit build) and a local
  Llama-3.1-8B judge.
- Every number has a bootstrap interval.

"Fair" means not trained on RAGTruth, which excludes the two LettuceDetect models, as in the
paper. There are now 24 fair verifiers, not 22.

All values are in `paper/section_numbers.json`, and the tables and figures are in `paper/`.
A 400 + 400 run of every verifier, and a confirmatory run on larger samples, are under way.
When they finish, `py scripts/03_paper.py` regenerates every number here.

**Verdicts:**

- **Holds:** the claim stands as written.
- **Revise:** the number or the conclusion changes.
- **Soften:** the direction holds, but the wording is too strong.
- **Done:** a stated limitation has been addressed.

## Abstract and the three findings

| Claim in v1 | v1 value | Now | Verdict |
| --- | --- | --- | --- |
| Fair verifiers' mean BA falls from RAGTruth to HaluEval | 0.695 → 0.599 | Output-level labels: 0.699 → 0.603. **Exact labels: 0.699 → 0.707** | Revise |
| "AUROC falls by a similar 0.123, so the loss is in ranking" | −0.123 | Output-level: −0.123 (reproduced). **Exact labels: −0.008** | Revise |
| "Parameter count does not predict accuracy" (Spearman ρ, size vs BA) | 0.15 (RAGTruth), 0.02 (HaluEval) | 0.19 (p = 0.37), 0.18 (p = 0.39), 0.09 on exact labels (p = 0.67); n = 24 | Soften |
| A 184M long-context NLI model ranks best on HaluEval | AUROC 0.710 | Still first on exact labels: 0.855 [0.815, 0.890], but statistically tied with FactCG (0.836) and Granite Guardian (0.821) | Holds, with a tie |
| Rule-typed errors are caught at median recall 0.80–0.94, unresolved ones at a mean of 0.71 / 0.54 | as stated | RAGTruth: 0.91 / 0.87 vs 0.70. HaluEval: 0.80 / 0.94 vs 0.54. Exact labels: 1.00 / 0.95 vs 0.61 | Holds |
| "Argue for verification layers that target relational and semantic errors" | — | The typed-vs-unresolved gap survives exact labels (0.94 vs 0.61). On RAGTruth it also survives at matched lexical novelty, so it is not only circular | Holds |

**Suggested new finding 1:** *"With HaluEval's output-level labels, the mean AUROC of
fair verifiers falls by 0.123 from RAGTruth, as in earlier work. On HaluEval items whose
labels are exact at the sentence level, it falls by only 0.008 and mean BA rises by 0.007,
so most of the apparent cross-domain loss comes from labelling every sentence of a
hallucinated output as unsupported."*

Caveat to state in the paper: the exact set contains only QA and dialogue, because
HaluEval summaries are never one sentence. Whether the low recall on summaries (median
0.42) is label noise or harder content is settled by the human audit. The audit includes 50
sentences from multi-sentence HaluEval outputs, and asks for each whether it is really
unsupported.

## Section 4: setup

| Text in v1 | Now | Verdict |
| --- | --- | --- |
| "Bespoke-MiniCheck-7B requires a CUDA GPU" | Scored as a 4-bit (Q4_K_M) build through Ollama on CPU. Say that it is not the bf16 reference model | Revise |
| "The API LLM judge requires credentials that were not configured" | A local Llama-3.1-8B judge was scored with the same prompt | Revise |
| Sampling: "200 supported and 200 unsupported" | Unchanged for these numbers. A 400 + 400 run of all verifiers is under way; samples are nested, so 200 ⊂ 400 | Update later |
| "Python 3.10 … transformers ≥ 4.48" | The runs used Python 3.14.6 and transformers 5.21 | Revise (fact check) |
| Table 1 | `tables/table1_evaluation_sets.tex` adds the exact-label HaluEval row (26,098 sentences, 13,049 unsupported) | Replace |
| Table 2 | `tables/table2_verifiers.tex`: Bespoke (4-bit) and the Llama judge move to *Prompted judges* | Replace |

## Section 5.1: in-domain

| Claim in v1 | v1 value | Now | Verdict |
| --- | --- | --- | --- |
| MiniCheck-DeBERTa has the best BA | 0.787 | Bespoke-MiniCheck-7B (4-bit): **0.807** [0.770, 0.845]. Seven verifiers are tied with it | Revise |
| FactCG-DeBERTa has the best AUROC | 0.887 | Bespoke (4-bit): **0.902** [0.873, 0.930]. FactCG is statistically tied | Revise |
| LettuceDetect BA (trained on RAGTruth) | 0.853, 0.877 | 0.852, 0.877 | Holds |
| CrossEncoder and Qwen2.5-0.5B are close to chance | AUROC 0.534, 0.578 | 0.534, 0.578 | Holds |

## Section 5.2: transfer to an unseen domain

| Claim in v1 | v1 value | Now | Verdict |
| --- | --- | --- | --- |
| "Every verifier loses accuracy on HaluEval" | 22/22 | Output-level: 24/24. **Exact labels: 10/24** | Revise |
| "The loss is mainly a ranking failure" | — | Only with output-level labels, as above | Revise |
| Spearman of BA between the two sets | 0.67 (p < 0.001) | Output-level 0.61 (p = 0.002); exact 0.38 (p = 0.06) | Revise |
| "Long-context binary-entailment models transfer best" (lose 0.095–0.103) | — | Exact labels: DeBERTa-base long NLI −0.042 (it gains), ModernBERT −0.003, DeBERTa-v3-large zeroshot +0.030. Still the smallest changes | Holds |
| Grounding classifiers lose about twice as much (≈0.21) | 0.21 | Exact: FactCG 0.052, MiniCheck-RoBERTa 0.081, MiniCheck-Flan-T5 0.098, MiniCheck-DeBERTa 0.124 | Soften |
| LettuceDetect drops most (0.29–0.30), "which shows how quickly in-domain training overfits" | 0.29–0.30 | Exact: LettuceDetect-large 0.198 (still the largest), LettuceDetect v2 0.088 | Soften |

## Section 5.3: model size and cost

| Claim in v1 | v1 value | Now | Verdict |
| --- | --- | --- | --- |
| "Parameter count does not predict accuracy" | ρ 0.15 / 0.02 | ρ 0.19 / 0.18 / 0.09, all p > 0.3, n = 24. The 95% interval over models spans roughly −0.3 to +0.45, so the data cannot rule out a moderate effect | Soften |
| The two largest models rank 15th and 16th of 22 on RAGTruth BA | Granite, Qwen3-1.7B | The largest are now Llama-3.1-8B (17th of 24) and Bespoke 7.7B (**1st**). Granite is 16th | Revise |
| "Mid-sized encoders … offer the best accuracy per unit of compute" | — | DeBERTa-base long NLI (184M, 1.1 sentences/s) leads exact-label HaluEval; Bespoke 7.7B leads RAGTruth at 0.1 sentences/s on CPU | Holds |

Suggested wording: *"Within 59M to 8B parameters we find no reliable monotonic relation
between size and accuracy (Spearman ρ ≤ 0.19, p > 0.3, 24 verifiers). The largest grounding
judge, Bespoke-MiniCheck-7B, leads in domain but not on unseen data, where a 184M
long-context NLI model is statistically tied for first."*

## Section 5.4: error types

| Claim in v1 | v1 value | Now | Verdict |
| --- | --- | --- | --- |
| "No sentence met the MULTI_PASSAGE rule" | 0 | 0 in all three sets | Holds |
| Share of unsupported sentences that no rule types | 81.0% / 74.5% | 81.0% / 74.5%; 54.0% on exact labels | Holds; add the third set |
| "Surface errors are largely solved" | 0.93 / 0.87 (RAGTruth) | Medians 0.91 / 0.87; exact labels 1.00 / 0.95 | Holds |
| Mean recall on UNRESOLVED | 0.71 / 0.54 | 0.70 / 0.54; **0.61 on exact labels** | Holds |
| 19 of 22 catch ≥80% of ENTITY errors; only the two near-chance models catch >70% of UNRESOLVED | 19/22; 2 | Output-level: 24/24; 3 (CrossEncoder, Qwen2.5-0.5B, RoBERTa-large MNLI). Exact labels: 24/24; 2 (FactCG 0.83, ALBERT-VitaminC 0.80) | Revise: on exact labels an accurate verifier (FactCG) does recover most unresolved errors |
| "Larger judges do worst on this class" (Granite 20%, Qwen3-1.7B 24%) | 0.20 / 0.24 | Output-level 0.20 / 0.24; exact 0.39 / 0.32, still the lowest | Holds |

## Section 6.2: limitations, now addressed

| Limitation in v1 | Status |
| --- | --- |
| "Differences of a few points … are within sampling noise; confidence intervals … should be added" | **Done.** 95% intervals are on every number. The median half-width is ±0.045 AUROC on RAGTruth and ±0.048 on exact-label HaluEval. Comparisons with the best verifier use a paired bootstrap with Holm correction. Figure 4 now shows the intervals |
| Rule labels "have not yet verified against human judgement" | **In progress.** A blind audit tool (`app.py`) and a fixed stratified sample of 200 sentences are ready. The labelling is yours to do. The local Llama tagger was checked and over-labels ENTITY, so it is excluded |
| "Part of the cross-domain drop may therefore reflect label noise" | **Confirmed.** It is now a main result (Figure 6) |
| LLM-AggreFact not available | Still needs `hf auth login`. **FaithBench** (human span labels, 10 LLMs, 3,057 sentences) is added as the second human-labelled domain. Its scores arrive with the 400 + 400 run |
| Bespoke-MiniCheck-7B and an API judge not run | Bespoke (4-bit) and a local 8B judge were run. A frontier API judge still needs a key |
| Sample size | A 400 + 400 run of all verifiers and a confirmatory run of 10 verifiers on up to all 1,454 unsupported RAGTruth test sentences are under way |

## Items outside the results (also highlighted)

- Author email: `youremail@chosun.kr` is a placeholder.
- "Available in the authors' repository" needs the repository URL.
- Check the bibliographic details of [11] (LettuceDetect) and [37] (page numbers).

## Which file replaces what

| In v1 | Revised file (in `paper/`) |
| --- | --- |
| Table 1 | `tables/table1_evaluation_sets.tex` |
| Table 2 | `tables/table2_verifiers.tex` |
| Table 3 | `tables/table3_detection.tex`: adds exact-label HaluEval, Bespoke and the Llama judge. Underlined values are tied with the best (Holm) |
| Table 4 | `tables/table4_recall_by_error_type.tex`: adds exact-label HaluEval |
| Figure 4 (BA bars) | `figures/figure4_auroc.pdf`: AUROC with 95% intervals on three sets. The balanced-accuracy version is `figure4b_balanced_accuracy.pdf` |
| Figure 5 | `figures/figure5_error_types.pdf` |
| New Figure 6 | `figures/figure6_halueval_label_noise.pdf`: each verifier's HaluEval AUROC with output-level and with exact labels |
| Appendix | `tableA1_native_types` (RAGTruth's own human labels), `tableA2_typed_vs_unresolved` (matched lexical novelty), `tableA3_size`, `figureA1_native_labels`, `figureA2_size` |

The figures are drawn at their printed size: full width is 7 in, with 7.5–8 pt text. The PDF
files embed their fonts, so they stay sharp at any zoom.
