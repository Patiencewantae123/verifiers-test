# Results in the paper

This file holds the results of the revised paper and its Supplementary Materials (version of 25 December 2026), with the same table and figure numbers. Numbers that start with S are in the Supplementary Materials.

To read it with formatted tables in VS Code, open the file and press Ctrl+Shift+V.

## Where the results come from

- **Current results:** the scripts are in `revision_round2/`, and their saved outputs are in `revision_round2/results/`.
- **First run:** items marked "First run" use the published scores and tables, which are in `outputs/` and `paper/tables/`. These numbers did not change.
- **Older files:** the other tables and figures in `paper/` and `outputs/`, and the folder `analysis_scripts/`, belong to earlier versions. Their table numbers, and some of their values, differ from the current paper.

## Check against the paper

- **Result: no number in the tables differs from the saved results.** In 29 tables, every number was compared with the saved results.
- Tables 1, S2, S16, S20 and S21 hold no computed results.
- Nine figures were drawn again from the scripts and have the same content. Figures 5 and S5 are the original files of the first run.
- The verifiers were not run again. The check uses their saved scores.

## Not included yet

The files with a rule label for each single sentence, the labelling material and the sentences of Table S16 are left out. They will be added when the human check of the labels is finished.

## Contents

**Paper**

- [Table 1](#table-1): Earlier evaluations of faithfulness metrics and hallucination detectors, as described in the cited papers, and this study
- [Table 2](#table-2): Evaluation sets after sentence segmentation
- [Table 3](#table-3): The 27 scored verifier configurations by kind (parameters in parentheses)
- [Table 4](#table-4): Screening run (400 unsupported + 400 supported sentences per set), sorted by RAGTruth balanced accuracy (BA)
- [Table 5](#table-5): Expanded evaluation
- [Table 6](#table-6): Balanced accuracy with the RAGTruth-validation threshold and with a threshold re-estimated inside each set
- [Table 7](#table-7): Agreement of the ranking on RAGTruth with the ranking on each other set (screening run)
- [Table 8](#table-8): Recall by rule-based label at the tuned threshold (sentence counts in parentheses; screening run)
- [Table 9](#table-9): Two comparisons of complete judge configurations (screening run, all 4-bit)
- [Table 10](#table-10): Expanded evaluation reweighted to each set's natural rate of unsupported sentences (Equations (5) and (6))
- [Table 11](#table-11): Combining verifiers
- [Figure 1](#figure-1): Diagnostic framework on an illustrative example
- [Figure 2](#figure-2): Verifier architectures
- [Figure 3](#figure-3): AUROC of every verifier and both baselines on the four test sets (screening run, 400 + 400 sentences per set)
- [Figure 4](#figure-4): HaluEval with output-level and exact labels (screening run, 25 verifiers not trained on RAGTruth)
- [Figure 5](#figure-5): Error types assigned by the rule-based tagger to the 400 evaluated unsupported sentences of each set (screening run)
- [Figure 6](#figure-6): Precision and recall in the expanded evaluation

**Supplementary Materials**

- [Table S1](#table-s1): Independent units behind each sample
- [Table S2](#table-s2): Which configurations enter which analysis
- [Table S3](#table-s3): AUROC on HaluEval with exact labels (expanded evaluation) over all sentence pairs, over pairs from the same task, and over pairs from the same task with nearly the same length
- [Table S4](#table-s4): Main AUROC contrasts of the expanded evaluation
- [Table S5](#table-s5): Mean AUROC change from RAGTruth for fixed panels of verifiers, with 95% intervals from resampling source documents
- [Table S6](#table-s6): Expanded evaluation restricted to material that the screening sample did not contain
- [Table S7](#table-s7): Gain in balanced accuracy from re-estimating the threshold inside each set, by verifier (screening run)
- [Table S8](#table-s8): Model size and AUROC (screening run)
- [Table S9](#table-s9): Sentence length
- [Table S10](#table-s10): Characteristics of the test sets by task, over all sentences, and mean AUROC of the 25 fair verifiers (screening run; 95% interval over source passages)
- [Table S11](#table-s11): Aggregation rules on re-scored sentences with multi-chunk evidence
- [Table S12](#table-s12): Labels that the rule-based tagger gives to the unsupported sentences
- [Table S13](#table-s13): Recall on rule-typed and unresolved unsupported sentences within bins of lexical novelty (share of content words absent from the evidence), over the nine verifiers not trained on RAGTruth (expanded evaluation)
- [Table S14](#table-s14): Validity of the tagger's rules on all sentences of the two sets with human spans
- [Table S15](#table-s15): Profile of rule-typed and UNRESOLVED unsupported sentences (expanded evaluation)
- [Table S16](#table-s16): Eight UNRESOLVED sentences of the RAGTruth test set, drawn at random with a fixed seed from those of up to 26 words that at least seven of the nine verifiers flag (caught) or at most two flag (missed), one per document
- [Table S17](#table-s17): Precision at eight assumed rates of unsupported sentences and four operating points, for the two verifiers with the highest AUROC on RAGTruth and FaithBench (expanded evaluation)
- [Table S18](#table-s18): Sensitivity to the weight w on TPR in Equation (S5)
- [Table S19](#table-s19): Detection at a false-positive rate of 5%, with the threshold set on each test set itself (expanded evaluation; 95% intervals over source passages), and the false-positive rate that results when the RAGTruth threshold for 5% is transferred
- [Table S20](#table-s20): Evidence failures, the behaviour of a verifier that judges support correctly, and checks that would address each failure
- [Table S21](#table-s21): Prompts of the LLM judges
- [Table S22](#table-s22): Model identifiers, revisions and tuned thresholds
- [Table S23](#table-s23): Released scores against scores from the original implementations, on the same 50 sentences for each verifier (10 from each RAGTruth task, exact-label HaluEval and FaithBench)
- [Figure S1](#figure-s1): Model size against AUROC in the screening run, for the 24 distinct models not trained on RAGTruth
- [Figure S2](#figure-s2): Sentence length on the four test sets
- [Figure S3](#figure-s3): Recall on entirely hallucinated sentences minus recall on partially hallucinated ones, by verifier, at the RAGTruth-tuned threshold (expanded evaluation)
- [Figure S4](#figure-s4): Evidence aggregation
- [Figure S5](#figure-s5): Recall by the datasets' own human span labels at the tuned threshold for the verifiers of the expanded evaluation and the lexical baseline

## Paper

### Table 1

Earlier evaluations of faithfulness metrics and hallucination detectors, as described in the cited papers, and this study. Thr.: how the decision threshold is chosen. Tests: statistical comparison of detectors. Error types: whether detection is broken down by type of error.

| Study | Detectors | Test sets | Label unit | Thr. | Tests | Error types |
| --- | --- | --- | --- | --- | --- | --- |
| FRANK | 9 metrics | 2 | Summary sentence, 3 crowd annotators | None (correlation with labels) | Partial correlation, Williams test | Yes, human typology |
| SummaC | 8 methods | 6 | Summary | Per set, on validation data | Bootstrap, Bonferroni | No |
| AggreFact | 9 metrics | 9 | Summary | Per set and model group, or one | Paired bootstrap, 95% CI | Yes, intrinsic or extrinsic, noun phrase or predicate |
| MiniCheck / LLM-AggreFact | 10 specialised, 8 LLMs | 10 | Claim (sentence) | Fixed at 0.5; tuned in an appendix | Paired bootstrap | No |
| FaithBench | 12 detectors | 1 | Human spans, pooled to the summary | Not stated | None | No |
| FaithJudge | 7 fine-tuned, 6 LLMs | 4 | Response | Not stated | None | No |
| TRIVIA+ | 5 detectors | 4 | Sentence, pooled to the response | Maximum F1 | Fisher's exact test | Contradicted or not mentioned |
| OpenHalDet | 16 detectors | 17 | Response, labelled by an LLM | None (AUROC) | None | No |
| This study | 27 configurations and 2 baselines | 4 (3 sources) | Sentence, from human spans on RAGTruth and FaithBench | One per verifier, on RAGTruth validation; re-estimated in each set | Document-cluster bootstrap, Holm, multiple comparisons with the best | Rule-based indicators and the sets' own span labels |

Source: No script computes it. Description of the cited papers, written by hand.

Check: Not a result; nothing to compare.

### Table 2

Evaluation sets after sentence segmentation. Sample sizes are unsupported + supported sentences; each expanded sample contains the screening sample.

| Set | Role | Tasks | Sentences | Unsupported | Screening | Expanded |
| --- | --- | --- | --- | --- | --- | --- |
| RAGTruth validation | threshold tuning | QA, data-to-text, summary | 11,655 | 1,036 (8.9%) | 400 + 400 | 500 + 500 |
| RAGTruth test | in-domain test | QA, data-to-text, summary | 18,919 | 1,454 (7.7%) | 400 + 400 | 1,454 + 1,500 |
| HaluEval | unseen domain, output-level labels | QA, dialogue, summary | 127,426 | 63,332 (49.7%) | 400 + 400 | 400 + 400 |
| HaluEval one-sentence outputs | unseen domain, exact sentence labels | QA, dialogue (44 summary sentences) | 26,098 | 13,049 (50.0%) | 400 + 400 | 1,000 + 1,000 |
| FaithBench | second human-labelled domain | news summaries, 10 LLMs | 3,057 | 664 (21.7%) | 400 + 400 | 664 + 700 |

Source: **First run** (published scores, unchanged). `paper/tables/table1_evaluation_sets.csv`, `outputs/results/data_summary.md`, `revision_round2/results/results.json`. The words in the Tasks column were edited for the paper.

Check: All counts equal the saved files.

### Table 3

The 27 scored verifier configurations by kind (parameters in parentheses). † Trained on RAGTruth; excluded from averages and "fair" comparisons. ‡ Added after the main results were known.

| Kind | Verifiers |
| --- | --- |
| Zero-shot NLI, 3-way | RoBERTa-large MNLI (356M); RoBERTa-large ANLI (355M); BART-large MNLI (407M); DeBERTa-v3-base NLI (184M); DeBERTa-v3-large NLI (435M); DeBERTa-base long NLI (184M); CrossEncoder DeBERTa-v3-base (184M) |
| Binary entailment | DeBERTa-v3-large zeroshot v2 (435M); ModernBERT-large zeroshot v2 (396M); BGE-M3 zeroshot v2 (568M) |
| Fact verification | ALBERT-xlarge VitaminC (59M), used as in SummaC |
| Grounding classifiers | HHEM-2.1-Open (110M); AlignScore-base (125M); AlignScore-large (355M); MiniCheck-RoBERTa (355M); MiniCheck-DeBERTa (435M); MiniCheck-Flan-T5 (783M); FactCG-DeBERTa (435M) |
| Token-level detectors† | LettuceDetect v2 (308M); LettuceDetect-large (396M) |
| Prompted judges | Qwen2.5-0.5B (494M); Qwen3-0.6B (752M); Qwen3-1.7B (2.0B); Granite Guardian 3.2 (3.3B); Bespoke-MiniCheck-7B, 4-bit (7.7B); Llama-3.1-8B, 4-bit, typed probability (8.0B); Llama-3.1-8B, 4-bit, P(Yes)‡ (8.0B) |
| Reference | Lexical novelty baseline: share of the sentence's content words absent from the evidence; length baseline: number of words |

Source: **First run** (published scores, unchanged). `outputs/merged/screening_verifiers.csv`.

Check: All parameter counts equal the saved file.

### Table 4

Screening run (400 unsupported + 400 supported sentences per set), sorted by RAGTruth balanced accuracy (BA). Bold: highest value among the 25 verifiers not trained on RAGTruth; underlined AUROC: cannot be excluded as the best at the 95% level (multiple comparisons with the best, bootstrap over source documents). Figure 3 shows the intervals. Drop: RAGTruth AUROC minus exact-label HaluEval AUROC. Sent./s: CPU throughput on RAGTruth, including model loading (Section 4). † Trained on RAGTruth.

| Verifier | Params | RAGTruth test: BA | RAGTruth test: AUROC | HaluEval (output): BA | HaluEval (output): AUROC | HaluEval (exact): BA | HaluEval (exact): AUROC | FaithBench: BA | FaithBench: AUROC | Drop | Sent./s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LettuceDetect-large† | 396M | 0.871 | 0.918 | 0.587 | 0.619 | 0.659 | 0.731 | 0.598 | 0.661 | 0.187 | 1.0 |
| LettuceDetect v2† | 308M | 0.851 | 0.906 | 0.586 | 0.627 | 0.703 | 0.799 | 0.629 | 0.711 | 0.107 | 2.5 |
| Bespoke-MiniCheck-7B (4-bit) | 7.7B | **0.816** | **0.897** | 0.639 | 0.663 | 0.768 | 0.794 | 0.575 | <u>0.658</u> | 0.103 | 0.4 |
| FactCG-DeBERTa | 435M | 0.779 | <u>0.884</u> | **0.661** | <u>0.693</u> | **0.800** | <u>0.846</u> | **0.626** | **0.671** | 0.038 | 0.5 |
| MiniCheck-Flan-T5 | 783M | 0.778 | 0.855 | 0.625 | 0.645 | 0.757 | 0.763 | 0.560 | 0.597 | 0.092 | 0.6 |
| MiniCheck-DeBERTa | 435M | 0.778 | 0.848 | 0.630 | 0.662 | 0.706 | 0.726 | 0.579 | <u>0.614</u> | 0.122 | 0.7 |
| MiniCheck-RoBERTa | 355M | 0.765 | 0.826 | 0.641 | 0.677 | 0.716 | 0.763 | 0.597 | <u>0.662</u> | 0.063 | 1.3 |
| Llama-3.1-8B P(Yes) (4-bit) | 8.0B | 0.754 | 0.818 | 0.620 | <u>0.684</u> | 0.663 | <u>0.833</u> | 0.609 | <u>0.641</u> | -0.015 | 0.2 |
| DeBERTa-base long NLI | 184M | 0.750 | 0.809 | 0.632 | <u>0.699</u> | 0.772 | **0.854** | 0.557 | 0.588 | -0.045 | 1.4 |
| DeBERTa-v3-large zeroshot v2 | 435M | 0.739 | 0.803 | 0.659 | **0.721** | 0.753 | 0.787 | 0.549 | <u>0.603</u> | 0.016 | 0.8 |
| HHEM-2.1-Open | 110M | 0.738 | 0.811 | 0.607 | 0.633 | 0.717 | 0.719 | 0.585 | <u>0.639</u> | 0.093 | 1.7 |
| DeBERTa-v3-large NLI | 435M | 0.736 | 0.807 | 0.660 | <u>0.690</u> | 0.763 | 0.804 | 0.540 | 0.577 | 0.003 | 0.7 |
| ModernBERT-large zeroshot v2 | 396M | 0.728 | 0.787 | 0.657 | <u>0.698</u> | 0.775 | 0.797 | 0.550 | <u>0.613</u> | -0.010 | 1.0 |
| Granite Guardian 3.2 | 3.3B | 0.719 | 0.780 | 0.610 | 0.645 | 0.767 | <u>0.837</u> | 0.509 | 0.507 | -0.058 | 0.2 |
| ALBERT-xlarge VitaminC | 59M | 0.716 | 0.788 | 0.607 | 0.630 | 0.725 | 0.761 | 0.544 | 0.590 | 0.027 | 0.3 |
| BGE-M3 zeroshot v2 | 568M | 0.705 | 0.767 | 0.601 | 0.664 | 0.750 | 0.773 | 0.566 | <u>0.628</u> | -0.006 | 0.9 |
| AlignScore-large | 355M | 0.698 | 0.768 | 0.645 | <u>0.685</u> | 0.751 | 0.791 | 0.554 | 0.576 | -0.023 | 1.3 |
| Qwen3-0.6B judge | 752M | 0.696 | 0.771 | 0.568 | 0.592 | 0.661 | 0.761 | 0.559 | 0.577 | 0.010 | 0.6 |
| AlignScore-base | 125M | 0.690 | 0.757 | 0.644 | 0.671 | 0.746 | 0.770 | 0.544 | 0.594 | -0.013 | 4.3 |
| DeBERTa-v3-base NLI | 184M | 0.675 | 0.732 | 0.607 | 0.645 | 0.685 | 0.746 | 0.521 | 0.536 | -0.015 | 2.1 |
| RoBERTa-large ANLI | 355M | 0.667 | 0.736 | 0.621 | 0.658 | 0.750 | 0.766 | 0.532 | 0.534 | -0.029 | 1.3 |
| BART-large MNLI | 407M | 0.667 | 0.712 | 0.576 | 0.621 | 0.561 | 0.715 | 0.501 | 0.525 | -0.003 | 0.9 |
| Llama-3.1-8B typed (4-bit) | 8.0B | 0.650 | 0.653 | 0.660 | <u>0.686</u> | 0.770 | 0.793 | 0.571 | 0.568 | -0.139 | 0.1 |
| Qwen3-1.7B judge | 2.0B | 0.650 | 0.728 | 0.624 | 0.635 | 0.698 | 0.755 | 0.530 | 0.545 | -0.026 | 0.3 |
| RoBERTa-large MNLI | 356M | 0.601 | 0.635 | 0.586 | 0.635 | 0.734 | 0.722 | 0.489 | 0.490 | -0.086 | 1.2 |
| Qwen2.5-0.5B judge | 494M | 0.571 | 0.600 | 0.487 | 0.499 | 0.465 | 0.545 | 0.466 | 0.471 | 0.055 | 0.9 |
| CrossEncoder DeBERTa-v3-base | 184M | 0.540 | 0.557 | 0.518 | 0.586 | 0.459 | 0.551 | 0.510 | 0.496 | 0.007 | 2.0 |

Source: **First run** (published scores, unchanged). BA and throughput: `outputs/results/metrics.csv`. AUROC and the bold and underlined marks: `revision_round2/r2_uncertainty.py`, `revision_round2/results/r2_uncertainty.json`.

Check: All BA, AUROC, drop and throughput values equal the saved results.

### Table 5

Expanded evaluation: AUROC with 95% intervals from resampling source documents, and BA at the RAGTruth-validation threshold. Samples: RAGTruth 1454 + 1500 sentences (444 documents), HaluEval (exact labels) 1000 + 1000 (1929), FaithBench 664 + 700 (75). Bold: highest among the nine verifiers not trained on RAGTruth; underlined: cannot be excluded as the best at the 95% level (multiple comparisons with the best). † Trained on RAGTruth.

| Verifier | RAGTruth test: AUROC [95% CI] | RAGTruth test: BA | HaluEval (exact): AUROC [95% CI] | HaluEval (exact): BA | FaithBench: AUROC [95% CI] | FaithBench: BA |
| --- | --- | --- | --- | --- | --- | --- |
| FactCG-DeBERTa | 0.875 [0.856, 0.892] | 0.798 | <u>0.851 [0.833, 0.868]</u> | 0.807 | **0.687 [0.639, 0.735]** | 0.596 |
| Bespoke-MiniCheck-7B (4-bit) | **0.896 [0.875, 0.912]** | 0.815 | 0.789 [0.769, 0.810] | 0.771 | <u>0.638 [0.596, 0.680]</u> | 0.562 |
| LettuceDetect-large† | 0.918 [0.896, 0.936] | 0.848 | 0.724 [0.702, 0.746] | 0.658 | 0.668 [0.627, 0.708] | 0.596 |
| DeBERTa-base long NLI | 0.809 [0.786, 0.830] | 0.739 | **0.860 [0.844, 0.875]** | 0.778 | 0.584 [0.531, 0.640] | 0.556 |
| MiniCheck-Flan-T5 | 0.842 [0.818, 0.863] | 0.776 | 0.763 [0.741, 0.784] | 0.746 | 0.611 [0.570, 0.654] | 0.542 |
| ModernBERT-large zeroshot v2 | 0.797 [0.776, 0.817] | 0.717 | 0.807 [0.787, 0.827] | 0.771 | 0.602 [0.565, 0.639] | 0.547 |
| DeBERTa-v3-large zeroshot v2 | 0.795 [0.774, 0.816] | 0.730 | 0.797 [0.776, 0.818] | 0.756 | 0.610 [0.570, 0.651] | 0.551 |
| MiniCheck-DeBERTa | 0.835 [0.816, 0.853] | 0.770 | 0.732 [0.710, 0.754] | 0.714 | 0.617 [0.575, 0.662] | 0.581 |
| HHEM-2.1-Open | 0.808 [0.788, 0.829] | 0.726 | 0.714 [0.691, 0.738] | 0.709 | <u>0.630 [0.584, 0.676]</u> | 0.579 |
| AlignScore-large | 0.781 [0.757, 0.803] | 0.726 | 0.788 [0.768, 0.808] | 0.756 | 0.580 [0.544, 0.617] | 0.558 |
| Lexical novelty baseline | 0.697 [0.674, 0.719] | 0.653 | 0.725 [0.703, 0.746] | 0.549 | 0.606 [0.563, 0.649] | 0.520 |
| Length-only baseline | 0.504 [0.479, 0.529] | – | 0.878 [0.862, 0.894] | – | 0.581 [0.547, 0.616] | – |

Source: `revision_round2/r2_uncertainty.py`, `revision_round2/results/r2_uncertainty.json`. BA is from the **first run**: `outputs/merged/confirmatory_all_sets.csv` (entered by hand in `tables_round2.py`).

Check: Every AUROC and interval equals the saved result, and all 30 BA values were computed again from the scores.

### Table 6

Balanced accuracy with the RAGTruth-validation threshold and with a threshold re-estimated inside each set. The re-estimated threshold is the best of all distinct score boundaries on one half of the source documents and is scored on the other half (25 random halvings, both directions). Gain: re-estimated minus RAGTruth threshold. Holm: verifiers with a significant gain after correction over all verifiers and sets of the run. Table S7 gives every verifier.

| Run | Set | n | Mean BA: RAGTruth | Mean BA: In-set | Gain: Median | Gain: IQR | Gain: >0.02 | Gain: Holm | Largest gain |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Screening | RAGTruth test | 25 | 0.704 | 0.709 | +0.002 | [-0.007, +0.011] | 3 | 0 | Qwen3-1.7B judge (+0.037) |
|  | HaluEval (output labels) | 25 | 0.616 | 0.614 | -0.009 | [-0.011, -0.001] | 4 | 0 | CrossEncoder DeBERTa-v3-base (+0.042) |
|  | HaluEval (exact labels) | 25 | 0.709 | 0.733 | +0.003 | [-0.003, +0.021] | 8 | 6 | BART-large MNLI (+0.141) |
|  | FaithBench | 25 | 0.549 | 0.557 | +0.007 | [-0.002, +0.018] | 6 | 0 | ALBERT-xlarge VitaminC (+0.038) |
| Expanded | RAGTruth test | 9 | 0.755 | 0.755 | -0.003 | [-0.004, -0.002] | 1 | 0 | ModernBERT-large zeroshot v2 (+0.021) |
|  | HaluEval (output labels) | 9 | 0.638 | 0.629 | -0.009 | [-0.011, -0.007] | 0 | 0 | FactCG-DeBERTa (-0.002) |
|  | HaluEval (exact labels) | 9 | 0.756 | 0.762 | +0.004 | [+0.001, +0.012] | 0 | 0 | DeBERTa-v3-large zeroshot v2 (+0.015) |
|  | FaithBench | 9 | 0.564 | 0.579 | +0.015 | [+0.005, +0.029] | 3 | 0 | FactCG-DeBERTa (+0.037) |

Source: `revision_round2/r2_thresholds.py`, `revision_round2/results/r2_thresholds.json`.

Check: Every number equals the saved result.

### Table 7

Agreement of the ranking on RAGTruth with the ranking on each other set (screening run): Kendall's τ_K between AUROCs, with bias-corrected 95% intervals from resampling source documents. Ceiling: median τ_K between two bootstrap replicates of the same set. RAGTruth's highest-ranked verifier is Bespoke-MiniCheck-7B.

| Verifiers | Set | τ_K | 95% CI | Ceiling | Bespoke's rank | Highest AUROC (rank on RAGTruth) | Top five shared |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 25 configurations | HaluEval (output labels) | 0.31 | [0.15, 0.44] | 0.77 | 12 | DeBERTa-v3-large zeroshot v2 (10) | 1 of 5 |
|  | HaluEval (exact labels) | 0.40 | [0.33, 0.55] | 0.83 | 7 | DeBERTa-base long NLI (8) | 1 of 5 |
|  | FaithBench | 0.65 | [0.61, 0.75] | 0.73 | 3 | FactCG-DeBERTa (2) | 3 of 5 |
| 24 distinct models | HaluEval (output labels) | 0.37 | [0.20, 0.50] | 0.78 | 11 | DeBERTa-v3-large zeroshot v2 (10) | 1 of 5 |
|  | HaluEval (exact labels) | 0.45 | [0.38, 0.59] | 0.83 | 7 | DeBERTa-base long NLI (8) | 1 of 5 |
|  | FaithBench | 0.66 | [0.60, 0.79] | 0.73 | 3 | FactCG-DeBERTa (2) | 3 of 5 |

Source: `revision_round2/r2_uncertainty.py`, `revision_round2/results/r2_uncertainty.json`.

Check: Every number equals the saved result.

### Table 8

Recall by rule-based label at the tuned threshold (sentence counts in parentheses; screening run). NEGATION (2, 7, 17 and 4 sentences) is omitted. † Trained on RAGTruth.

| Verifier | RAGTruth test: NUM (51) | RAGTruth test: ENT (27) | RAGTruth test: UNR (320) | HaluEval (output): NUM (10) | HaluEval (output): ENT (73) | HaluEval (output): UNR (310) | HaluEval (exact): NUM (47) | HaluEval (exact): ENT (138) | HaluEval (exact): UNR (198) | FaithBench: NUM (42) | FaithBench: ENT (35) | FaithBench: UNR (319) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LettuceDetect-large† | 0.98 | 0.96 | 0.78 | 0.90 | 0.95 | 0.36 | 1.00 | 0.99 | 0.58 | 0.76 | 0.66 | 0.18 |
| LettuceDetect v2† | 1.00 | 0.89 | 0.80 | 0.90 | 0.95 | 0.43 | 1.00 | 0.98 | 0.66 | 0.88 | 0.66 | 0.29 |
| Bespoke-MiniCheck-7B (4-bit) | 0.78 | 0.81 | 0.73 | 0.80 | 0.96 | 0.45 | 0.98 | 0.92 | 0.56 | 0.43 | 0.26 | 0.15 |
| FactCG-DeBERTa | 1.00 | 0.96 | 0.87 | 0.80 | 0.97 | 0.64 | 1.00 | 1.00 | 0.80 | 0.62 | 0.69 | 0.34 |
| MiniCheck-Flan-T5 | 0.96 | 0.89 | 0.80 | 0.80 | 0.93 | 0.42 | 0.91 | 0.95 | 0.53 | 0.38 | 0.46 | 0.18 |
| MiniCheck-DeBERTa | 0.96 | 0.96 | 0.80 | 0.90 | 0.96 | 0.54 | 0.98 | 0.96 | 0.63 | 0.83 | 0.51 | 0.30 |
| MiniCheck-RoBERTa | 0.94 | 0.96 | 0.72 | 0.90 | 0.97 | 0.57 | 1.00 | 0.95 | 0.66 | 0.71 | 0.43 | 0.25 |
| Llama-3.1-8B P(Yes) (4-bit) | 0.78 | 0.78 | 0.76 | 0.90 | 0.96 | 0.58 | 1.00 | 0.98 | 0.76 | 0.64 | 0.46 | 0.34 |
| DeBERTa-base long NLI | 0.90 | 0.85 | 0.79 | 0.70 | 0.90 | 0.46 | 0.89 | 0.88 | 0.57 | 0.48 | 0.34 | 0.23 |
| DeBERTa-v3-large zeroshot v2 | 0.75 | 0.74 | 0.71 | 0.80 | 0.96 | 0.58 | 0.98 | 0.92 | 0.68 | 0.33 | 0.26 | 0.21 |
| HHEM-2.1-Open | 0.96 | 0.89 | 0.68 | 0.90 | 0.96 | 0.38 | 1.00 | 0.93 | 0.46 | 0.64 | 0.46 | 0.20 |
| DeBERTa-v3-large NLI | 0.82 | 0.81 | 0.68 | 0.80 | 0.96 | 0.49 | 0.98 | 0.96 | 0.61 | 0.31 | 0.14 | 0.16 |
| ModernBERT-large zeroshot v2 | 0.92 | 0.85 | 0.72 | 1.00 | 0.97 | 0.64 | 0.98 | 0.96 | 0.67 | 0.43 | 0.40 | 0.21 |
| Granite Guardian 3.2 | 0.75 | 0.59 | 0.65 | 0.80 | 0.92 | 0.33 | 0.87 | 0.88 | 0.56 | 0.05 | 0.03 | 0.03 |
| ALBERT-xlarge VitaminC | 0.96 | 0.89 | 0.79 | 0.90 | 0.99 | 0.54 | 1.00 | 0.97 | 0.66 | 0.60 | 0.46 | 0.27 |
| BGE-M3 zeroshot v2 | 0.76 | 0.85 | 0.68 | 0.90 | 0.93 | 0.44 | 0.94 | 0.95 | 0.51 | 0.33 | 0.46 | 0.17 |
| AlignScore-large | 0.90 | 0.85 | 0.61 | 0.80 | 0.97 | 0.57 | 1.00 | 0.96 | 0.62 | 0.26 | 0.31 | 0.17 |
| Qwen3-0.6B judge | 0.92 | 0.89 | 0.74 | 0.80 | 0.97 | 0.56 | 0.98 | 0.97 | 0.63 | 0.64 | 0.43 | 0.27 |
| AlignScore-base | 0.96 | 0.96 | 0.66 | 0.90 | 0.97 | 0.61 | 1.00 | 0.95 | 0.61 | 0.45 | 0.37 | 0.25 |
| DeBERTa-v3-base NLI | 0.86 | 0.85 | 0.69 | 0.80 | 0.96 | 0.55 | 0.98 | 0.94 | 0.64 | 0.40 | 0.37 | 0.21 |
| RoBERTa-large ANLI | 0.90 | 0.89 | 0.70 | 0.80 | 0.95 | 0.61 | 0.98 | 0.91 | 0.56 | 0.14 | 0.06 | 0.17 |
| BART-large MNLI | 0.84 | 0.67 | 0.60 | 0.90 | 0.97 | 0.50 | 0.96 | 0.96 | 0.65 | 0.26 | 0.17 | 0.16 |
| Llama-3.1-8B typed (4-bit) | 0.41 | 0.59 | 0.38 | 0.90 | 0.92 | 0.54 | 0.96 | 0.91 | 0.65 | 0.21 | 0.20 | 0.23 |
| Qwen3-1.7B judge | 0.45 | 0.48 | 0.33 | 0.70 | 0.88 | 0.27 | 0.77 | 0.80 | 0.30 | 0.10 | 0.17 | 0.06 |
| RoBERTa-large MNLI | 0.76 | 0.89 | 0.71 | 1.00 | 0.97 | 0.74 | 0.98 | 0.91 | 0.49 | 0.40 | 0.26 | 0.39 |
| Qwen2.5-0.5B judge | 0.94 | 0.93 | 0.87 | 1.00 | 0.99 | 0.87 | 0.98 | 1.00 | 0.76 | 0.93 | 0.97 | 0.85 |
| CrossEncoder DeBERTa-v3-base | 0.90 | 1.00 | 0.81 | 0.90 | 0.96 | 0.85 | 1.00 | 0.96 | 0.59 | 0.62 | 0.49 | 0.40 |
| Lexical novelty baseline | 0.71 | 0.74 | 0.72 | 0.60 | 0.77 | 0.22 | 0.19 | 0.52 | 0.13 | 0.45 | 0.31 | 0.24 |

Source: **First run** (published scores, unchanged). `outputs/results/metrics.csv`; the lexical baseline: `paper/tables/table4_recall_by_error_type.csv`.

Check: All 336 recall values equal the saved results.

### Table 9

Two comparisons of complete judge configurations (screening run, all 4-bit). Left: Llama-3.1-8B with the yes/no prompt, scored by P(Yes), minus the same weights asked to write a probability in JSON; prompt, response format and scoring differ together. Right: Bespoke-MiniCheck-7B (backbone InternLM2.5-7B) minus Llama-3.1-8B P(Yes); backbone, fine-tuning and a prompt suffix differ together. 95% intervals over source documents; p Holm-corrected over eight comparisons. Distinct: number of score values (typed / P(Yes)). The P(Yes) configuration was added after the main results were known.

| Set | P(Yes) - typed (Llama-3.1-8B): Distinct | P(Yes) - typed (Llama-3.1-8B): ΔAUROC | P(Yes) - typed (Llama-3.1-8B): 95% CI | P(Yes) - typed (Llama-3.1-8B): p | Bespoke-MiniCheck-7B - Llama P(Yes): ΔAUROC | Bespoke-MiniCheck-7B - Llama P(Yes): 95% CI | Bespoke-MiniCheck-7B - Llama P(Yes): p |
| --- | --- | --- | --- | --- | --- | --- | --- |
| RAGTruth test | 6 / 800 | +0.165 | [+0.135, +0.194] | 0.002 | +0.078 | [+0.050, +0.107] | 0.002 |
| HaluEval (output labels) | 8 / 800 | -0.002 | [-0.028, +0.023] | 0.87 | -0.020 | [-0.042, +0.002] | 0.21 |
| HaluEval (exact labels) | 5 / 800 | +0.041 | [+0.020, +0.063] | 0.002 | -0.040 | [-0.060, -0.019] | 0.002 |
| FaithBench | 6 / 790 | +0.072 | [+0.027, +0.119] | 0.007 | +0.017 | [-0.019, +0.055] | 0.70 |

Source: `revision_round2/r2_uncertainty.py`, `revision_round2/results/r2_uncertainty.json`. The number of distinct scores is entered by hand in `tables_round2.py`.

Check: Every number equals the saved result; the distinct scores were counted again in `outputs/merged/screening_all_sets.csv`.

### Table 10

Expanded evaluation reweighted to each set's natural rate of unsupported sentences (Equations (5) and (6)). Precision and recall use the RAGTruth-validation threshold. Intervals: 95%, over source documents. HaluEval, whose rate of about 50% is set by its construction, is omitted. † Trained on RAGTruth.

| Verifier | RAGTruth test (7.7% unsupported): AUPRC | RAGTruth test (7.7% unsupported): Precision | RAGTruth test (7.7% unsupported): Recall | FaithBench (21.7% unsupported): AUPRC | FaithBench (21.7% unsupported): Precision | FaithBench (21.7% unsupported): Recall |
| --- | --- | --- | --- | --- | --- | --- |
| Uninformative score | 0.077 |  |  | 0.217 |  |  |
| LettuceDetect-large† | 0.678 [0.623, 0.734] | 0.46 [0.42, 0.51] | 0.77 [0.73, 0.80] | 0.393 [0.343, 0.454] | 0.46 [0.39, 0.54] | 0.29 [0.23, 0.35] |
| Bespoke-MiniCheck-7B | 0.565 [0.513, 0.622] | 0.35 [0.31, 0.38] | 0.75 [0.71, 0.78] | 0.355 [0.310, 0.412] | 0.48 [0.38, 0.60] | 0.18 [0.13, 0.22] |
| FactCG-DeBERTa | 0.431 [0.380, 0.492] | 0.26 [0.24, 0.29] | 0.78 [0.75, 0.81] | 0.399 [0.348, 0.466] | 0.52 [0.44, 0.61] | 0.26 [0.21, 0.30] |
| MiniCheck-Flan-T5 | 0.418 [0.366, 0.485] | 0.24 [0.21, 0.26] | 0.76 [0.72, 0.79] | 0.296 [0.264, 0.346] | 0.38 [0.30, 0.49] | 0.15 [0.11, 0.20] |
| HHEM-2.1-Open | 0.351 [0.309, 0.404] | 0.19 [0.17, 0.21] | 0.70 [0.66, 0.73] | 0.353 [0.305, 0.413] | 0.43 [0.35, 0.52] | 0.25 [0.20, 0.30] |
| MiniCheck-DeBERTa | 0.299 [0.264, 0.350] | 0.20 [0.18, 0.21] | 0.82 [0.78, 0.85] | 0.329 [0.287, 0.389] | 0.33 [0.28, 0.38] | 0.38 [0.32, 0.44] |
| DeBERTa-base long NLI | 0.267 [0.234, 0.315] | 0.18 [0.16, 0.19] | 0.78 [0.74, 0.81] | 0.266 [0.229, 0.359] | 0.33 [0.25, 0.45] | 0.26 [0.21, 0.32] |
| DeBERTa-v3-large zeroshot v2 | 0.228 [0.200, 0.274] | 0.19 [0.17, 0.20] | 0.72 [0.68, 0.75] | 0.314 [0.280, 0.361] | 0.33 [0.27, 0.38] | 0.24 [0.20, 0.28] |
| ModernBERT-large zeroshot v2 | 0.220 [0.194, 0.256] | 0.20 [0.18, 0.22] | 0.66 [0.62, 0.69] | 0.309 [0.274, 0.355] | 0.38 [0.31, 0.46] | 0.17 [0.14, 0.21] |
| AlignScore-large | 0.197 [0.176, 0.229] | 0.19 [0.18, 0.21] | 0.70 [0.67, 0.73] | 0.315 [0.282, 0.358] | 0.39 [0.32, 0.48] | 0.21 [0.17, 0.24] |
| Lexical novelty baseline | 0.127 [0.117, 0.140] | – | – | 0.249 [0.228, 0.275] | – | – |
| Length-only baseline | 0.075 [0.071, 0.081] | – | – | 0.258 [0.237, 0.286] | – | – |

Source: `revision_round2/r2_final.py`, `revision_round2/results/r2_final.json`.

Check: Every number equals the saved result.

### Table 11

Combining verifiers. All combinations are fitted on the RAGTruth test screening sample, because the validation scores were not stored; the RAGTruth values are cross-fitted by document, and the other three sets are unseen. Gain: AUROC of the combination minus that of Bespoke-MiniCheck-7B, with 95% interval over source documents; p_Holm is corrected over the 12 comparisons; bold: p_Holm < 0.05. Highest single: the highest AUROC of any single verifier on that set, which is known only with the set's labels. The three best are Bespoke-MiniCheck-7B, FactCG-DeBERTa and MiniCheck-Flan-T5.

| Set | Bespoke alone | Highest single | Combination | AUROC | Gain | 95% CI | p_Holm |
| --- | --- | --- | --- | --- | --- | --- | --- |
| RAGTruth test | 0.893 | 0.897 | Three best on RAGTruth, mean | 0.909 | **+0.016** | [+0.004, +0.026] | 0.026 |
|  |  |  | Stacked logistic regression | 0.913 | **+0.020** | [+0.010, +0.031] | 0.002 |
|  |  |  | One per model family, mean | 0.887 | -0.006 | [-0.020, +0.007] | 1.00 |
| HaluEval (output labels) | 0.663 | 0.721 | Three best on RAGTruth, mean | 0.677 | +0.014 | [+0.002, +0.027] | 0.16 |
|  |  |  | Stacked logistic regression | 0.688 | **+0.024** | [+0.010, +0.038] | 0.005 |
|  |  |  | One per model family, mean | 0.698 | **+0.034** | [+0.018, +0.051] | <0.001 |
| HaluEval (exact labels) | 0.794 | 0.854 | Three best on RAGTruth, mean | 0.819 | **+0.025** | [+0.010, +0.041] | 0.010 |
|  |  |  | Stacked logistic regression | 0.832 | **+0.039** | [+0.024, +0.054] | <0.001 |
|  |  |  | One per model family, mean | 0.829 | **+0.035** | [+0.018, +0.052] | <0.001 |
| FaithBench | 0.658 | 0.671 | Three best on RAGTruth, mean | 0.670 | +0.012 | [-0.017, +0.041] | 1.00 |
|  |  |  | Stacked logistic regression | 0.686 | +0.028 | [-0.004, +0.059] | 0.34 |
|  |  |  | One per model family, mean | 0.649 | -0.008 | [-0.052, +0.036] | 1.00 |

Source: `revision_round2/r2_final.py`, `revision_round2/results/r2_final.json`.

Check: Every number equals the saved result.

### Figure 1

Diagnostic framework on an illustrative example. (a) A generator answers question q from retrieved evidence c; sentence s_2 contradicts passage P2. (b) The response is segmented, and each sentence is labelled by its overlap with annotated hallucination spans (RAGTruth, FaithBench) or by its output's label (HaluEval). (c) Each verifier scores every evidence chunk–sentence pair, chunk scores are aggregated, and a threshold τ^\* tuned on RAGTruth validation data flags unsupported sentences. (d) Unsupported sentences are typed by an ordered rule cascade, and verifiers are evaluated by balanced accuracy, AUROC and per-type recall.

![Figure 1](revision_round2/figures/figure1_framework.png)

Source: `revision_round2/fig_schemes.py`. A drawing with an invented example.

Check: Redrawn: same picture.

### Figure 2

Verifier architectures. (a) Encoder cross-encoder: the evidence–sentence pair passes through L encoder layers, and a classification head on [CLS] gives the support score (NLI and grounding classifiers). (b) Token classifier: the head labels every token of the sentence, and the highest probability p_j of a hallucinated token is the score (LettuceDetect). (c) Decoder-only judge: the score is read from the probabilities of "Yes" and "No" as the next token (Equation (S8)).

![Figure 2](revision_round2/figures/figure2_architectures.png)

Source: `revision_round2/fig_schemes.py`. A drawing.

Check: Redrawn: same picture.

### Figure 3

AUROC of every verifier and both baselines on the four test sets (screening run, 400 + 400 sentences per set). Bars: 95% intervals from resampling source documents. Filled markers: verifiers that cannot be excluded as the best on that set at the 95% level; open markers: excluded. The two verifiers trained on RAGTruth and the two baselines are not compared.

![Figure 3](revision_round2/figures/figure_auroc.png)

| Verifier | RAGTruth AUROC [95% CI] | HaluEval (output) AUROC [95% CI] | HaluEval (exact) AUROC [95% CI] | FaithBench AUROC [95% CI] |
| --- | --- | --- | --- | --- |
| LettuceDetect-large | 0.918 [0.881, 0.948] | 0.619 [0.580, 0.656] | 0.732 [0.696, 0.767] | 0.661 [0.613, 0.708] |
| LettuceDetect v2 | 0.906 [0.872, 0.932] | 0.627 [0.589, 0.666] | 0.799 [0.765, 0.832] | 0.711 [0.662, 0.758] |
| Bespoke-MiniCheck-7B (4-bit) | 0.897 [0.868, 0.921] | 0.663 [0.626, 0.700] | 0.794 [0.759, 0.826] | 0.658 [0.608, 0.708] |
| FactCG-DeBERTa | 0.884 [0.852, 0.910] | 0.693 [0.656, 0.729] | 0.846 [0.816, 0.873] | 0.671 [0.615, 0.726] |
| MiniCheck-Flan-T5 | 0.855 [0.820, 0.886] | 0.645 [0.608, 0.683] | 0.763 [0.726, 0.797] | 0.597 [0.547, 0.651] |
| MiniCheck-DeBERTa | 0.848 [0.817, 0.877] | 0.662 [0.624, 0.698] | 0.726 [0.688, 0.762] | 0.614 [0.569, 0.661] |
| MiniCheck-RoBERTa | 0.826 [0.792, 0.856] | 0.677 [0.639, 0.713] | 0.763 [0.728, 0.797] | 0.662 [0.615, 0.711] |
| Llama-3.1-8B P(Yes) | 0.819 [0.785, 0.850] | 0.684 [0.646, 0.719] | 0.834 [0.803, 0.861] | 0.641 [0.589, 0.691] |
| HHEM-2.1-Open | 0.811 [0.777, 0.844] | 0.633 [0.595, 0.671] | 0.719 [0.682, 0.756] | 0.639 [0.588, 0.689] |
| DeBERTa-base long NLI | 0.809 [0.774, 0.841] | 0.699 [0.663, 0.735] | 0.854 [0.827, 0.880] | 0.588 [0.534, 0.644] |
| DeBERTa-v3-large NLI | 0.807 [0.776, 0.838] | 0.690 [0.653, 0.725] | 0.804 [0.771, 0.836] | 0.577 [0.525, 0.630] |
| DeBERTa-v3-large zeroshot v2 | 0.803 [0.769, 0.834] | 0.721 [0.685, 0.755] | 0.787 [0.751, 0.821] | 0.603 [0.555, 0.652] |
| ALBERT-xlarge VitaminC | 0.788 [0.751, 0.821] | 0.630 [0.592, 0.667] | 0.761 [0.726, 0.796] | 0.590 [0.542, 0.638] |
| ModernBERT-large zeroshot v2 | 0.787 [0.751, 0.820] | 0.698 [0.661, 0.734] | 0.797 [0.763, 0.829] | 0.613 [0.565, 0.659] |
| Granite Guardian 3.2 | 0.780 [0.742, 0.815] | 0.645 [0.608, 0.683] | 0.837 [0.809, 0.864] | 0.507 [0.456, 0.557] |
| Qwen3-0.6B judge | 0.771 [0.736, 0.804] | 0.592 [0.552, 0.631] | 0.761 [0.727, 0.793] | 0.577 [0.525, 0.630] |
| AlignScore-large | 0.768 [0.728, 0.805] | 0.685 [0.649, 0.721] | 0.791 [0.757, 0.823] | 0.576 [0.530, 0.625] |
| BGE-M3 zeroshot v2 | 0.767 [0.731, 0.801] | 0.663 [0.626, 0.700] | 0.773 [0.738, 0.807] | 0.628 [0.576, 0.682] |
| AlignScore-base | 0.757 [0.717, 0.795] | 0.671 [0.633, 0.708] | 0.770 [0.735, 0.804] | 0.594 [0.544, 0.644] |
| RoBERTa-large ANLI | 0.736 [0.701, 0.771] | 0.658 [0.620, 0.695] | 0.766 [0.730, 0.799] | 0.534 [0.488, 0.584] |
| DeBERTa-v3-base NLI | 0.732 [0.697, 0.765] | 0.645 [0.607, 0.682] | 0.747 [0.711, 0.782] | 0.536 [0.477, 0.596] |
| Qwen3-1.7B judge | 0.728 [0.694, 0.761] | 0.635 [0.599, 0.670] | 0.755 [0.723, 0.785] | 0.545 [0.510, 0.579] |
| BART-large MNLI | 0.712 [0.678, 0.746] | 0.621 [0.582, 0.659] | 0.715 [0.676, 0.753] | 0.525 [0.478, 0.572] |
| Lexical novelty baseline | 0.710 [0.670, 0.749] | 0.632 [0.593, 0.671] | 0.724 [0.689, 0.759] | 0.612 [0.561, 0.662] |
| Llama-3.1-8B typed | 0.653 [0.623, 0.683] | 0.686 [0.652, 0.720] | 0.792 [0.763, 0.821] | 0.568 [0.538, 0.599] |
| RoBERTa-large MNLI | 0.635 [0.593, 0.678] | 0.635 [0.597, 0.672] | 0.722 [0.684, 0.759] | 0.490 [0.438, 0.543] |
| Qwen2.5-0.5B judge | 0.600 [0.557, 0.643] | 0.499 [0.459, 0.539] | 0.545 [0.504, 0.586] | 0.471 [0.422, 0.521] |
| CrossEncoder DeBERTa-v3-base | 0.557 [0.517, 0.597] | 0.586 [0.546, 0.626] | 0.551 [0.510, 0.591] | 0.496 [0.447, 0.545] |
| Length-only baseline | 0.498 [0.456, 0.543] | 0.711 [0.675, 0.746] | 0.877 [0.851, 0.902] | 0.585 [0.542, 0.627] |

Source: `revision_round2/fig_auroc.py`, `revision_round2/results/r2_uncertainty.json`.

Check: Redrawn from the saved results: same content, with small differences in spacing.

### Figure 4

HaluEval with output-level and exact labels (screening run, 25 verifiers not trained on RAGTruth). (a) Mean AUROC by task. The exact-label sample has too few summaries. (b) Difference in mean AUROC, exact minus output labels, over all sentence pairs, over pairs from the same task and over pairs with the same task and similar length; the last row compares the output-label sample before and after word-for-word copies are relabelled as supported. Bars: 95% intervals from resampling source documents; filled marker: interval excludes zero.

![Figure 4](revision_round2/figures/figure_halueval.png)

(a) Mean AUROC of 25 verifiers

| Task | Output labels | Exact labels |
| --- | --- | --- |
| Question answering | 0.790 [0.729, 0.844] | 0.793 [0.766, 0.820] |
| Dialogue | 0.687 [0.635, 0.740] | 0.704 [0.651, 0.753] |
| Summaries | 0.615 [0.579, 0.648] | too few |

(b) Difference in mean AUROC between the label versions

| Comparison | Difference [95% CI] |
| --- | --- |
| All sentences | 0.106 [0.064, 0.146] |
| Same task | 0.009 [-0.040, 0.060] |
| Same task and length | 0.022 [-0.059, 0.106] |
| Output-label sample, copies relabelled | -0.000 [-0.007, 0.006] |

Source: `revision_round2/fig_auroc.py`, `revision_round2/results/r2_final.json` (a) and `revision_round2/results/r2_halueval.json` (b).

Check: Redrawn from the saved results: same content, with small differences in spacing.

### Figure 5

Error types assigned by the rule-based tagger to the 400 evaluated unsupported sentences of each set (screening run).

![Figure 5](revision_round2/figures/figure5_error_types.png)

Source: **First run** (published scores, unchanged). `paper/figures/figure5_error_types.pdf`, drawn by `scripts/03_paper.py`.

Check: Not redrawn: it is the same file as in the first version. Its counts are in Table S12, screening rows.

### Figure 6

Precision and recall in the expanded evaluation. (a,b) Precision–recall curves at the natural rate of unsupported sentences; dots: RAGTruth-validation threshold; dotted line: uninformative score; bands: 95% intervals from resampling source documents, for Bespoke-MiniCheck-7B and FactCG-DeBERTa. (c) Precision on RAGTruth against the assumed rate of unsupported sentences at the tuned thresholds (circles) and, for Bespoke-MiniCheck-7B, at a false-positive rate of 1% (triangles). † Trained on RAGTruth.

![Figure 6](revision_round2/figures/figure_pr.png)

(a, b) Precision at four points of each curve. The full curves (99 points with intervals) are in the JSON file. The outlined dots are the precision and recall of Table 10.

| Set | Scorer | Precision at recall 0.25 | Precision at recall 0.5 | Precision at recall 0.75 | Precision at recall 0.9 |
| --- | --- | --- | --- | --- | --- |
| RAGTruth | LettuceDetect-large | 0.91 | 0.79 | 0.50 | 0.21 |
| RAGTruth | Bespoke-MiniCheck-7B (4-bit) | 0.78 | 0.63 | 0.35 | 0.18 |
| RAGTruth | FactCG-DeBERTa | 0.58 | 0.47 | 0.28 | 0.18 |
| RAGTruth | MiniCheck-Flan-T5 | 0.71 | 0.36 | 0.24 | 0.13 |
| RAGTruth | HHEM-2.1-Open | 0.50 | 0.31 | 0.17 | 0.13 |
| RAGTruth | Lexical novelty baseline | 0.14 | 0.14 | 0.12 | 0.10 |
| FaithBench | LettuceDetect-large | 0.45 | 0.37 | 0.28 | 0.23 |
| FaithBench | Bespoke-MiniCheck-7B (4-bit) | 0.37 | 0.29 | 0.27 | 0.24 |
| FaithBench | FactCG-DeBERTa | 0.52 | 0.40 | 0.29 | 0.24 |
| FaithBench | MiniCheck-Flan-T5 | 0.36 | 0.27 | 0.26 | 0.23 |
| FaithBench | HHEM-2.1-Open | 0.43 | 0.30 | 0.25 | 0.23 |
| FaithBench | Lexical novelty baseline | 0.26 | 0.29 | 0.28 | 0.25 |

(c) Precision by share of unsupported sentences, RAGTruth thresholds

| Scorer | Threshold | 1% | 2% | 5% | 7.7% | 10% | 20% | 30% | 50% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bespoke-MiniCheck-7B (4-bit) | tuned | 0.06 | 0.11 | 0.25 | 0.35 | 0.41 | 0.61 | 0.73 | 0.86 |
| FactCG-DeBERTa | tuned | 0.04 | 0.08 | 0.18 | 0.26 | 0.32 | 0.52 | 0.65 | 0.81 |
| MiniCheck-Flan-T5 | tuned | 0.04 | 0.07 | 0.16 | 0.24 | 0.29 | 0.48 | 0.61 | 0.79 |
| Bespoke-MiniCheck-7B (4-bit) | FPR 1% | 0.25 | 0.41 | 0.64 | 0.74 | 0.79 | 0.89 | 0.94 | 0.97 |

Source: `revision_round2/fig_auroc.py`, `revision_round2/results/r2_final.json` (a, b) and `revision_round2/results/r2_deploy.json` (c).

Check: Redrawn from the saved results: same content, with small differences in spacing.

## Supplementary Materials

### Table S1

Independent units behind each sample. Output: one response or summary. Document: one evidence text; sentences checked against the same text form one cluster in the bootstrap. The output-label HaluEval sample was not expanded.

| Run | Set | Sentences | Outputs | Documents | Mean per document | Largest cluster |
| --- | --- | --- | --- | --- | --- | --- |
| Screening | RAGTruth test | 400 + 400 | 647 | 327 | 2.4 | 12 |
|  | HaluEval (output labels) | 400 + 400 | 794 | 787 | 1.0 | 3 |
|  | HaluEval (exact labels) | 400 + 400 | 800 | 794 | 1.0 | 2 |
|  | FaithBench | 400 + 400 | 479 | 75 | 10.7 | 24 |
| Expanded | RAGTruth test | 1454 + 1500 | 1,629 | 444 | 6.7 | 55 |
|  | HaluEval (output labels) | 400 + 400 | 794 | 787 | 1.0 | 3 |
|  | HaluEval (exact labels) | 1000 + 1000 | 2,000 | 1,929 | 1.0 | 2 |
|  | FaithBench | 664 + 700 | 644 | 75 | 18.2 | 33 |

Source: `revision_round2/r2_tagger.py`, `revision_round2/results/r2_tagger.json`.

Check: Every number equals the saved result.

### Table S2

Which configurations enter which analysis. The two Llama-3.1-8B configurations share the same weights and are counted as two configurations but one model.

| Analysis | n | Configurations |
| --- | --- | --- |
| All scored (Table 3) | 27 | 25 not trained on RAGTruth and 2 LettuceDetect models |
| Averages, ranks, thresholds, comparisons with the best (screening) | 25 | All except the 2 LettuceDetect models; both Llama configurations |
| Size correlations | 24 | As above, with Llama-3.1-8B once, read as P(Yes): 18 encoders, 6 judges |
| Ensembles | 24 | The same 24 |
| Expanded evaluation: scored | 10 | Ten verifiers selected after the screening run |
| Expanded evaluation: medians, ranks, comparisons with the best | 9 | The ten without LettuceDetect-large |
| Baselines | 2 | Lexical novelty and sentence length; never ranked |

Source: No script computes it. Description of the analyses.

Check: Not a result; nothing to compare.

### Table S3

AUROC on HaluEval with exact labels (expanded evaluation) over all sentence pairs, over pairs from the same task, and over pairs from the same task with nearly the same length. Intervals: 95%, over source documents, from a separate set of draws, so their limits can differ from Table 5 in the third decimal.

| Scorer | All pairs | Same task | Same task and length |
| --- | --- | --- | --- |
| Bespoke-MiniCheck-7B (4-bit) | 0.789 [0.767, 0.811] | 0.838 [0.816, 0.858] | 0.913 [0.879, 0.938] |
| FactCG-DeBERTa | 0.851 [0.833, 0.868] | 0.940 [0.929, 0.950] | 0.909 [0.867, 0.941] |
| ModernBERT-large zeroshot v2 | 0.807 [0.786, 0.827] | 0.853 [0.833, 0.871] | 0.886 [0.855, 0.914] |
| DeBERTa-base long NLI | 0.860 [0.842, 0.875] | 0.899 [0.885, 0.913] | 0.885 [0.852, 0.916] |
| AlignScore-large | 0.788 [0.767, 0.808] | 0.823 [0.802, 0.842] | 0.865 [0.824, 0.899] |
| MiniCheck-Flan-T5 | 0.763 [0.740, 0.784] | 0.819 [0.797, 0.841] | 0.861 [0.811, 0.902] |
| DeBERTa-v3-large zeroshot v2 | 0.797 [0.776, 0.818] | 0.818 [0.795, 0.839] | 0.851 [0.800, 0.895] |
| MiniCheck-DeBERTa | 0.732 [0.708, 0.755] | 0.777 [0.754, 0.800] | 0.850 [0.796, 0.896] |
| HHEM-2.1-Open | 0.714 [0.691, 0.738] | 0.729 [0.703, 0.754] | 0.786 [0.725, 0.843] |
| Lexical novelty baseline | 0.725 [0.703, 0.747] | 0.803 [0.785, 0.821] | 0.801 [0.755, 0.843] |
| Length-only baseline | 0.878 [0.861, 0.893] | 0.945 [0.935, 0.955] | 0.629 [0.583, 0.671] |

Source: `revision_round2/r2_halueval.py`, `revision_round2/results/r2_halueval.json`.

Check: Every number equals the saved result.

### Table S4

Main AUROC contrasts of the expanded evaluation. Intervals and two-sided p values come from a paired bootstrap over source documents; p_Holm is corrected over the nine contrasts. An interval that includes zero means that no difference was detected, not that the two are equivalent.

| Set | Contrast | ΔAUROC | 95% CI | p | p_Holm |
| --- | --- | --- | --- | --- | --- |
| RAGTruth test | Bespoke-MiniCheck-7B - FactCG-DeBERTa | +0.021 | [+0.009, +0.033] | <0.001 | 0.002 |
|  | Bespoke-MiniCheck-7B - lexical baseline | +0.199 | [+0.177, +0.221] | <0.001 | 0.002 |
| HaluEval (exact labels) | DeBERTa-base long NLI - FactCG-DeBERTa | +0.009 | [-0.004, +0.021] | 0.20 | 0.20 |
|  | Length baseline - DeBERTa-base long NLI | +0.018 | [+0.000, +0.036] | 0.045 | 0.14 |
|  | Length baseline - FactCG-DeBERTa | +0.027 | [+0.012, +0.042] | <0.001 | 0.004 |
| FaithBench | FactCG-DeBERTa - Bespoke-MiniCheck-7B | +0.050 | [-0.004, +0.106] | 0.067 | 0.14 |
|  | FactCG-DeBERTa - HHEM-2.1-Open | +0.057 | [+0.004, +0.110] | 0.036 | 0.14 |
|  | FactCG-DeBERTa - lexical baseline | +0.081 | [+0.032, +0.132] | <0.001 | 0.004 |
|  | FactCG-DeBERTa - length baseline | +0.106 | [+0.051, +0.161] | <0.001 | 0.002 |

Source: `revision_round2/r2_uncertainty.py`, `revision_round2/results/r2_uncertainty.json`.

Check: Every number equals the saved result.

### Table S5

Mean AUROC change from RAGTruth for fixed panels of verifiers, with 95% intervals from resampling source documents. The nine verifiers are the same in the last three rows, so these rows differ only in the sentences.

| Sample | Verifiers | RAGTruth mean | HaluEval (output) | HaluEval (exact) | FaithBench |
| --- | --- | --- | --- | --- | --- |
| Screening | 25 | 0.765 | -0.113 [-0.148, -0.075] | -0.006 [-0.042, +0.028] | -0.185 [-0.221, -0.149] |
| Screening | 9 | 0.829 | -0.151 [-0.192, -0.109] | -0.043 [-0.081, -0.005] | -0.211 [-0.253, -0.169] |
| Expanded | 9 | 0.826 | -0.149 [-0.184, -0.113] | -0.037 [-0.061, -0.013] | -0.209 [-0.242, -0.176] |
| Additional sentences only | 9 | 0.826 | – | -0.035 [-0.063, -0.008] | -0.207 [-0.247, -0.169] |

Source: `revision_round2/r2_tagger.py`, `revision_round2/results/r2_tagger.json`.

Check: Every number equals the saved result.

### Table S6

Expanded evaluation restricted to material that the screening sample did not contain. New documents: evidence texts absent from the screening sample. Not excluded: other verifiers that could be the best at the 95% level.

| Set | Subset | Sentences | Documents | Highest AUROC | AUROC [95% CI] | Not excluded |
| --- | --- | --- | --- | --- | --- | --- |
| RAGTruth test | New documents | 164 + 230 | 117 | Bespoke-MiniCheck-7B | 0.916 [0.884, 0.943] | FactCG |
|  | New sentences | 1054 + 1100 | 436 | Bespoke-MiniCheck-7B | 0.895 [0.876, 0.912] | none |
| HaluEval (exact labels) | New documents | 581 + 573 | 1,124 | DeBERTa-base long NLI | 0.862 [0.841, 0.882] | FactCG |
|  | New sentences | 599 + 597 | 1,166 | DeBERTa-base long NLI | 0.862 [0.842, 0.882] | FactCG |
| FaithBench | New documents | 0 + 0 | 0 | – | – | – |
|  | New sentences | 264 + 300 | 75 | FactCG-DeBERTa | 0.713 [0.656, 0.769] | none |

Source: `revision_round2/r2_uncertainty.py`, `revision_round2/results/r2_uncertainty.json`.

Check: Every number equals the saved result.

### Table S7

Gain in balanced accuracy from re-estimating the threshold inside each set, by verifier (screening run). BA: with the RAGTruth-validation threshold. Gain [95% interval over source documents]: all distinct score boundaries, cross-fitted by document. Bold: significant after Holm correction over the 100 comparisons.

| Verifier | RAGTruth test: BA | RAGTruth test: Gain | HaluEval (output): BA | HaluEval (output): Gain | HaluEval (exact): BA | HaluEval (exact): Gain | FaithBench: BA | FaithBench: Gain |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bespoke-MiniCheck-7B | 0.816 | -0.004 [-0.018, +0.014] | 0.639 | -0.011 [-0.026, +0.007] | 0.767 | +0.001 [-0.014, +0.019] | 0.575 | +0.012 [-0.025, +0.051] |
| FactCG-DeBERTa | 0.779 | +0.026 [-0.002, +0.053] | 0.661 | -0.006 [-0.022, +0.009] | 0.800 | -0.003 [-0.015, +0.011] | 0.626 | -0.009 [-0.032, +0.017] |
| MiniCheck-Flan-T5 | 0.777 | +0.011 [-0.006, +0.033] | 0.625 | -0.012 [-0.027, +0.006] | 0.757 | +0.005 [-0.008, +0.020] | 0.560 | -0.002 [-0.028, +0.036] |
| MiniCheck-DeBERTa | 0.777 | +0.003 [-0.012, +0.021] | 0.630 | -0.009 [-0.024, +0.009] | 0.706 | +0.003 [-0.012, +0.020] | 0.579 | -0.011 [-0.034, +0.017] |
| MiniCheck-RoBERTa | 0.765 | -0.007 [-0.018, +0.006] | 0.641 | -0.013 [-0.029, +0.006] | 0.716 | +0.021 [-0.002, +0.045] | 0.598 | +0.001 [-0.025, +0.034] |
| Llama-3.1-8B P(Yes) | 0.754 | -0.007 [-0.020, +0.007] | 0.620 | +0.026 [-0.006, +0.057] | 0.662 | **+0.100 [+0.069, +0.132]** | 0.609 | -0.006 [-0.027, +0.015] |
| HHEM-2.1-Open | 0.738 | +0.002 [-0.015, +0.021] | 0.608 | -0.014 [-0.029, +0.005] | 0.718 | +0.003 [-0.016, +0.025] | 0.585 | +0.021 [-0.009, +0.054] |
| DeBERTa-base long NLI | 0.750 | -0.001 [-0.015, +0.015] | 0.632 | -0.010 [-0.030, +0.019] | 0.772 | -0.007 [-0.021, +0.010] | 0.557 | -0.011 [-0.036, +0.017] |
| DeBERTa-v3-large NLI | 0.736 | -0.007 [-0.021, +0.012] | 0.660 | -0.009 [-0.025, +0.004] | 0.762 | -0.005 [-0.021, +0.019] | 0.540 | +0.018 [-0.019, +0.064] |
| DeBERTa-v3-large zeroshot v2 | 0.739 | -0.010 [-0.024, +0.005] | 0.659 | -0.001 [-0.017, +0.020] | 0.752 | +0.007 [-0.012, +0.031] | 0.549 | +0.022 [-0.015, +0.064] |
| ALBERT-xlarge VitaminC | 0.716 | -0.004 [-0.021, +0.018] | 0.608 | -0.008 [-0.024, +0.011] | 0.725 | **+0.046 [+0.026, +0.068]** | 0.544 | +0.038 [+0.002, +0.078] |
| ModernBERT-large zeroshot v2 | 0.728 | +0.008 [-0.012, +0.026] | 0.657 | -0.014 [-0.029, +0.010] | 0.775 | -0.006 [-0.017, +0.006] | 0.550 | +0.026 [-0.010, +0.065] |
| Granite Guardian 3.2 | 0.719 | -0.007 [-0.021, +0.006] | 0.610 | +0.001 [-0.016, +0.021] | 0.767 | -0.005 [-0.018, +0.014] | 0.509 | +0.008 [-0.020, +0.043] |
| Qwen3-0.6B judge | 0.696 | +0.017 [-0.008, +0.046] | 0.568 | -0.005 [-0.025, +0.025] | 0.661 | **+0.066 [+0.037, +0.094]** | 0.559 | -0.002 [-0.025, +0.027] |
| AlignScore-large | 0.698 | +0.008 [-0.012, +0.035] | 0.645 | -0.013 [-0.028, +0.004] | 0.751 | -0.001 [-0.017, +0.018] | 0.554 | +0.007 [-0.018, +0.034] |
| BGE-M3 zeroshot v2 | 0.705 | +0.015 [-0.008, +0.041] | 0.601 | -0.009 [-0.029, +0.021] | 0.750 | -0.003 [-0.015, +0.012] | 0.566 | +0.014 [-0.016, +0.048] |
| AlignScore-base | 0.690 | +0.018 [-0.006, +0.042] | 0.644 | -0.011 [-0.025, +0.005] | 0.746 | +0.009 [-0.004, +0.024] | 0.544 | +0.028 [-0.014, +0.082] |
| RoBERTa-large ANLI | 0.667 | +0.009 [-0.012, +0.034] | 0.621 | -0.012 [-0.028, +0.007] | 0.750 | +0.000 [-0.013, +0.017] | 0.532 | -0.004 [-0.031, +0.035] |
| DeBERTa-v3-base NLI | 0.675 | +0.004 [-0.015, +0.029] | 0.608 | -0.007 [-0.026, +0.015] | 0.685 | +0.020 [-0.007, +0.051] | 0.521 | +0.009 [-0.023, +0.051] |
| Qwen3-1.7B judge | 0.650 | +0.037 [+0.001, +0.068] | 0.624 | -0.011 [-0.024, +0.006] | 0.698 | +0.009 [-0.012, +0.038] | 0.530 | +0.001 [-0.016, +0.026] |
| BART-large MNLI | 0.667 | -0.008 [-0.025, +0.020] | 0.576 | +0.024 [-0.007, +0.056] | 0.561 | **+0.141 [+0.109, +0.173]** | 0.501 | +0.015 [-0.023, +0.062] |
| Llama-3.1-8B typed | 0.650 | +0.000 [-0.003, +0.002] | 0.660 | -0.007 [-0.018, +0.015] | 0.770 | -0.001 [-0.012, +0.004] | 0.571 | +0.001 [-0.011, +0.005] |
| RoBERTa-large MNLI | 0.601 | -0.009 [-0.028, +0.014] | 0.586 | +0.008 [-0.017, +0.037] | 0.734 | -0.006 [-0.017, +0.003] | 0.489 | -0.002 [-0.036, +0.039] |
| Qwen2.5-0.5B judge | 0.571 | +0.022 [-0.008, +0.050] | 0.487 | +0.034 [-0.001, +0.069] | 0.465 | **+0.097 [+0.064, +0.133]** | 0.466 | +0.037 [-0.001, +0.076] |
| CrossEncoder DeBERTa-v3-base | 0.540 | -0.001 [-0.024, +0.031] | 0.517 | +0.042 [+0.005, +0.081] | 0.459 | **+0.122 [+0.088, +0.156]** | 0.510 | -0.011 [-0.035, +0.021] |

Source: `revision_round2/r2_thresholds.py`, `revision_round2/results/r2_thresholds.json`.

Check: Every number equals the saved result.

### Table S8

Model size and AUROC (screening run). Rank correlations over the 24 distinct models not trained on RAGTruth (bootstrap over models, permutation p) and paired differences within model families (bootstrap over source documents, two-sided p). p_Holm: corrected over the 9 correlations and, separately, over the 18 differences.

| Set | Comparison | What else differs | \rho or ΔAUROC | 95% CI | p | p_Holm |
| --- | --- | --- | --- | --- | --- | --- |
| RAGTruth test | Spearman, all 24 |  | 0.24 | [-0.18, 0.58] | 0.26 | 1.00 |
|  | Spearman, 18 encoders |  | 0.32 | [-0.17, 0.70] | 0.19 | 1.00 |
|  | Spearman, 6 judges |  | 0.89 | [0.20, 1.00] | 0.035 | 0.31 |
|  | AlignScore-large - AlignScore-base | same training data | +0.011 | [-0.014, +0.035] | 0.39 | 1.00 |
|  | Qwen3-1.7B judge - Qwen3-0.6B | same prompt | -0.043 | [-0.078, -0.008] | 0.017 | 0.19 |
|  | DeBERTa-v3-large NLI - DeBERTa-v3-base NLI | large model has more training data | +0.076 | [+0.045, +0.107] | <0.001 | 0.004 |
|  | MiniCheck-DeBERTa - MiniCheck-RoBERTa | same training data, other backbone | +0.022 | [-0.004, +0.049] | 0.092 | 0.74 |
|  | MiniCheck-Flan-T5 - MiniCheck-DeBERTa | same training data, other backbone | +0.007 | [-0.017, +0.032] | 0.59 | 1.00 |
|  | Bespoke-MiniCheck-7B - MiniCheck-Flan-T5 | other training data and backbone | +0.042 | [+0.019, +0.065] | <0.001 | 0.004 |
| HaluEval (exact labels) | Spearman, all 24 |  | 0.27 | [-0.14, 0.61] | 0.20 | 1.00 |
|  | Spearman, 18 encoders |  | 0.29 | [-0.18, 0.64] | 0.24 | 1.00 |
|  | Spearman, 6 judges |  | 0.77 | [0.00, 1.00] | 0.11 | 0.86 |
|  | AlignScore-large - AlignScore-base | same training data | +0.021 | [+0.001, +0.041] | 0.034 | 0.31 |
|  | Qwen3-1.7B judge - Qwen3-0.6B | same prompt | -0.006 | [-0.033, +0.022] | 0.69 | 1.00 |
|  | DeBERTa-v3-large NLI - DeBERTa-v3-base NLI | large model has more training data | +0.058 | [+0.036, +0.080] | <0.001 | 0.004 |
|  | MiniCheck-DeBERTa - MiniCheck-RoBERTa | same training data, other backbone | -0.036 | [-0.061, -0.012] | 0.004 | 0.060 |
|  | MiniCheck-Flan-T5 - MiniCheck-DeBERTa | same training data, other backbone | +0.037 | [+0.012, +0.062] | 0.004 | 0.060 |
|  | Bespoke-MiniCheck-7B - MiniCheck-Flan-T5 | other training data and backbone | +0.031 | [+0.008, +0.054] | 0.010 | 0.12 |
| FaithBench | Spearman, all 24 |  | 0.13 | [-0.29, 0.51] | 0.55 | 1.00 |
|  | Spearman, 18 encoders |  | 0.25 | [-0.24, 0.63] | 0.31 | 1.00 |
|  | Spearman, 6 judges |  | 0.71 | [-0.09, 1.00] | 0.14 | 0.97 |
|  | AlignScore-large - AlignScore-base | same training data | -0.018 | [-0.052, +0.017] | 0.32 | 1.00 |
|  | Qwen3-1.7B judge - Qwen3-0.6B | same prompt | -0.032 | [-0.079, +0.016] | 0.18 | 1.00 |
|  | DeBERTa-v3-large NLI - DeBERTa-v3-base NLI | large model has more training data | +0.041 | [-0.014, +0.095] | 0.14 | 1.00 |
|  | MiniCheck-DeBERTa - MiniCheck-RoBERTa | same training data, other backbone | -0.048 | [-0.091, -0.005] | 0.030 | 0.30 |
|  | MiniCheck-Flan-T5 - MiniCheck-DeBERTa | same training data, other backbone | -0.016 | [-0.064, +0.031] | 0.51 | 1.00 |
|  | Bespoke-MiniCheck-7B - MiniCheck-Flan-T5 | other training data and backbone | +0.060 | [+0.017, +0.101] | 0.007 | 0.094 |

Source: `revision_round2/r2_uncertainty.py`, `revision_round2/results/r2_uncertainty.json`.

Check: Every number equals the saved result.

### Table S9

Sentence length: share of unsupported sentences over each complete set, and detection in the expanded sample (medians over the nine verifiers not trained on RAGTruth; 95% intervals over source passages). Detection n: unsupported + supported. Values are omitted when a class has fewer than ten sentences.

| Set | Words | Sentences | Unsupported | Detection n | AUROC | Recall | FPR |
| --- | --- | --- | --- | --- | --- | --- | --- |
| RAGTruth test | 1–10 | 2805 | 5.9% [4.3, 7.6] | 165 + 245 | 0.787 [0.754, 0.833] | 0.72 [0.66, 0.78] | 0.26 [0.22, 0.31] |
|  | 11–20 | 9701 | 8.4% [7.6, 9.3] | 816 + 730 | 0.811 [0.791, 0.837] | 0.78 [0.74, 0.80] | 0.25 [0.22, 0.27] |
|  | 21–30 | 5287 | 7.8% [6.8, 8.9] | 414 + 444 | 0.839 [0.807, 0.868] | 0.73 [0.68, 0.77] | 0.18 [0.16, 0.22] |
|  | >30 | 1126 | 5.2% [3.9, 6.6] | 59 + 81 | 0.817 [0.770, 0.875] | 0.66 [0.59, 0.75] | 0.15 [0.11, 0.21] |
| HaluEval (output labels) | 1–10 | 47,970 | 37.3% [36.9, 37.8] | 109 + 180 | 0.767 [0.705, 0.813] | 0.80 [0.73, 0.86] | 0.41 [0.34, 0.46] |
|  | 11–20 | 57,217 | 47.4% [46.9, 47.8] | 166 + 196 | 0.707 [0.658, 0.757] | 0.64 [0.55, 0.69] | 0.30 [0.23, 0.34] |
|  | 21–30 | 18,987 | 81.2% [80.7, 81.8] | 110 + 21 | 0.683 [0.593, 0.787] | 0.44 [0.34, 0.51] | 0.14 [0.05, 0.28] |
|  | >30 | 3252 | 89.6% [88.5, 90.6] | 15 + 3 | – | – | – |
| HaluEval (exact labels) | 1–10 | 18,525 | 37.2% [36.8, 37.5] | 530 + 899 | 0.799 [0.778, 0.827] | 0.74 [0.71, 0.77] | 0.16 [0.14, 0.19] |
|  | 11–20 | 6542 | 80.0% [79.2, 80.8] | 410 + 91 | 0.449 [0.393, 0.507] | 0.81 [0.77, 0.84] | 0.88 [0.81, 0.93] |
|  | 21–30 | 919 | 90.8% [88.9, 92.4] | 54 + 9 | – | – | – |
|  | >30 | 112 | 87.5% [81.6, 93.0] | 6 + 1 | – | – | – |
| FaithBench | 1–10 | 435 | 11.7% [6.9, 17.7] | 51 + 114 | 0.575 [0.461, 0.687] | 0.24 [0.15, 0.34] | 0.17 [0.10, 0.22] |
|  | 11–20 | 1521 | 20.7% [17.3, 24.2] | 315 + 345 | 0.630 [0.593, 0.678] | 0.23 [0.19, 0.29] | 0.06 [0.04, 0.09] |
|  | 21–30 | 889 | 27.3% [23.4, 31.4] | 243 + 195 | 0.622 [0.573, 0.675] | 0.19 [0.15, 0.24] | 0.09 [0.05, 0.13] |
|  | >30 | 212 | 25.9% [19.1, 33.5] | 55 + 46 | 0.565 [0.508, 0.657] | 0.27 [0.19, 0.35] | 0.11 [0.06, 0.19] |

Source: `revision_round2/revision_analysis.py`, `revision_round2/results/results.json`.

Check: Every number equals the saved result.

### Table S10

Characteristics of the test sets by task, over all sentences, and mean AUROC of the 25 fair verifiers (screening run; 95% interval over source passages). Evidence: median words per context. Length and novelty (share of content words absent from the evidence): medians for unsupported / supported sentences. Length AUROC: a score that sees only the number of words. No screening value is given for the 44 summary sentences of the exact-label subset.

| Set | Task | Sentences | Unsupported | Evidence | Length | Novelty | Length AUROC | Mean AUROC [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| RAGTruth test | Data-to-text | 8227 | 10.9% | 326 | 17 / 17 | 0.67 / 0.57 | 0.503 | 0.734 [0.705, 0.760] |
|  | Question answering | 5721 | 5.4% | 228 | 17 / 17 | 0.57 / 0.20 | 0.515 | 0.790 [0.745, 0.830] |
|  | Summarisation | 4971 | 5.0% | 424 | 20 / 19 | 0.33 / 0.22 | 0.551 | 0.780 [0.725, 0.842] |
| HaluEval (output labels) | Dialogue | 36,050 | 54.2% | 71 | 10 / 7 | 0.67 / 0.67 | 0.626 | 0.687 [0.632, 0.739] |
|  | Question answering | 20,078 | 50.1% | 70 | 9 / 2 | 0.17 / 0.00 | 0.971 | 0.790 [0.733, 0.845] |
|  | Summarisation | 71,298 | 47.3% | 594 | 20 / 12 | 0.27 / 0.14 | 0.848 | 0.615 [0.580, 0.651] |
| HaluEval (exact labels) | Dialogue | 6198 | 50.0% | 67 | 11 / 10 | 0.67 / 0.60 | 0.605 | 0.704 [0.651, 0.755] |
|  | Question answering | 19,856 | 50.0% | 70 | 9 / 2 | 0.17 / 0.00 | 0.972 | 0.793 [0.765, 0.819] |
|  | Summarisation | 44 | 50.0% | 375 | 23 / 19 | 0.25 / 0.10 | 0.657 | – |
| FaithBench | Summarisation | 3057 | 21.7% | 154 | 19 / 17 | 0.30 / 0.18 | 0.582 | 0.580 [0.549, 0.611] |

Source: `revision_round2/revision_analysis.py`, `revision_round2/results/results.json`.

Check: Every number equals the saved result.

### Table S11

Aggregation rules on re-scored sentences with multi-chunk evidence. (a) AUROC, pooled within sets, and paired difference from the maximum on random samples (unsupported + supported: 72 + 128, 64 + 86 and 100 + 200). (b) Share of sentences flagged at the verifier's tuned threshold, which was set for the maximum rule: supported sentences with split support (n = 118 and 111), and the other supported (95 and 55) and the unsupported sentences (72 and 64) of the random samples. Brackets: 95% bootstrap intervals over source passages.

| (a) Ranking: Rule | FactCG-DeBERTa: AUROC | FactCG-DeBERTa: Difference | MiniCheck-Flan-T5: AUROC | MiniCheck-Flan-T5: Difference | DeBERTa-v3-base NLI: AUROC | DeBERTa-v3-base NLI: Difference |
| --- | --- | --- | --- | --- | --- | --- |
| Maximum (Equation (2)) | 0.766 | – | 0.694 | – | 0.747 | – |
| Mean | 0.775 | +0.009 [-0.030, +0.045] | 0.686 | -0.009 [-0.079, +0.053] | 0.737 | -0.010 [-0.064, +0.039] |
| Noisy-or | 0.784 | +0.018 [-0.010, +0.044] | 0.691 | -0.003 [-0.041, +0.026] | 0.746 | -0.001 [-0.023, +0.020] |
| Best two chunks jointly | 0.756 | -0.010 [-0.055, +0.034] | 0.721 | +0.027 [-0.007, +0.068] | 0.644 | -0.103 [-0.168, -0.044] |
| Maximum or joint (Equation (S2)) | 0.761 | -0.005 [-0.039, +0.029] | 0.719 | +0.025 [-0.005, +0.065] | 0.735 | -0.012 [-0.038, +0.008] |
| All chunks as one input | 0.757 | -0.009 [-0.051, +0.037] | 0.697 | +0.003 [-0.043, +0.044] | 0.661 | -0.086 [-0.154, -0.025] |
| Conflict-aware, λ = 0.25 | – | – | – | – | 0.732 | -0.015 [-0.040, +0.007] |
| Conflict-aware, λ = 0.5 | – | – | – | – | 0.724 | -0.023 [-0.053, +0.005] |
| Conflict-aware, λ = 1 | – | – | – | – | 0.701 | -0.046 [-0.084, -0.007] |

| (b) Share flagged: Rule | FactCG-DeBERTa: Split | FactCG-DeBERTa: Other supported | FactCG-DeBERTa: Unsupported | MiniCheck-Flan-T5: Split | MiniCheck-Flan-T5: Other supported | MiniCheck-Flan-T5: Unsupported |
| --- | --- | --- | --- | --- | --- | --- |
| Maximum (Equation (2)) | 0.24 [0.16, 0.32] | 0.03 [0.00, 0.07] | 0.38 [0.26, 0.53] | 0.15 [0.09, 0.23] | 0.05 [0.00, 0.12] | 0.19 [0.09, 0.31] |
| Noisy-or | 0.21 [0.14, 0.29] | 0.02 [0.00, 0.06] | 0.36 [0.25, 0.51] | 0.14 [0.08, 0.22] | 0.04 [0.00, 0.09] | 0.19 [0.09, 0.31] |
| Best two chunks jointly | 0.07 [0.02, 0.12] | 0.02 [0.00, 0.06] | 0.29 [0.20, 0.42] | 0.03 [0.00, 0.06] | 0.04 [0.00, 0.10] | 0.17 [0.08, 0.30] |
| Maximum or joint (Equation (S2)) | 0.04 [0.01, 0.09] | 0.02 [0.00, 0.06] | 0.22 [0.13, 0.35] | 0.03 [0.00, 0.06] | 0.04 [0.00, 0.10] | 0.16 [0.07, 0.28] |
| All chunks as one input | 0.04 [0.01, 0.08] | 0.02 [0.00, 0.06] | 0.26 [0.17, 0.40] | 0.02 [0.00, 0.05] | 0.04 [0.00, 0.10] | 0.17 [0.08, 0.30] |

Source: (a) `revision_round2/aggregation_analysis.py`, `revision_round2/results/aggregation.json`. (b) `revision_round2/split_analysis.py`, `revision_round2/results/split.json`.

Check: Every number equals the saved result.

### Table S12

Labels that the rule-based tagger gives to the unsupported sentences. The labels are heuristic, and UNRESOLVED means that no rule fired. The last column is the 95% interval for the share of UNRESOLVED sentences, from resampling source documents. The output-label HaluEval sample is the same in both runs.

| Run | Set | n | NUMERIC | ENTITY | NEGATION | MULTI_PASSAGE | UNRESOLVED | 95% CI (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Screening | RAGTruth test | 400 | 51 (12.8%) | 27 (6.8%) | 2 (0.5%) | 0 (0.0%) | 320 (80.0%) | [75.4, 84.2] |
|  | HaluEval (output labels) | 400 | 10 (2.5%) | 73 (18.2%) | 7 (1.8%) | 0 (0.0%) | 310 (77.5%) | [73.5, 81.5] |
|  | HaluEval (exact labels) | 400 | 47 (11.8%) | 138 (34.5%) | 17 (4.2%) | 0 (0.0%) | 198 (49.5%) | [45.0, 54.5] |
|  | FaithBench | 400 | 42 (10.5%) | 35 (8.8%) | 4 (1.0%) | 0 (0.0%) | 319 (79.8%) | [73.7, 85.1] |
| Expanded | RAGTruth test | 1454 | 163 (11.2%) | 101 (6.9%) | 5 (0.3%) | 0 (0.0%) | 1185 (81.5%) | [78.8, 84.0] |
|  | HaluEval (output labels) | 400 | 10 (2.5%) | 73 (18.2%) | 7 (1.8%) | 0 (0.0%) | 310 (77.5%) | [73.5, 81.5] |
|  | HaluEval (exact labels) | 1000 | 112 (11.2%) | 323 (32.3%) | 51 (5.1%) | 0 (0.0%) | 514 (51.4%) | [48.3, 54.4] |
|  | FaithBench | 664 | 73 (11.0%) | 65 (9.8%) | 6 (0.9%) | 0 (0.0%) | 520 (78.3%) | [72.9, 83.9] |

Source: `revision_round2/r2_tagger.py`, `revision_round2/results/r2_tagger.json`. No script formats this table.

Check: Every number equals the saved result.

### Table S13

Recall on rule-typed and unresolved unsupported sentences within bins of lexical novelty (share of content words absent from the evidence), over the nine verifiers not trained on RAGTruth (expanded evaluation). Difference: mean recall over the nine, typed minus unresolved, with 95% intervals over source documents; not given where a group has fewer than ten sentences. Model: average change in the probability of detection for a typed sentence in a logistic regression with novelty, its square, log length, task and verifier.

| Set | Lexical novelty | Sentences: Typed | Sentences: Unresolved | Median recall: Typed | Median recall: Unresolved | Difference [95% CI] |
| --- | --- | --- | --- | --- | --- | --- |
| RAGTruth test | all | 269 | 1185 | 0.87 | 0.73 | +0.14 [+0.10, +0.18] |
|  | 0 (every word in evidence) | 3 | 27 | 0.67 | 0.26 | – |
|  | 0–25% | 28 | 105 | 0.79 | 0.45 | +0.35 [+0.24, +0.47] |
|  | 25–50% | 75 | 303 | 0.83 | 0.66 | +0.17 [+0.10, +0.23] |
|  | over 50% | 163 | 750 | 0.91 | 0.82 | +0.09 [+0.05, +0.12] |
|  | model, novelty continuous |  |  |  |  | +0.14 [+0.10, +0.18] |
| HaluEval (output labels) | all | 90 | 310 | 0.93 | 0.54 | +0.42 [+0.36, +0.48] |
|  | 0 (every word in evidence) | 2 | 43 | 1.00 | 0.44 | – |
|  | 0–25% | 15 | 117 | 0.67 | 0.38 | +0.30 [+0.10, +0.50] |
|  | 25–50% | 26 | 100 | 0.96 | 0.61 | +0.40 [+0.31, +0.48] |
|  | over 50% | 47 | 50 | 1.00 | 0.88 | +0.14 [+0.07, +0.21] |
|  | model, novelty continuous |  |  |  |  | +0.13 [+0.05, +0.23] |
| HaluEval (exact labels) | all | 486 | 514 | 0.95 | 0.60 | +0.35 [+0.32, +0.39] |
|  | 0 (every word in evidence) | 82 | 167 | 0.94 | 0.48 | +0.46 [+0.39, +0.52] |
|  | 0–25% | 122 | 173 | 0.93 | 0.66 | +0.30 [+0.24, +0.36] |
|  | 25–50% | 125 | 135 | 0.94 | 0.63 | +0.31 [+0.24, +0.38] |
|  | over 50% | 157 | 39 | 0.97 | 0.87 | +0.13 [+0.06, +0.21] |
|  | model, novelty continuous |  |  |  |  | +0.29 [+0.25, +0.32] |
| FaithBench | all | 144 | 520 | 0.33 | 0.18 | +0.23 [+0.17, +0.30] |
|  | 0 (every word in evidence) | 2 | 46 | 0.50 | 0.11 | – |
|  | 0–25% | 34 | 200 | 0.35 | 0.16 | +0.19 [+0.10, +0.28] |
|  | 25–50% | 80 | 182 | 0.41 | 0.15 | +0.30 [+0.23, +0.40] |
|  | over 50% | 28 | 92 | 0.25 | 0.28 | +0.02 [-0.12, +0.16] |
|  | model, novelty continuous |  |  |  |  | +0.22 [+0.17, +0.29] |

Source: `revision_round2/r2_tagger.py`, `revision_round2/results/r2_tagger.json`.

Check: Every number equals the saved result.

### Table S14

Validity of the tagger's rules on all sentences of the two sets with human spans. Unsupported, Supported: number and share of such sentences that meet the rule, regardless of order. Trigger in span: share of rule matches on unsupported sentences whose triggering number or name lies inside a human hallucination span (95% Wilson interval), where the trigger could be located. FaithBench has a single source document per summary, so MULTI_PASSAGE cannot apply.

| Rule | RAGTruth test: Unsupported | RAGTruth test: Supported | RAGTruth test: Trigger in span | FaithBench: Unsupported | FaithBench: Supported | FaithBench: Trigger in span |
| --- | --- | --- | --- | --- | --- | --- |
| NUMERIC | 163 (11.2%) | 430 (2.5%) | 114/132 = 86% [79, 91] | 73 (11.0%) | 108 (4.5%) | 49/73 = 67% [56, 77] |
| ENTITY | 120 (8.2%) | 324 (1.9%) | 107/120 = 89% [82, 94] | 77 (11.6%) | 72 (3.0%) | 58/77 = 75% [65, 84] |
| NEGATION | 6 (0.4%) | 176 (1.0%) | – | 6 (0.9%) | 20 (0.8%) | – |
| MULTI_PASSAGE | 0 (0.0%) | 45 (0.3%) | – | – | – | – |

Source: `revision_round2/revision_analysis.py`, `revision_round2/results/results.json`; the MULTI_PASSAGE row: `revision_round2/r2_tagger.py`, `revision_round2/results/r2_tagger.json`.

Check: Every number equals the saved result.

### Table S15

Profile of rule-typed and UNRESOLVED unsupported sentences (expanded evaluation). Recall and disagreement refer to the nine verifiers not trained on RAGTruth at the RAGTruth-tuned threshold; recall is their median with a 95% interval over source passages. Disputed: flagged by three to six of the nine. HaluEval (out.) and (ex.): output-level and exact labels. HaluEval has no human error categories or spans.

|   | RAGTruth test: Typed | RAGTruth test: Unres. | HaluEval (out.): Typed | HaluEval (out.): Unres. | HaluEval (ex.): Typed | HaluEval (ex.): Unres. | FaithBench: Typed | FaithBench: Unres. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Sentences | 269 | 1185 | 90 | 310 | 486 | 514 | 144 | 520 |
| Median words | 19 | 17 | 11 | 17 | 11 | 10 | 20 | 19 |
| Median lexical novelty | 0.60 | 0.60 | 0.56 | 0.25 | 0.33 | 0.20 | 0.38 | 0.28 |
| Contradicts evidence only | 31% | 39% | – | – | – | – | 38% | 67% |
| Adds information only | 65% | 58% | – | – | – | – | 33% | 21% |
| Entirely hallucinated | 28% | 26% | – | – | – | – | 30% | 41% |
| Median recall | 0.87 | 0.73 | 0.93 | 0.54 | 0.95 | 0.60 | 0.33 | 0.18 |
| 95% interval | 0.83–0.90 | 0.69–0.76 | 0.87–0.97 | 0.48–0.58 | 0.94–0.97 | 0.56–0.64 | 0.29–0.45 | 0.15–0.22 |
| Missed by all nine | 0.4% | 3.5% | 1.1% | 20.6% | 0.0% | 14.0% | 12.5% | 37.1% |
| Caught by all nine | 39.0% | 26.8% | 76.7% | 19.4% | 77.6% | 27.0% | 4.9% | 0.4% |
| Disputed (3–6 of 9) | 20.8% | 30.3% | 4.4% | 24.5% | 5.1% | 22.2% | 36.8% | 21.9% |

Source: `revision_round2/revision_analysis.py`, `revision_round2/results/results.json`.

Check: Every number equals the saved result.

### Table S16

Eight UNRESOLVED sentences of the RAGTruth test set, drawn at random with a fixed seed from those of up to 26 words that at least seven of the nine verifiers flag (caught) or at most two flag (missed), one per document. Names are replaced by brackets. The third column condenses the note of the RAGTruth annotators.

Source: No script produces it. The eight sentences are quoted from RAGTruth.

Check: The sentences are left out of this file until the human check is finished.

### Table S17

Precision at eight assumed rates of unsupported sentences and four operating points, for the two verifiers with the highest AUROC on RAGTruth and FaithBench (expanded evaluation). Recall and false-positive rate (FPR) do not depend on the rate. The FPR thresholds are set on the test set itself. Intervals are in the released results file.

| Set | Verifier | Threshold | Recall | FPR | Precision if the share of unsupported sentences is: 1% | Precision if the share of unsupported sentences is: 2% | Precision if the share of unsupported sentences is: 5% | Precision if the share of unsupported sentences is: 7.7% | Precision if the share of unsupported sentences is: 10% | Precision if the share of unsupported sentences is: 20% | Precision if the share of unsupported sentences is: 30% | Precision if the share of unsupported sentences is: 50% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| RAGTruth test | Bespoke-MiniCheck-7B | RAGTruth validation | 0.75 | 0.118 | 0.06 | 0.11 | 0.25 | 0.35 | 0.41 | 0.61 | 0.73 | 0.86 |
|  |  | FPR 10% | 0.72 | 0.100 | 0.07 | 0.13 | 0.28 | 0.38 | 0.45 | 0.64 | 0.76 | 0.88 |
|  |  | FPR 5% | 0.61 | 0.050 | 0.11 | 0.20 | 0.39 | 0.50 | 0.57 | 0.75 | 0.84 | 0.92 |
|  |  | FPR 1% | 0.34 | 0.010 | 0.25 | 0.41 | 0.64 | 0.74 | 0.79 | 0.89 | 0.94 | 0.97 |
|  | FactCG-DeBERTa | RAGTruth validation | 0.78 | 0.183 | 0.04 | 0.08 | 0.18 | 0.26 | 0.32 | 0.52 | 0.65 | 0.81 |
|  |  | FPR 10% | 0.66 | 0.100 | 0.06 | 0.12 | 0.26 | 0.35 | 0.42 | 0.62 | 0.74 | 0.87 |
|  |  | FPR 5% | 0.52 | 0.050 | 0.10 | 0.18 | 0.35 | 0.47 | 0.54 | 0.72 | 0.82 | 0.91 |
|  |  | FPR 1% | 0.16 | 0.010 | 0.14 | 0.25 | 0.46 | 0.57 | 0.64 | 0.80 | 0.87 | 0.94 |
| FaithBench | FactCG-DeBERTa | RAGTruth validation | 0.26 | 0.066 | 0.04 | 0.07 | 0.17 | 0.25 | 0.30 | 0.49 | 0.63 | 0.80 |
|  |  | FPR 10% | 0.33 | 0.100 | 0.03 | 0.06 | 0.15 | 0.22 | 0.27 | 0.46 | 0.59 | 0.77 |
|  |  | FPR 5% | 0.20 | 0.050 | 0.04 | 0.07 | 0.17 | 0.25 | 0.30 | 0.50 | 0.63 | 0.80 |
|  |  | FPR 1% | 0.05 | 0.010 | 0.04 | 0.09 | 0.20 | 0.28 | 0.34 | 0.54 | 0.67 | 0.82 |
|  | Bespoke-MiniCheck-7B | RAGTruth validation | 0.18 | 0.053 | 0.03 | 0.06 | 0.15 | 0.22 | 0.27 | 0.46 | 0.59 | 0.77 |
|  |  | FPR 10% | 0.23 | 0.100 | 0.02 | 0.04 | 0.11 | 0.16 | 0.20 | 0.36 | 0.50 | 0.70 |
|  |  | FPR 5% | 0.17 | 0.050 | 0.03 | 0.06 | 0.15 | 0.22 | 0.27 | 0.45 | 0.59 | 0.77 |
|  |  | FPR 1% | 0.07 | 0.010 | 0.06 | 0.12 | 0.26 | 0.36 | 0.43 | 0.63 | 0.74 | 0.87 |

Source: `revision_round2/r2_deploy.py`, `revision_round2/results/r2_deploy.json`.

Check: Every number equals the saved result.

### Table S18

Sensitivity to the weight w on TPR in Equation (S5). Cost ratio: the c_FN/c_FP implied at RAGTruth's natural rate (Equation (4)). Thresholds are chosen from all distinct score boundaries, cross-fitted by passage within the RAGTruth test set and transferred unchanged. Precision (Prec.) is at the natural rate of 7.7%. Median: over the nine verifiers not trained on RAGTruth.

| w | Cost ratio | RAGTruth, median: TPR | RAGTruth, median: FPR | RAGTruth, median: Prec. | RAGTruth, Bespoke: TPR | RAGTruth, Bespoke: FPR | RAGTruth, Bespoke: Prec. | HaluEval (exact), median: TPR | HaluEval (exact), median: FPR | FaithBench, median: TPR | FaithBench, median: FPR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.1 | 1.3 | 0.07 | 0.01 | 0.49 | 0.48 | 0.02 | 0.64 | 0.35 | 0.09 | 0.02 | 0.00 |
| 0.2 | 3.0 | 0.33 | 0.05 | 0.37 | 0.57 | 0.04 | 0.55 | 0.57 | 0.13 | 0.04 | 0.01 |
| 0.3 | 5.1 | 0.57 | 0.12 | 0.29 | 0.66 | 0.07 | 0.44 | 0.69 | 0.18 | 0.11 | 0.04 |
| 0.4 | 8.0 | 0.71 | 0.20 | 0.23 | 0.72 | 0.11 | 0.36 | 0.75 | 0.21 | 0.19 | 0.08 |
| 0.5 | 12.0 | 0.76 | 0.26 | 0.19 | 0.78 | 0.15 | 0.30 | 0.79 | 0.29 | 0.26 | 0.11 |
| 0.6 | 18.0 | 0.84 | 0.38 | 0.15 | 0.83 | 0.22 | 0.24 | 0.82 | 0.39 | 0.37 | 0.20 |
| 0.7 | 28.0 | 0.90 | 0.47 | 0.14 | 0.90 | 0.33 | 0.19 | 0.87 | 0.51 | 0.43 | 0.29 |
| 0.8 | 48.0 | 0.94 | 0.63 | 0.11 | 0.94 | 0.47 | 0.14 | 0.92 | 0.76 | 0.61 | 0.43 |
| 0.9 | 108.1 | 0.98 | 0.87 | 0.09 | 0.98 | 0.65 | 0.11 | 0.97 | 0.96 | 0.87 | 0.79 |

Source: `revision_round2/revision_analysis.py`, `revision_round2/results/results.json`.

Check: Every number equals the saved result.

### Table S19

Detection at a false-positive rate of 5%, with the threshold set on each test set itself (expanded evaluation; 95% intervals over source passages), and the false-positive rate that results when the RAGTruth threshold for 5% is transferred. † Trained on RAGTruth.

| Verifier | TPR at 5% FPR: RAGTruth | TPR at 5% FPR: HaluEval (exact) | TPR at 5% FPR: FaithBench | FPR with RAGTruth's threshold: HaluEval (exact) | FPR with RAGTruth's threshold: FaithBench |
| --- | --- | --- | --- | --- | --- |
| LettuceDetect-large† | 0.73 [0.69, 0.77] | 0.16 [0.11, 0.19] | 0.18 [0.13, 0.24] | 0.335 | 0.059 |
| Bespoke-MiniCheck-7B (Q4) | 0.61 [0.57, 0.66] | 0.27 [0.20, 0.35] | 0.17 [0.10, 0.22] | 0.153 | 0.010 |
| FactCG-DeBERTa | 0.52 [0.45, 0.57] | 0.18 [0.13, 0.25] | 0.20 [0.12, 0.28] | 0.177 | 0.019 |
| MiniCheck-Flan-T5 | 0.43 [0.39, 0.49] | 0.12 [0.08, 0.15] | 0.11 [0.05, 0.18] | 0.136 | 0.011 |
| HHEM-2.1-Open | 0.37 [0.32, 0.43] | 0.20 [0.15, 0.27] | 0.15 [0.12, 0.19] | 0.131 | 0.009 |
| MiniCheck-DeBERTa | 0.32 [0.24, 0.37] | 0.17 [0.12, 0.22] | 0.14 [0.08, 0.21] | 0.209 | 0.030 |
| DeBERTa-base long NLI | 0.29 [0.23, 0.35] | 0.46 [0.39, 0.52] | 0.05 [0.02, 0.18] | 0.063 | 0.083 |
| DeBERTa-large zero-shot v2 | 0.26 [0.20, 0.31] | 0.41 [0.35, 0.47] | 0.12 [0.09, 0.16] | 0.110 | 0.010 |
| ModernBERT-large zero-shot v2 | 0.24 [0.18, 0.29] | 0.28 [0.21, 0.33] | 0.13 [0.08, 0.17] | 0.143 | 0.006 |
| AlignScore-large | 0.16 [0.11, 0.23] | 0.25 [0.18, 0.37] | 0.13 [0.09, 0.19] | 0.183 | 0.014 |

Source: `revision_round2/revision_analysis.py`, `revision_round2/results/results.json`.

Check: Every number equals the saved result.

### Table S20

Evidence failures, the behaviour of a verifier that judges support correctly, and checks that would address each failure. The checks and tests are proposals; none was evaluated in this study.

| Evidence is | What a correct verifier does | Additional check (proposed) | Possible test data |
| --- | --- | --- | --- |
| Inaccurate | Approves false sentences that repeat the evidence | Source credibility and agreement with independent sources | Counterfactual contexts of FaithEval [21] and RGB [48] |
| Incomplete | Flags true sentences that the evidence does not mention | Is the context sufficient to answer the question [51]? | RAGTruth implicit_true spans; unanswerable contexts of FaithEval |
| Contradictory | Depends on aggregation: the maximum in Equation (2) approves either side | Pairwise contradiction between passages; f_λ in Equation (S3) | Inconsistent contexts of FaithEval; conflict benchmarks surveyed in [49] |
| Outdated | Approves sentences that were true once | Publication date against the time scope of the question | Questions with changing answers from FreshQA [50] |

Source: No script computes it. A proposal; nothing in it was run.

Check: Not a result; nothing to compare.

### Table S21

Prompts of the LLM judges. The evidence and the sentence replace the terms in braces.

| Configuration | System prompt | User message |
| --- | --- | --- |
| Bespoke-MiniCheck-7B, Qwen2.5-0.5B, Qwen3-0.6B, Qwen3-1.7B | Determine whether the provided claim is consistent with the corresponding document. Consistency in this context implies that all information presented in the claim is substantiated by the document. If not, it should be considered inconsistent. Please assess the claim's consistency with the document by responding with either "Yes" or "No". | Document: (document) [line break] Claim: (claim) |
| Llama-3.1-8B P(Yes) | The same | The same, followed by two line breaks and: Answer with one word: Yes or No. |
| Llama-3.1-8B typed | Judge whether the sentence is supported by the passages. Return JSON with 'unsupported_probability', a number from 0 to 1. Do not use outside knowledge. | Passages: [line break] (context) [line break] [line break] Sentence: [line break] (sentence) (response format: JSON object) |
| Granite Guardian 3.2 | The model's own chat template with the risk "groundedness"; "Yes" means ungrounded, so support is P(No) | Evidence as context, sentence as the assistant's answer |

Source: No script computes it. The prompts of the **first run**, from `src/ragverifier/`.

Check: Not a result; nothing to compare.

### Table S22

Model identifiers, revisions and tuned thresholds. Hugging Face commits are shortened to 12 characters and the digests of the local Ollama files to 12; the full values are in configs/01_diagnose.yaml. Threshold: the unsupported score at or above which a sentence is flagged, tuned on RAGTruth validation in the screening run; those of the expanded evaluation are in the released file confirmatory_verifiers.csv.

| Configuration | Model identifier | Revision | Threshold |
| --- | --- | --- | --- |
| RoBERTa-large MNLI | FacebookAI/roberta-large-mnli | 2a8f12d27941 | 0.7705 |
| RoBERTa-large ANLI | ynie/roberta-large-snli_mnli_fever_anli_R1_R2_R3-nli | 5b605abab9b7 | 0.8799 |
| BART-large MNLI | facebook/bart-large-mnli | d7645e127eaf | 0.4511 |
| DeBERTa-v3-base NLI | MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli | 6f5cf0a2b59c | 0.3802 |
| DeBERTa-v3-large NLI | MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli | b3546ea6b034 | 0.5300 |
| DeBERTa-base long NLI | tasksource/deberta-base-long-nli | 04dcf11f844b | 0.5618 |
| CrossEncoder DeBERTa-v3-base | cross-encoder/nli-deberta-v3-base | 6c749ce3425c | 0.4113 |
| DeBERTa-v3-large zeroshot v2 | MoritzLaurer/deberta-v3-large-zeroshot-v2.0 | cf44676c28ba | 0.6800 |
| ModernBERT-large zeroshot v2 | MoritzLaurer/ModernBERT-large-zeroshot-v2.0 | a51e07b52429 | 0.3998 |
| BGE-M3 zeroshot v2 | MoritzLaurer/bge-m3-zeroshot-v2.0 | 9abf1c8aaeb8 | 0.7801 |
| ALBERT-xlarge VitaminC | tals/albert-xlarge-vitaminc-mnli | 3082ba54344b | 0.3020 |
| HHEM-2.1-Open | vectara/hallucination_evaluation_model | de9a5e6ba9ba | 0.3608 |
| AlignScore-base | yzha/AlignScore | 8509e78d25bb | 0.5200 |
| AlignScore-large | yzha/AlignScore | 8509e78d25bb | 0.4400 |
| MiniCheck-RoBERTa | lytang/MiniCheck-RoBERTa-Large | 74c8919647e6 | 0.5819 |
| MiniCheck-DeBERTa | lytang/MiniCheck-DeBERTa-v3-Large | 2f2d01a54fa0 | 0.6176 |
| MiniCheck-Flan-T5 | lytang/MiniCheck-Flan-T5-Large | 96eafd01cee2 | 0.8259 |
| FactCG-DeBERTa | yaxili96/FactCG-DeBERTa-v3-Large | 0430e3509dbd | 0.3870 |
| LettuceDetect v2 | KRLabsOrg/lettucedect-v2-mmbert-base | e4b105921ef7 | 0.1395 |
| LettuceDetect-large | KRLabsOrg/lettucedect-large-modernbert-en-v1 | 22296c700ef0 | 0.2992 |
| Qwen2.5-0.5B judge | Qwen/Qwen2.5-0.5B-Instruct | 7ae557604adf | 0.0335 |
| Qwen3-0.6B judge | Qwen/Qwen3-0.6B | c1899de289a0 | 0.0295 |
| Qwen3-1.7B judge | Qwen/Qwen3-1.7B | 70d244cc86cc | 0.0200 |
| Granite Guardian 3.2 | ibm-granite/granite-guardian-3.2-3b-a800m | 3de033d89b49 | 0.6532 |
| Llama-3.1-8B typed | llama3.1:8b-ctx8k | sha256 667b0c1932bc | 0.0100 |
| Llama-3.1-8B P(Yes) | llama3.1:8b-ctx8k | sha256 667b0c1932bc | 0.0300 |
| Bespoke-MiniCheck-7B (4-bit) | bespoke-minicheck:ctx8k | sha256 78b0a71988a5 | 0.6133 |

Source: **First run** (published scores, unchanged). `configs/01_diagnose.yaml`, `outputs/merged/screening_verifiers.csv`.

Check: Every number equals the saved result.

### Table S23

Released scores against scores from the original implementations, on the same 50 sentences for each verifier (10 from each RAGTruth task, exact-label HaluEval and FaithBench). Median, largest and number above 0.01: absolute differences. Last column: largest difference when the original code receives this study's evidence chunks, for the sentences (number in parentheses) that differed by more than 0.001.

| Verifier | Original code | Median | Largest | Above 0.01 | Rank correlation | Largest, same chunks |
| --- | --- | --- | --- | --- | --- | --- |
| HHEM-2.1-Open | Vectara model repository | 0.0000 | 0.0000 | 0 | 1.000 | – |
| LettuceDetect-large | lettucedetect 0.2.3 | 0.0000 | 0.0010 | 0 | 1.000 | – |
| MiniCheck-Flan-T5 | MiniCheck b58b9fa | 0.0000 | 0.1461 | 3 | 0.999 | 0.0000 (7) |
| MiniCheck-DeBERTa | MiniCheck b58b9fa | 0.0000 | 0.1255 | 5 | 0.997 | 0.0025 (9) |
| FactCG-DeBERTa | FactCG 41f1854 | 0.0000 | 0.1797 | 10 | 0.989 | 0.0220 (14) |
| AlignScore-large | AlignScore a0936d5 | 0.0002 | 0.3851 | 17 | 0.988 | 0.0000 (24) |

Source: `revision_round2/original_code_check/upstream_check.py` and the CSV files beside it. No script formats this table.

Check: All values were computed again from the CSV files.

### Figure S1

Model size against AUROC in the screening run, for the 24 distinct models not trained on RAGTruth. Llama-3.1-8B is shown once, in its P(Yes) configuration. Lines join models of the same family. No correlation is significant after correction (Table S8).

![Figure S1](revision_round2/figures/figure_size.png)

| Model | Parameters | RAGTruth AUROC | HaluEval (exact) AUROC | FaithBench AUROC |
| --- | --- | --- | --- | --- |
| Bespoke-MiniCheck-7B (4-bit) | 7.7B | 0.897 | 0.794 | 0.658 |
| FactCG-DeBERTa | 435M | 0.884 | 0.846 | 0.671 |
| MiniCheck-Flan-T5 | 783M | 0.855 | 0.763 | 0.597 |
| MiniCheck-DeBERTa | 435M | 0.848 | 0.726 | 0.614 |
| MiniCheck-RoBERTa | 355M | 0.826 | 0.763 | 0.662 |
| Llama-3.1-8B P(Yes) | 8.0B | 0.819 | 0.834 | 0.641 |
| HHEM-2.1-Open | 110M | 0.811 | 0.719 | 0.639 |
| DeBERTa-base long NLI | 184M | 0.809 | 0.854 | 0.588 |
| DeBERTa-v3-large NLI | 435M | 0.807 | 0.804 | 0.577 |
| DeBERTa-v3-large zeroshot v2 | 435M | 0.803 | 0.787 | 0.603 |
| ALBERT-xlarge VitaminC | 59M | 0.788 | 0.761 | 0.590 |
| ModernBERT-large zeroshot v2 | 396M | 0.787 | 0.797 | 0.613 |
| Granite Guardian 3.2 | 3.3B | 0.780 | 0.837 | 0.507 |
| Qwen3-0.6B judge | 752M | 0.771 | 0.761 | 0.577 |
| AlignScore-large | 355M | 0.768 | 0.791 | 0.576 |
| BGE-M3 zeroshot v2 | 568M | 0.767 | 0.773 | 0.628 |
| AlignScore-base | 125M | 0.757 | 0.770 | 0.594 |
| RoBERTa-large ANLI | 355M | 0.736 | 0.766 | 0.534 |
| DeBERTa-v3-base NLI | 184M | 0.732 | 0.747 | 0.536 |
| Qwen3-1.7B judge | 2.0B | 0.728 | 0.755 | 0.545 |
| BART-large MNLI | 407M | 0.712 | 0.715 | 0.525 |
| RoBERTa-large MNLI | 356M | 0.635 | 0.722 | 0.490 |
| Qwen2.5-0.5B judge | 494M | 0.600 | 0.545 | 0.471 |
| CrossEncoder DeBERTa-v3-base | 184M | 0.557 | 0.551 | 0.496 |

Source: `revision_round2/fig_auroc.py`, `revision_round2/results/r2_uncertainty.json`, `outputs/merged/screening_verifiers.csv`.

Check: Redrawn from the saved results: same content, with small differences in spacing.

### Figure S2

Sentence length on the four test sets. (a) Share of sentences that are unsupported, over every sentence of each set. (b) AUROC (circles) and, at the RAGTruth-tuned threshold, recall (squares) and false-positive rate (triangles) by length: medians over the nine verifiers of the expanded evaluation that were not trained on RAGTruth. Bars: 95% intervals from resampling source passages (Wilson intervals for HaluEval in a). Bins with fewer than ten sentences of a class are left out of b.

![Figure S2](revision_round2/figures/figure_length.png)

Both panels show the values of Table S9.

Source: `revision_round2/make_figures.py`, `revision_round2/results/results.json`.

Check: Redrawn from the saved results: same content, with small differences in spacing.

### Figure S3

Recall on entirely hallucinated sentences minus recall on partially hallucinated ones, by verifier, at the RAGTruth-tuned threshold (expanded evaluation). Points right of zero: entire hallucinations are easier. Bars: 95% intervals from resampling source passages; filled points: interval excludes zero. † Trained on RAGTruth.

![Figure S3](revision_round2/figures/figure_share.png)

| Verifier | RAGTruth difference [95% CI] | FaithBench difference [95% CI] |
| --- | --- | --- |
| ModernBERT-large zeroshot v2 | 0.131 [0.031, 0.211] | 0.042 [-0.032, 0.115] |
| DeBERTa-v3-large zeroshot v2 | 0.121 [0.022, 0.200] | 0.121 [0.045, 0.197] |
| AlignScore-large | 0.084 [-0.005, 0.163] | 0.053 [-0.031, 0.143] |
| Bespoke-MiniCheck-7B (4-bit) | -0.005 [-0.100, 0.077] | 0.113 [0.036, 0.194] |
| HHEM-2.1-Open | -0.016 [-0.102, 0.080] | -0.011 [-0.101, 0.080] |
| FactCG-DeBERTa | -0.065 [-0.155, 0.011] | -0.004 [-0.094, 0.091] |
| DeBERTa-base long NLI | -0.108 [-0.198, -0.030] | -0.008 [-0.091, 0.076] |
| MiniCheck-DeBERTa | -0.109 [-0.188, -0.023] | -0.069 [-0.159, 0.024] |
| LettuceDetect-large | -0.150 [-0.242, -0.058] | -0.013 [-0.118, 0.095] |
| MiniCheck-Flan-T5 | -0.211 [-0.300, -0.121] | -0.011 [-0.074, 0.060] |

Source: `revision_round2/make_figures.py`, `revision_round2/results/results.json`.

Check: Redrawn from the saved results: same content, with small differences in spacing.

### Figure S4

Evidence aggregation. (a) False-positive rate on supported sentences with multi-chunk evidence, by whether support is split over chunks (filled) or not (open), from the released scores with 95% Wilson intervals. Bespoke-MiniCheck-7B, which reads the whole context, is shown on the same sentences. (b) AUROC of each aggregation rule minus that of the maximum on the re-scored random samples, with 95% paired bootstrap intervals over source passages. The conflict-aware rule needs a contradiction class.

![Figure S4](revision_round2/figures/figure_aggregation.png)

(a) False-positive rate on supported sentences

| Sentences chosen by the chunks of | n split | n not split | That verifier, split | That verifier, not split | Bespoke-MiniCheck-7B (whole context), split | Bespoke-MiniCheck-7B, not split |
| --- | --- | --- | --- | --- | --- | --- |
| FactCG-DeBERTa | 157 | 408 | 25.5% | 6.9% | 1.9% | 3.9% |
| MiniCheck-Flan-T5 | 150 | 393 | 15.3% | 3.8% | 2.0% | 3.8% |
| AlignScore-large | 308 | 526 | 24.7% | 9.5% | 2.6% | 5.5% |

(b) The differences of Table S11 (a).

Source: `revision_round2/make_figures.py`, `revision_round2/results/results.json` (a) and `revision_round2/results/aggregation.json` (b).

Check: Redrawn from the saved results: same content, with small differences in spacing.

### Figure S5

Recall by the datasets' own human span labels at the tuned threshold for the verifiers of the expanded evaluation and the lexical baseline: RAGTruth conflict and baseless types (evident and subtle) and FaithBench intrinsic, extrinsic and unwanted hallucinations. Grey cells: fewer than 20 sentences. † Trained on RAGTruth.

![Figure S5](revision_round2/figures/figureA1_native_labels.png)

| Verifier | RAGTruth test: Evident Conflict (n = 573) | RAGTruth test: Subtle Conflict (n = 15) | RAGTruth test: Evident Baseless Info (n = 843) | RAGTruth test: Subtle Baseless Info (n = 61) | FaithBench: Intrinsic (n = 479) | FaithBench: Extrinsic (n = 233) | FaithBench: Unwanted, no subtype (n = 27) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FactCG-DeBERTa | 0.75 | 0.40 | 0.81 | 0.84 | 0.23 | 0.40 | 0.26 |
| Bespoke-MiniCheck-7B (4-bit) | 0.73 | 0.20 | 0.80 | 0.49 | 0.16 | 0.28 | 0.11 |
| LettuceDetect-large † | 0.78 | 0.33 | 0.77 | 0.87 | 0.26 | 0.41 | 0.22 |
| DeBERTa-base long NLI | 0.82 | 0.47 | 0.77 | 0.69 | 0.26 | 0.35 | 0.15 |
| MiniCheck-Flan-T5 | 0.76 | 0.47 | 0.76 | 0.85 | 0.14 | 0.21 | 0.15 |
| ModernBERT-large zeroshot v2 | 0.66 | 0.40 | 0.68 | 0.46 | 0.15 | 0.24 | 0.15 |
| DeBERTa-v3-large zeroshot v2 | 0.76 | 0.53 | 0.71 | 0.56 | 0.22 | 0.36 | 0.04 |
| MiniCheck-DeBERTa | 0.82 | 0.53 | 0.82 | 0.93 | 0.34 | 0.52 | 0.30 |
| HHEM-2.1-Open | 0.60 | 0.47 | 0.75 | 0.97 | 0.20 | 0.39 | 0.26 |
| AlignScore-large | 0.65 | 0.47 | 0.73 | 0.84 | 0.19 | 0.27 | 0.19 |
| Lexical novelty baseline | 0.61 | 0.47 | 0.75 | 0.84 | 0.17 | 0.41 | 0.15 |

Source: **First run** (published scores, unchanged). `paper/figures/figureA1_native_labels.pdf`, drawn by `scripts/03_paper.py`; values in `paper/tables/tableA1_native_types.csv`.

Check: Not redrawn: it is the same file as in the first version.
