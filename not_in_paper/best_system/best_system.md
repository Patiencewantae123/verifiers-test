# Best system: one exam on sentences no ensemble had been tested on

Protocol: `configs/09_best.yaml` (SHA-256 `b5e2e87b7c0b4696…`), written before any ensemble was scored on these sentences. Written by `scripts/09_best.py`.

**System.** Bespoke-MiniCheck-7B (4-bit), FactCG-DeBERTa, MiniCheck-DeBERTa, MiniCheck-Flan-T5, HHEM-2.1-Open, DeBERTa-base long NLI, DeBERTa-v3-large zeroshot v2, ModernBERT-large zeroshot v2, AlignScore-large, LettuceDetect-large, LettuceDetect v2, combined by a logistic regression with non-negative weights on their logit scores. It uses no text features. It is fitted on 800 RAGTruth test sentences from the screening sample: for the RAGTruth exam it is cross-fitted by passage, and the other two exams use no labels from their domain.

**Not a "fair" system in the paper's sense.** LettuceDetect was trained on RAGTruth's train split, so the RAGTruth result is in-domain. Their model cards list no HaluEval or FaithBench training data. The fair system leaves both out.

**Exam sentences:** RAGTruth test 1,053 unsupported + 1,099 supported from 436 passages; HaluEval (exact labels) 600 unsupported + 600 supported from 1,171 passages; FaithBench 261 unsupported + 295 supported from 74 passages. None is in the screening samples or copies a sentence there. Intervals resample passages (2,000 draws).

## AUROC [95% CI]

| System or verifier | RAGTruth test | HaluEval (exact labels) | FaithBench |
| --- | ---: | ---: | ---: |
| **Best system (9 fair verifiers + 2 LettuceDetect)** | 0.935 [0.914, 0.950] | 0.812 [0.787, 0.838] | 0.725 [0.674, 0.775] |
| Fair system (9 fair verifiers) | 0.911 [0.893, 0.926] | 0.818 [0.793, 0.843] | 0.677 [0.628, 0.729] |
| Paper's stacking method (same 9 fair verifiers) | 0.911 [0.893, 0.926] | 0.820 [0.796, 0.846] | 0.677 [0.627, 0.730] |
| FactCG-DeBERTa | 0.872 [0.854, 0.889] | 0.855 [0.832, 0.877] | 0.715 [0.660, 0.772] |
| LettuceDetect v2† | 0.904 [0.884, 0.921] | 0.777 [0.749, 0.806] | 0.718 [0.658, 0.772] |
| LettuceDetect-large† | 0.918 [0.899, 0.935] | 0.720 [0.690, 0.750] | 0.678 [0.629, 0.728] |
| Bespoke-MiniCheck-7B (4-bit) | 0.895 [0.875, 0.911] | 0.787 [0.759, 0.814] | 0.612 [0.554, 0.666] |
| DeBERTa-base long NLI | 0.809 [0.787, 0.831] | 0.863 [0.843, 0.883] | 0.582 [0.509, 0.655] |
| MiniCheck-Flan-T5 | 0.837 [0.814, 0.859] | 0.762 [0.734, 0.791] | 0.632 [0.586, 0.681] |
| DeBERTa-v3-large zeroshot v2 | 0.794 [0.771, 0.816] | 0.805 [0.778, 0.833] | 0.625 [0.569, 0.677] |
| ModernBERT-large zeroshot v2 | 0.802 [0.779, 0.824] | 0.814 [0.790, 0.839] | 0.587 [0.542, 0.633] |
| MiniCheck-DeBERTa | 0.830 [0.811, 0.850] | 0.736 [0.707, 0.765] | 0.621 [0.564, 0.679] |
| AlignScore-large | 0.787 [0.761, 0.812] | 0.787 [0.761, 0.814] | 0.588 [0.541, 0.638] |
| HHEM-2.1-Open | 0.808 [0.787, 0.831] | 0.712 [0.681, 0.743] | 0.617 [0.557, 0.678] |
| Sentence length only (no model) | 0.507 [0.480, 0.533] | 0.878 [0.858, 0.898] | 0.577 [0.525, 0.631] |

† Trained on RAGTruth. Single verifiers are ordered by their mean AUROC over the three exams.

## Planned comparisons (AUROC difference)

9 primary tests and 3 secondary ones, Holm-corrected within each family. n.s. = not significant (p ≥ 0.05 after correction).

| Comparison | RAGTruth test | HaluEval (exact labels) | FaithBench |
| --- | ---: | ---: | ---: |
| System − Bespoke-MiniCheck-7B (4-bit) (validation choice) | +0.039 [+0.030, +0.049] | +0.026 [+0.011, +0.041] | +0.113 [+0.062, +0.165] |
| System − strongest single verifier on the design data (LettuceDetect-large, DeBERTa-base long NLI, LettuceDetect v2, in column order) | +0.017 [+0.010, +0.024] | -0.050 [-0.068, -0.033] | +0.007 [-0.027, +0.044] (n.s.) |
| System − Paper's stacking method (same 9 fair verifiers) | +0.024 [+0.016, +0.031] | -0.008 [-0.018, +0.002] (n.s.) | +0.047 [+0.013, +0.085] |
| Secondary: fair system − Bespoke-MiniCheck-7B (4-bit) | +0.016 [+0.007, +0.024] | +0.031 [+0.019, +0.044] | +0.066 [+0.024, +0.110] |

## Balanced accuracy [95% CI]

Thresholds come from each system's own out-of-fold training scores and, for single verifiers, from the system's training sentences. No exam label is used.

| System or verifier | RAGTruth test | HaluEval (exact labels) | FaithBench |
| --- | ---: | ---: | ---: |
| Best system (9 fair verifiers + 2 LettuceDetect) | 0.862 [0.841, 0.882] | 0.777 [0.753, 0.801] | 0.613 [0.579, 0.649] |
| Fair system (9 fair verifiers) | 0.830 [0.809, 0.849] | 0.788 [0.765, 0.811] | 0.552 [0.528, 0.579] |
| Paper's stacking method (same 9 fair verifiers) | 0.830 [0.808, 0.849] | 0.788 [0.766, 0.812] | 0.554 [0.530, 0.582] |
| FactCG-DeBERTa | 0.793 [0.774, 0.811] | 0.813 [0.791, 0.836] | 0.606 [0.568, 0.645] |
| LettuceDetect v2 | 0.832 [0.812, 0.850] | 0.684 [0.659, 0.710] | 0.633 [0.591, 0.674] |
| LettuceDetect-large | 0.839 [0.818, 0.860] | 0.637 [0.612, 0.663] | 0.590 [0.554, 0.629] |
| Bespoke-MiniCheck-7B (4-bit) | 0.814 [0.795, 0.832] | 0.768 [0.745, 0.793] | 0.540 [0.505, 0.575] |
| DeBERTa-base long NLI | 0.732 [0.711, 0.753] | 0.781 [0.758, 0.805] | 0.553 [0.505, 0.600] |
| MiniCheck-Flan-T5 | 0.769 [0.748, 0.790] | 0.730 [0.705, 0.753] | 0.534 [0.510, 0.560] |
| DeBERTa-v3-large zeroshot v2 | 0.727 [0.703, 0.749] | 0.768 [0.744, 0.792] | 0.541 [0.510, 0.573] |
| ModernBERT-large zeroshot v2 | 0.739 [0.717, 0.761] | 0.782 [0.759, 0.805] | 0.525 [0.495, 0.556] |
| MiniCheck-DeBERTa | 0.756 [0.735, 0.777] | 0.723 [0.697, 0.748] | 0.583 [0.544, 0.626] |
| AlignScore-large | 0.732 [0.710, 0.753] | 0.752 [0.729, 0.777] | 0.568 [0.535, 0.604] |
| HHEM-2.1-Open | 0.715 [0.694, 0.739] | 0.726 [0.701, 0.752] | 0.555 [0.523, 0.588] |

**Sensitivity: passages that no design sentence came from** (AUROC; FaithBench has none, because all its exam passages also appear in the screening sample):

- RAGTruth test, 394 sentences: Best system (9 fair verifiers + 2 LettuceDetect) 0.941; Bespoke-MiniCheck-7B (4-bit) 0.917; LettuceDetect-large 0.921.
- HaluEval (exact labels), 1,166 sentences: Best system (9 fair verifiers + 2 LettuceDetect) 0.814; Bespoke-MiniCheck-7B (4-bit) 0.788; DeBERTa-base long NLI 0.861.

**System weights** (per standard deviation of each verifier's logit score): LettuceDetect-large 0.98; Bespoke-MiniCheck-7B (4-bit) 0.77; LettuceDetect v2 0.64; FactCG-DeBERTa 0.30; DeBERTa-v3-large zeroshot v2 0.12; MiniCheck-DeBERTa 0.09; MiniCheck-Flan-T5 0.00; HHEM-2.1-Open 0.00; DeBERTa-base long NLI 0.00; ModernBERT-large zeroshot v2 0.00; AlignScore-large 0.00.

## Length check

Can sentence length alone separate the classes? The first table uses the exam sentences.

| Exam sentences | RAGTruth test | HaluEval (exact labels) | FaithBench |
| --- | ---: | ---: | ---: |
| Median words, unsupported / supported | 18 / 18 | 10 / 2 | 20 / 18 |
| Sentence length only (AUROC) | 0.507 [0.480, 0.533] | 0.878 [0.858, 0.898] | 0.577 [0.525, 0.631] |

Exact-label HaluEval by task (screening sample):

| Task | Sentences | Median words, unsupported / supported | Length only (AUROC) | Mean AUROC of the 25 fair verifiers |
| --- | ---: | ---: | ---: | ---: |
| dialogue | 164 | 13 / 10 | 0.638 | 0.704 |
| qa | 635 | 9 / 2 | 0.968 | 0.793 |

### Does length change the comparison with RAGTruth?

The table shows the mean AUROC of the 25 fair verifiers on the screening sample, minus the same mean on RAGTruth. Length-matched AUROC compares only unsupported and supported sentences of similar length. The planned version allowed a difference of 1 word and paired sentences from any task. Two problems with it were found after the exam, both on exact-label HaluEval:

- It mixes tasks: 39% of its screening pairs join sentences from different tasks, such as a QA answer with a dialogue reply.
- It leaves some length signal. Length alone still scores 0.585 on its screening pairs, because many answers are so short that one word still matters.

The last three rows were therefore added **after the exam (post hoc)**.

| Pairs compared | HaluEval (exact labels) | FaithBench |
| --- | ---: | ---: |
| All pairs (the paper's comparison) | -0.006 [-0.042, +0.030] | -0.185 [-0.220, -0.147] |
| Within 1 word, any task (planned) | -0.073 [-0.136, -0.016] | -0.170 [-0.211, -0.127] |
| Same length, any task (post hoc) | -0.073 [-0.141, -0.013] | -0.174 [-0.214, -0.128] |
| Within 1 word, same task (post hoc) | +0.101 [+0.051, +0.147] | -0.149 [-0.191, -0.103] |
| Same length, same task (post hoc) | +0.104 [+0.040, +0.159] | -0.154 [-0.196, -0.105] |

- **HaluEval:** the sign depends on whether pairs may mix tasks. This check therefore does not show that length hides a drop, and it does not contradict the paper's all-pairs result.
- **FaithBench:** the drop stays under every way of pairing.
- **Length is still a problem for exact-label HaluEval.** On the exam sentences, length alone beats every verifier and system in this report. Results on this set should be shown beside a length-only baseline, and its labels should not be used to train or tune a detector.

### Length-matched AUROC on the exam sentences

"Planned" allows a difference of 1 word and pairs any tasks. "Same task" is post hoc: it needs the same task and the same length. Point values only; the intervals are in `best_system.json`. Pairs: RAGTruth test 139,005 planned and 18,444 same task; HaluEval (exact labels) 26,468 planned and 4,992 same task; FaithBench 9,080 planned and 3,074 same task.

| System or verifier | RAGTruth test: planned | RAGTruth test: same task | HaluEval (exact labels): planned | HaluEval (exact labels): same task | FaithBench: planned | FaithBench: same task |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Best system (9 fair verifiers + 2 LettuceDetect) | 0.936 | 0.939 | 0.718 | 0.916 | 0.728 | 0.733 |
| Fair system (9 fair verifiers) | 0.914 | 0.911 | 0.725 | 0.939 | 0.701 | 0.702 |
| Paper's stacking method (same 9 fair verifiers) | 0.914 | 0.912 | 0.726 | 0.939 | 0.700 | 0.701 |
| FactCG-DeBERTa | 0.876 | 0.865 | 0.708 | 0.938 | 0.717 | 0.717 |
| LettuceDetect v2 | 0.906 | 0.908 | 0.706 | 0.815 | 0.734 | 0.733 |
| LettuceDetect-large | 0.922 | 0.928 | 0.650 | 0.844 | 0.677 | 0.687 |
| Bespoke-MiniCheck-7B (4-bit) | 0.901 | 0.899 | 0.716 | 0.929 | 0.644 | 0.649 |
| DeBERTa-base long NLI | 0.817 | 0.808 | 0.761 | 0.889 | 0.563 | 0.568 |
| MiniCheck-Flan-T5 | 0.846 | 0.849 | 0.650 | 0.847 | 0.642 | 0.641 |
| DeBERTa-v3-large zeroshot v2 | 0.800 | 0.779 | 0.739 | 0.838 | 0.635 | 0.637 |
| ModernBERT-large zeroshot v2 | 0.808 | 0.786 | 0.729 | 0.904 | 0.606 | 0.598 |
| MiniCheck-DeBERTa | 0.838 | 0.815 | 0.628 | 0.833 | 0.612 | 0.617 |
| AlignScore-large | 0.794 | 0.761 | 0.705 | 0.877 | 0.589 | 0.590 |
| HHEM-2.1-Open | 0.806 | 0.765 | 0.639 | 0.781 | 0.635 | 0.639 |
| Sentence length only (no model) | 0.499 | 0.500 | 0.586 | 0.500 | 0.494 | 0.500 |

## FaithBench intervals by passage

The confirmatory FaithBench sample has 1,364 sentences but only 74 passages, so its sentences are not independent. FactCG − word-overlap baseline, the paper's comparison, is +0.081 [+0.030, +0.133] (p = 0.002, not corrected) when whole passages are resampled.
