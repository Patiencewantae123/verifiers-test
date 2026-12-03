# New test: the frozen best system on LLM-AggreFact

Protocol: `configs/10_aggrefact.yaml` (SHA-256 `80122266c62a0135…`, LF line endings), written before this PC could read the dataset. The systems are the ones frozen in `configs/09_best.yaml`. Nothing was fitted, tuned or chosen on LLM-AggreFact. Written by `scripts/10_aggrefact.py`.

**Claims:** 3,420 from 9 sources (sample SHA-256 `6ed485b3054d2a79…`). The main measure is the AUROC in each source, averaged over the sources. Intervals resample documents within each source (2,000 draws).

## Average over sources [95% CI]

| System or verifier | AUROC | Balanced accuracy (RAGTruth threshold) |
| --- | ---: | ---: |
| **Best system (9 fair verifiers + 2 LettuceDetect)** | 0.860 [0.841, 0.878] | 0.772 [0.753, 0.787] |
| Fair system (9 fair verifiers) | 0.865 [0.846, 0.881] | 0.785 [0.765, 0.803] |
| Paper's stacking method (same 9 fair verifiers) | 0.864 [0.845, 0.880] | 0.783 [0.763, 0.800] |
| Bespoke-MiniCheck-7B (4-bit) | 0.854 [0.836, 0.870] | 0.776 [0.756, 0.795] |
| FactCG-DeBERTa | 0.835 [0.814, 0.853] | 0.755 [0.737, 0.772] |
| MiniCheck-Flan-T5 | 0.829 [0.810, 0.845] | 0.725 [0.705, 0.743] |
| MiniCheck-DeBERTa | 0.819 [0.798, 0.836] | 0.739 [0.717, 0.757] |
| LettuceDetect-large† | 0.816 [0.794, 0.835] | 0.734 [0.712, 0.750] |
| LettuceDetect v2† | 0.805 [0.785, 0.823] | 0.717 [0.698, 0.734] |
| DeBERTa-base long NLI | 0.804 [0.780, 0.825] | 0.730 [0.710, 0.747] |
| HHEM-2.1-Open | 0.803 [0.780, 0.822] | 0.736 [0.715, 0.755] |
| AlignScore-large | 0.801 [0.780, 0.819] | 0.726 [0.707, 0.745] |
| DeBERTa-v3-large zeroshot v2 | 0.796 [0.776, 0.812] | 0.724 [0.704, 0.742] |
| ModernBERT-large zeroshot v2 | 0.791 [0.770, 0.808] | 0.713 [0.693, 0.730] |
| Claim length only (no model) | 0.551 [0.530, 0.571] | — |

† Trained on RAGTruth, which is left out of this test. The single verifiers are ordered by AUROC. Bespoke-MiniCheck-7B (4-bit) turned out best here; it is not a planned comparison, so it has no test.

## Planned comparisons (difference in average AUROC)

| Comparison | Difference [95% CI] | Holm p | Result |
| --- | ---: | ---: | --- |
| Best system (9 fair verifiers + 2 LettuceDetect) − Bespoke-MiniCheck-7B (4-bit) | +0.006 [-0.003, +0.015] | 0.3738 | no significant difference |
| Best system (9 fair verifiers + 2 LettuceDetect) − LettuceDetect v2 | +0.055 [+0.045, +0.065] | 0.0030 | significantly better |
| Best system (9 fair verifiers + 2 LettuceDetect) − Paper's stacking method (same 9 fair verifiers) | -0.003 [-0.009, +0.002] | 0.3738 | no significant difference |
| Fair system (9 fair verifiers) − Bespoke-MiniCheck-7B (4-bit) (secondary) | +0.011 [+0.003, +0.018] | 0.0040 | significantly better |

## AUROC by source

Descriptive only: there are no tests for single sources.

| Source (unsupported + supported, documents) | Best system (9 fair verifiers + 2 LettuceDetect) | Fair system (9 fair verifiers) | Bespoke-MiniCheck-7B (4-bit) | LettuceDetect v2 | Claim length only (no model) |
| --- | ---: | ---: | ---: | ---: | ---: |
| AggreFact-CNN ‡ (3 + 56, 40) | 0.571 | 0.601 | 0.679 | 0.226 | 0.235 |
| AggreFact-XSum (200 + 200, 366) | 0.836 | 0.841 | 0.838 | 0.768 | 0.491 |
| ClaimVerify (200 + 200, 318) | 0.861 | 0.864 | 0.836 | 0.849 | 0.565 |
| ExpertQA (200 + 200, 392) | 0.631 | 0.628 | 0.623 | 0.609 | 0.530 |
| FactCheck-GPT (200 + 200, 364) | 0.895 | 0.889 | 0.887 | 0.792 | 0.615 |
| Lfqa (200 + 200, 85) | 0.962 | 0.968 | 0.944 | 0.928 | 0.465 |
| Reveal (200 + 200, 388) | 0.968 | 0.966 | 0.956 | 0.942 | 0.667 |
| TofuEval-MediaS (172 + 200, 15) | 0.813 | 0.839 | 0.833 | 0.775 | 0.559 |
| TofuEval-MeetB (149 + 200, 15) | 0.847 | 0.859 | 0.852 | 0.769 | 0.502 |
| Wice (200 + 99, 297) | 0.931 | 0.930 | 0.920 | 0.818 | 0.564 |

‡ Fewer than 30 claims in one class, so not in the average.

## How the claims were chosen

The rules were applied in the order of the columns. The sample takes up to 200 supported and 200 unsupported claims per source.

| Source | Claims | Repeated or conflicting | Over 2,500 words | Overlaps earlier data | Left: unsupported / supported |
| --- | ---: | ---: | ---: | ---: | ---: |
| AggreFact-CNN | 558 | 0 | 0 | 499 | 3 / 56 |
| AggreFact-XSum | 558 | 0 | 0 | 2 | 271 / 285 |
| ClaimVerify | 1,088 | 2 | 157 | 0 | 250 / 679 |
| ExpertQA | 3,702 | 0 | 157 | 1 | 701 / 2,843 |
| FactCheck-GPT | 1,566 | 2 | 0 | 0 | 1,189 / 375 |
| Lfqa | 1,911 | 0 | 0 | 0 | 790 / 1,121 |
| RAGTruth (excluded) | 16,371 | — | — | 16,371 (check only) | — |
| Reveal | 1,710 | 10 | 0 | 22 | 1,299 / 379 |
| TofuEval-MediaS | 726 | 1 | 0 | 0 | 172 / 553 |
| TofuEval-MeetB | 772 | 3 | 0 | 0 | 149 / 620 |
| Wice | 358 | 0 | 39 | 0 | 220 / 99 |

## Limits

- MiniCheck, Bespoke-MiniCheck and FactCG were published with LLM-AggreFact results, so the benchmark may have influenced their development. It is new only for this project's systems.
- The claims are a balanced sample without RAGTruth or long documents, so these numbers cannot be compared with the public leaderboard.
- The overlap rule compares documents with RAGTruth, HaluEval and FaithBench. It cannot show whether a verifier's own training data included some of these sources.
- After this report is written, these claims are used up for tuning.
