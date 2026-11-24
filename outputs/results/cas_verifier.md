# CAS v1 NLI verifier in Stage 1

CAS v1 ([repository](https://github.com/Patiencewantae123/CAS-pregeneration-verification-RAG-)) checks retrieved passages against each other with `cross-encoder/nli-deberta-v3-base`. It scores each pair in both directions and averages the probabilities. Here that rule scores each sentence against its evidence, on CAS's own scale: contradiction 1, neutral 0.5, entailment 0. The score is that value's expectation, P(contradiction) + P(neutral) / 2. The threshold is tuned on RAGTruth validation, as for every Stage 1 verifier.

Screening sample (400 + 400 sentences per set), the same sentences as the screening run `results/01_diagnose_20261117T160128Z`; CAS ran on its own in `results/01_diagnose_20261123T040406Z`. It was added after the Stage 1 results were known, so no number in the paper includes it. Written by `scripts/08_cas.py`.

| Set | CAS AUROC [95% CI] | CAS balanced accuracy | Rank among 28 | Same model, one direction (AUROC) | Best fair verifier (AUROC) |
| --- | --- | ---: | ---: | ---: | --- |
| RAGTruth test | 0.566 [0.527, 0.605] | 0.552 | 27 | 0.557 | Bespoke-MiniCheck-7B (4-bit) (0.897) |
| HaluEval (output labels) | 0.581 [0.543, 0.620] | 0.549 | 27 | 0.586 | DeBERTa-v3-large zeroshot v2 (0.721) |
| HaluEval (exact labels) | 0.628 [0.590, 0.667] | 0.511 | 26 | 0.551 | DeBERTa-base long NLI (0.854) |
| FaithBench | 0.472 [0.431, 0.511] | 0.477 | 27 | 0.496 | FactCG-DeBERTa (0.671) |

**Paired AUROC differences** (2,000 paired bootstrap draws; n.s. = not significant after Holm correction over all 12 tests):

| Comparison | RAGTruth test | HaluEval (output labels) | HaluEval (exact labels) | FaithBench |
| --- | ---: | ---: | ---: | ---: |
| CAS − same model, one direction (what CAS's two-way rule adds) | +0.008 [-0.021, +0.037] (n.s.) | -0.005 [-0.039, +0.027] (n.s.) | +0.078 [+0.043, +0.115] | -0.024 [-0.052, +0.004] (n.s.) |
| DeBERTa-base long NLI − CAS (same size, drop-in replacement) | +0.243 [+0.199, +0.287] | +0.118 [+0.076, +0.162] | +0.226 [+0.187, +0.265] | +0.116 [+0.070, +0.163] |
| Best fair verifier − CAS | +0.331 [+0.289, +0.373] | +0.140 [+0.096, +0.183] | +0.226 [+0.187, +0.265] | +0.199 [+0.149, +0.249] |

**AUROC by rule-assigned error type** (each type against every supported sentence):

| Set | Error type (n) | CAS | Same model, one direction | DeBERTa-base long NLI |
| --- | --- | ---: | ---: | ---: |
| RAGTruth test | Entity (27) | 0.699 | 0.743 | 0.847 |
| RAGTruth test | Numeric (51) | 0.619 | 0.607 | 0.873 |
| RAGTruth test | Unresolved (320) | 0.543 | 0.532 | 0.796 |
| HaluEval (output labels) | Entity (73) | 0.723 | 0.860 | 0.888 |
| HaluEval (output labels) | Unresolved (310) | 0.545 | 0.519 | 0.651 |
| HaluEval (exact labels) | Entity (138) | 0.712 | 0.745 | 0.932 |
| HaluEval (exact labels) | Numeric (47) | 0.779 | 0.730 | 0.940 |
| HaluEval (exact labels) | Unresolved (198) | 0.520 | 0.355 | 0.780 |
| FaithBench | Entity (35) | 0.575 | 0.553 | 0.684 |
| FaithBench | Numeric (42) | 0.582 | 0.603 | 0.688 |
| FaithBench | Unresolved (319) | 0.444 | 0.473 | 0.563 |

Error types with fewer than 20 sentences are left out.
Speed on RAGTruth test, on this CPU: 0.90 sentences/s, against 2.04 for the one-direction reading; CAS runs every input twice.
