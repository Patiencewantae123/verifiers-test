## Evaluation sets

Evaluated sample: class-balanced, up to 200 per class.

| Dataset | Status | Sentences (full set) | Unsupported (full set) | Evaluated | Evaluated unsupported |
| --- | --- | --- | --- | --- | --- |
| ragtruth_test | OK | 18,919 | 1,454 (7.7%) | 400 | 200 |
| halu_eval | OK | 127,426 | 63,332 (49.7%) | 400 | 200 |
| llm_aggrefact | UNAVAILABLE: Could not load gated LLM-AggreFact. Confirm access at https://huggingface.co/datasets/lytang/LLM-AggreFact and authenticate with `hf auth login`; the dataset is licensed for evaluation only. | — | — | — | — |
| ragtruth_validation | OK | 11,655 | 1,036 (8.9%) | 400 | 200 |

## Error types of unsupported sentences (tagger: rules only)

| Dataset | NUMERIC | ENTITY | NEGATION | MULTI_PASSAGE | OTHER | UNRESOLVED |
| --- | --- | --- | --- | --- | --- | --- |
| ragtruth_test | 22 (11.0%) | 15 (7.5%) | 1 (0.5%) | 0 (0.0%) | 0 (0.0%) | 162 (81.0%) |
| halu_eval | 5 (2.5%) | 42 (21.0%) | 4 (2.0%) | 0 (0.0%) | 0 (0.0%) | 149 (74.5%) |

## Verifier recall by error type (n unsupported in parentheses)

| Verifier | Params | Dataset | NUMERIC | ENTITY | NEGATION | MULTI_PASSAGE | OTHER | UNRESOLVED | Balanced accuracy | Sentences/s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| HHEM-2.1-Open | 110M | ragtruth_test | 1.000 (22) | 0.867 (15) | 1.000 (1) | N/A | N/A | 0.636 (162) | 0.712 | 1.3 |
| HHEM-2.1-Open | 110M | halu_eval | 0.800 (5) | 0.929 (42) | 1.000 (4) | N/A | N/A | 0.362 (149) | 0.597 | 1.7 |
| DeBERTa-base long NLI | 184M | ragtruth_test | 1.000 (22) | 0.933 (15) | 1.000 (1) | N/A | N/A | 0.870 (162) | 0.738 | 1.1 |
| DeBERTa-base long NLI | 184M | halu_eval | 0.800 (5) | 0.905 (42) | 0.500 (4) | N/A | N/A | 0.550 (149) | 0.637 | 1.5 |
| RoBERTa-large MNLI | 356M | ragtruth_test | 0.773 (22) | 0.867 (15) | 1.000 (1) | N/A | N/A | 0.698 (162) | 0.607 | 1.1 |
| RoBERTa-large MNLI | 356M | halu_eval | 1.000 (5) | 0.976 (42) | 0.500 (4) | N/A | N/A | 0.705 (149) | 0.560 | 1.5 |
| MiniCheck-RoBERTa | 355M | ragtruth_test | 0.955 (22) | 1.000 (15) | 1.000 (1) | N/A | N/A | 0.741 (162) | 0.765 | 1.1 |
| MiniCheck-RoBERTa | 355M | halu_eval | 0.800 (5) | 0.952 (42) | 0.500 (4) | N/A | N/A | 0.557 (149) | 0.617 | 1.5 |
| LettuceDetect v2 | 308M | ragtruth_test | 1.000 (22) | 0.800 (15) | 0.000 (1) | N/A | N/A | 0.802 (162) | 0.853 | 2.2 |
| LettuceDetect v2 | 308M | halu_eval | 0.800 (5) | 0.976 (42) | 0.500 (4) | N/A | N/A | 0.349 (149) | 0.583 | 2.8 |
| LettuceDetect-large | 396M | ragtruth_test | 1.000 (22) | 1.000 (15) | 0.000 (1) | N/A | N/A | 0.827 (162) | 0.877 | 0.8 |
| LettuceDetect-large | 396M | halu_eval | 1.000 (5) | 0.976 (42) | 0.500 (4) | N/A | N/A | 0.389 (149) | 0.565 | 1.0 |
| DeBERTa-v3-large NLI | 435M | ragtruth_test | 0.773 (22) | 0.800 (15) | 1.000 (1) | N/A | N/A | 0.691 (162) | 0.742 | 0.7 |
| DeBERTa-v3-large NLI | 435M | halu_eval | 0.800 (5) | 0.929 (42) | 0.750 (4) | N/A | N/A | 0.450 (149) | 0.640 | 0.9 |
| MiniCheck-DeBERTa | 435M | ragtruth_test | 0.955 (22) | 1.000 (15) | 1.000 (1) | N/A | N/A | 0.858 (162) | 0.787 | 0.6 |
| MiniCheck-DeBERTa | 435M | halu_eval | 0.800 (5) | 0.952 (42) | 0.750 (4) | N/A | N/A | 0.557 (149) | 0.605 | 0.7 |
| FactCG-DeBERTa | 435M | ragtruth_test | 1.000 (22) | 1.000 (15) | 1.000 (1) | N/A | N/A | 0.907 (162) | 0.775 | 0.4 |
| FactCG-DeBERTa | 435M | halu_eval | 0.800 (5) | 0.976 (42) | 0.500 (4) | N/A | N/A | 0.651 (149) | 0.655 | 0.5 |
| AlignScore-base | 125M | ragtruth_test | 0.909 (22) | 1.000 (15) | 1.000 (1) | N/A | N/A | 0.593 (162) | 0.657 | 3.3 |
| AlignScore-base | 125M | halu_eval | 0.800 (5) | 0.929 (42) | 0.750 (4) | N/A | N/A | 0.591 (149) | 0.627 | 3.9 |
| MiniCheck-Flan-T5 | 783M | ragtruth_test | 1.000 (22) | 0.867 (15) | 1.000 (1) | N/A | N/A | 0.864 (162) | 0.752 | 0.4 |
| MiniCheck-Flan-T5 | 783M | halu_eval | 0.800 (5) | 0.929 (42) | 0.750 (4) | N/A | N/A | 0.510 (149) | 0.633 | 0.6 |
| AlignScore-large | 355M | ragtruth_test | 1.000 (22) | 1.000 (15) | 1.000 (1) | N/A | N/A | 0.747 (162) | 0.703 | 1.0 |
| AlignScore-large | 355M | halu_eval | 1.000 (5) | 0.952 (42) | 0.500 (4) | N/A | N/A | 0.631 (149) | 0.610 | 1.2 |

Notes:

- LettuceDetect v2: Trained on RAGTruth data; its RAGTruth scores are not a fair comparison.
- LettuceDetect-large: Trained on the RAGTruth train split; its RAGTruth scores are not a fair comparison.
