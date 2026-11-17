## Evaluation sets

Evaluated sample: class-balanced, per-set sizes in the table.

| Dataset | Status | Sentences (full set) | Unsupported (full set) | Evaluated | Evaluated unsupported |
| --- | --- | --- | --- | --- | --- |
| ragtruth_test | OK | 18,919 | 1,454 (7.7%) | 2,954 | 1,454 |
| halu_eval | OK | 127,426 | 63,332 (49.7%) | 800 | 400 |
| halu_eval_single | OK | 26,098 | 13,049 (50.0%) | 2,000 | 1,000 |
| faithbench | OK | 3,057 | 664 (21.7%) | 1,364 | 664 |
| llm_aggrefact | UNAVAILABLE: Could not load gated LLM-AggreFact. Confirm access at https://huggingface.co/datasets/lytang/LLM-AggreFact and authenticate with `hf auth login`; the dataset is licensed for evaluation only. | — | — | — | — |
| ragtruth_validation | OK | 11,655 | 1,036 (8.9%) | 1,000 | 500 |

## Error types of unsupported sentences (tagger: rules only)

| Dataset | NUMERIC | ENTITY | NEGATION | MULTI_PASSAGE | OTHER | UNRESOLVED |
| --- | --- | --- | --- | --- | --- | --- |
| ragtruth_test | 163 (11.2%) | 101 (6.9%) | 5 (0.3%) | 0 (0.0%) | 0 (0.0%) | 1185 (81.5%) |
| halu_eval | 10 (2.5%) | 73 (18.2%) | 7 (1.8%) | 0 (0.0%) | 0 (0.0%) | 310 (77.5%) |
| halu_eval_single | 112 (11.2%) | 323 (32.3%) | 51 (5.1%) | 0 (0.0%) | 0 (0.0%) | 514 (51.4%) |
| faithbench | 73 (11.0%) | 65 (9.8%) | 6 (0.9%) | 0 (0.0%) | 0 (0.0%) | 520 (78.3%) |

## Verifier recall by error type (n unsupported in parentheses)

| Verifier | Params | Dataset | NUMERIC | ENTITY | NEGATION | MULTI_PASSAGE | OTHER | UNRESOLVED | Balanced accuracy | AUROC | Sentences/s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FactCG-DeBERTa | 435M | ragtruth_test | 0.945 (163) | 0.950 (101) | 0.800 (5) | N/A | N/A | 0.742 (1185) | 0.798 | 0.875 | 0.5 |
| FactCG-DeBERTa | 435M | halu_eval | 0.800 (10) | 0.973 (73) | 0.714 (7) | N/A | N/A | 0.555 (310) | 0.656 | 0.693 | 0.5 |
| FactCG-DeBERTa | 435M | halu_eval_single | 0.982 (112) | 0.997 (323) | 0.961 (51) | N/A | N/A | 0.706 (514) | 0.807 | 0.851 | 4.6 |
| FactCG-DeBERTa | 435M | faithbench | 0.521 (73) | 0.523 (65) | 0.500 (6) | N/A | N/A | 0.185 (520) | 0.596 | 0.687 | 0.9 |
| MiniCheck-DeBERTa | 435M | ragtruth_test | 0.963 (163) | 0.931 (101) | 0.800 (5) | N/A | N/A | 0.787 (1185) | 0.770 | 0.835 | 0.7 |
| MiniCheck-DeBERTa | 435M | halu_eval | 0.900 (10) | 0.959 (73) | 0.714 (7) | N/A | N/A | 0.542 (310) | 0.630 | 0.662 | 0.7 |
| MiniCheck-DeBERTa | 435M | halu_eval_single | 0.991 (112) | 0.957 (323) | 0.941 (51) | N/A | N/A | 0.646 (514) | 0.714 | 0.732 | 5.7 |
| MiniCheck-DeBERTa | 435M | faithbench | 0.836 (73) | 0.446 (65) | 0.167 (6) | N/A | N/A | 0.310 (520) | 0.581 | 0.617 | 1.0 |
| MiniCheck-Flan-T5 | 783M | ragtruth_test | 0.883 (163) | 0.861 (101) | 0.600 (5) | N/A | N/A | 0.732 (1185) | 0.776 | 0.842 | 0.6 |
| MiniCheck-Flan-T5 | 783M | halu_eval | 0.700 (10) | 0.904 (73) | 0.714 (7) | N/A | N/A | 0.374 (310) | 0.625 | 0.645 | 0.6 |
| MiniCheck-Flan-T5 | 783M | halu_eval_single | 0.804 (112) | 0.950 (323) | 0.706 (51) | N/A | N/A | 0.453 (514) | 0.746 | 0.763 | 5.0 |
| MiniCheck-Flan-T5 | 783M | faithbench | 0.329 (73) | 0.323 (65) | 0.333 (6) | N/A | N/A | 0.104 (520) | 0.542 | 0.611 | 0.9 |
| DeBERTa-base long NLI | 184M | ragtruth_test | 0.865 (163) | 0.812 (101) | 0.600 (5) | N/A | N/A | 0.760 (1185) | 0.739 | 0.809 | 1.4 |
| DeBERTa-base long NLI | 184M | halu_eval | 0.700 (10) | 0.904 (73) | 0.571 (7) | N/A | N/A | 0.455 (310) | 0.631 | 0.699 | 1.5 |
| DeBERTa-base long NLI | 184M | halu_eval_single | 0.920 (112) | 0.913 (323) | 0.745 (51) | N/A | N/A | 0.586 (514) | 0.777 | 0.860 | 20.8 |
| DeBERTa-base long NLI | 184M | faithbench | 0.575 (73) | 0.385 (65) | 0.500 (6) | N/A | N/A | 0.202 (520) | 0.556 | 0.584 | 2.1 |
| DeBERTa-v3-large zeroshot v2 | 435M | ragtruth_test | 0.767 (163) | 0.703 (101) | 0.800 (5) | N/A | N/A | 0.712 (1185) | 0.730 | 0.795 | 0.8 |
| DeBERTa-v3-large zeroshot v2 | 435M | halu_eval | 0.800 (10) | 0.959 (73) | 0.857 (7) | N/A | N/A | 0.603 (310) | 0.665 | 0.721 | 1.0 |
| DeBERTa-v3-large zeroshot v2 | 435M | halu_eval_single | 0.964 (112) | 0.947 (323) | 0.961 (51) | N/A | N/A | 0.691 (514) | 0.755 | 0.798 | 6.3 |
| DeBERTa-v3-large zeroshot v2 | 435M | faithbench | 0.397 (73) | 0.246 (65) | 0.500 (6) | N/A | N/A | 0.213 (520) | 0.551 | 0.610 | 1.0 |
| ModernBERT-large zeroshot v2 | 396M | ragtruth_test | 0.761 (163) | 0.683 (101) | 0.600 (5) | N/A | N/A | 0.640 (1185) | 0.717 | 0.797 | 1.0 |
| ModernBERT-large zeroshot v2 | 396M | halu_eval | 1.000 (10) | 0.959 (73) | 0.857 (7) | N/A | N/A | 0.558 (310) | 0.647 | 0.698 | 1.1 |
| ModernBERT-large zeroshot v2 | 396M | halu_eval_single | 0.973 (112) | 0.966 (323) | 0.863 (51) | N/A | N/A | 0.597 (514) | 0.772 | 0.807 | 7.6 |
| ModernBERT-large zeroshot v2 | 396M | faithbench | 0.342 (73) | 0.277 (65) | 0.500 (6) | N/A | N/A | 0.129 (520) | 0.547 | 0.602 | 1.3 |
| HHEM-2.1-Open | 110M | ragtruth_test | 0.963 (163) | 0.881 (101) | 0.600 (5) | N/A | N/A | 0.648 (1185) | 0.726 | 0.808 | 1.7 |
| HHEM-2.1-Open | 110M | halu_eval | 0.900 (10) | 0.959 (73) | 1.000 (7) | N/A | N/A | 0.371 (310) | 0.604 | 0.633 | 1.6 |
| HHEM-2.1-Open | 110M | halu_eval_single | 0.946 (112) | 0.947 (323) | 0.980 (51) | N/A | N/A | 0.447 (514) | 0.709 | 0.714 | 20.6 |
| HHEM-2.1-Open | 110M | faithbench | 0.630 (73) | 0.354 (65) | 0.000 (6) | N/A | N/A | 0.187 (520) | 0.579 | 0.630 | 2.3 |
| AlignScore-large | 355M | ragtruth_test | 0.883 (163) | 0.881 (101) | 0.600 (5) | N/A | N/A | 0.658 (1185) | 0.726 | 0.781 | 1.3 |
| AlignScore-large | 355M | halu_eval | 0.800 (10) | 0.973 (73) | 0.571 (7) | N/A | N/A | 0.571 (310) | 0.645 | 0.685 | 1.2 |
| AlignScore-large | 355M | halu_eval_single | 0.991 (112) | 0.969 (323) | 0.882 (51) | N/A | N/A | 0.615 (514) | 0.756 | 0.788 | 7.0 |
| AlignScore-large | 355M | faithbench | 0.315 (73) | 0.277 (65) | 0.500 (6) | N/A | N/A | 0.179 (520) | 0.558 | 0.580 | 1.8 |
| LettuceDetect-large | 396M | ragtruth_test | 0.957 (163) | 0.950 (101) | 0.400 (5) | N/A | N/A | 0.730 (1185) | 0.848 | 0.918 | 1.0 |
| LettuceDetect-large | 396M | halu_eval | 0.900 (10) | 0.945 (73) | 0.571 (7) | N/A | N/A | 0.358 (310) | 0.588 | 0.619 | 1.0 |
| LettuceDetect-large | 396M | halu_eval_single | 1.000 (112) | 0.988 (323) | 0.902 (51) | N/A | N/A | 0.535 (514) | 0.658 | 0.724 | 4.7 |
| LettuceDetect-large | 396M | faithbench | 0.795 (73) | 0.569 (65) | 0.333 (6) | N/A | N/A | 0.179 (520) | 0.596 | 0.668 | 1.4 |
| Bespoke-MiniCheck-7B Q4 (Ollama) | 7.7B | ragtruth_test | 0.804 (163) | 0.772 (101) | 0.800 (5) | N/A | N/A | 0.738 (1185) | 0.815 | 0.896 | 0.4 |
| Bespoke-MiniCheck-7B Q4 (Ollama) | 7.7B | halu_eval | 0.800 (10) | 0.959 (73) | 0.714 (7) | N/A | N/A | 0.455 (310) | 0.639 | 0.663 | 0.1 |
| Bespoke-MiniCheck-7B Q4 (Ollama) | 7.7B | halu_eval_single | 0.964 (112) | 0.947 (323) | 0.765 (51) | N/A | N/A | 0.574 (514) | 0.771 | 0.789 | 0.5 |
| Bespoke-MiniCheck-7B Q4 (Ollama) | 7.7B | faithbench | 0.315 (73) | 0.246 (65) | 0.500 (6) | N/A | N/A | 0.146 (520) | 0.562 | 0.638 | 0.8 |

Notes:

- LettuceDetect-large: Trained on the RAGTruth train split; its RAGTruth scores are not a fair comparison.
- Bespoke-MiniCheck-7B Q4 (Ollama): 4-bit (Q4_K_M) build of Bespoke-MiniCheck-7B run with Ollama on CPU, not the bf16 reference weights.
