## Evaluation sets

Evaluated sample: class-balanced, up to 200 per class.

| Dataset | Status | Sentences (full set) | Unsupported (full set) | Evaluated | Evaluated unsupported |
| --- | --- | --- | --- | --- | --- |
| ragtruth_test | OK | 18,919 | 1,454 (7.7%) | 400 | 200 |
| halu_eval | OK | 127,426 | 63,332 (49.7%) | 400 | 200 |
| llm_aggrefact | UNAVAILABLE: Could not load gated LLM-AggreFact. Confirm access at https://huggingface.co/datasets/lytang/LLM-AggreFact and authenticate with `hf auth login`; the dataset is licensed for evaluation only. | — | — | — | — |
| ragtruth_validation | OK | 11,655 | 1,036 (8.9%) | 400 | 200 |

## Error types of unsupported sentences (tagger: rules + LLM)

| Dataset | NUMERIC | ENTITY | NEGATION | MULTI_PASSAGE | OTHER | UNRESOLVED |
| --- | --- | --- | --- | --- | --- | --- |
| ragtruth_test | 23 (11.5%) | 122 (61.0%) | 1 (0.5%) | 0 (0.0%) | 54 (27.0%) | 0 (0.0%) |
| halu_eval | 6 (3.0%) | 144 (72.0%) | 9 (4.5%) | 0 (0.0%) | 41 (20.5%) | 0 (0.0%) |

## Verifier recall by error type (n unsupported in parentheses)

| Verifier | Params | Dataset | NUMERIC | ENTITY | NEGATION | MULTI_PASSAGE | OTHER | UNRESOLVED | Balanced accuracy | AUROC | Sentences/s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| HHEM-2.1-Open | 110M | ragtruth_test | 1.000 (23) | 0.648 (122) | 1.000 (1) | N/A | 0.667 (54) | N/A | 0.712 | 0.793 | 1.3 |
| HHEM-2.1-Open | 110M | halu_eval | 0.667 (6) | 0.521 (144) | 0.778 (9) | N/A | 0.366 (41) | N/A | 0.597 | 0.621 | 1.7 |
| DeBERTa-base long NLI | 184M | ragtruth_test | 1.000 (23) | 0.893 (122) | 1.000 (1) | N/A | 0.833 (54) | N/A | 0.738 | 0.813 | 1.1 |
| DeBERTa-base long NLI | 184M | halu_eval | 0.833 (6) | 0.674 (144) | 0.556 (9) | N/A | 0.463 (41) | N/A | 0.637 | 0.710 | 1.5 |
| RoBERTa-large MNLI | 356M | ragtruth_test | 0.783 (23) | 0.631 (122) | 1.000 (1) | N/A | 0.889 (54) | N/A | 0.607 | 0.624 | 1.1 |
| RoBERTa-large MNLI | 356M | halu_eval | 0.833 (6) | 0.799 (144) | 0.667 (9) | N/A | 0.659 (41) | N/A | 0.560 | 0.614 | 1.5 |
| DeBERTa-v3-large NLI | 435M | ragtruth_test | 0.783 (23) | 0.697 (122) | 1.000 (1) | N/A | 0.704 (54) | N/A | 0.742 | 0.814 | 0.7 |
| DeBERTa-v3-large NLI | 435M | halu_eval | 0.833 (6) | 0.632 (144) | 0.556 (9) | N/A | 0.293 (41) | N/A | 0.640 | 0.669 | 0.9 |
| DeBERTa-v3-base NLI | 184M | ragtruth_test | 0.783 (23) | 0.607 (122) | 1.000 (1) | N/A | 0.685 (54) | N/A | 0.693 | 0.731 | 2.0 |
| DeBERTa-v3-base NLI | 184M | halu_eval | 0.667 (6) | 0.604 (144) | 0.444 (9) | N/A | 0.439 (41) | N/A | 0.617 | 0.640 | 2.8 |
| BART-large MNLI | 407M | ragtruth_test | 0.957 (23) | 0.582 (122) | 1.000 (1) | N/A | 0.593 (54) | N/A | 0.657 | 0.702 | 0.9 |
| BART-large MNLI | 407M | halu_eval | 1.000 (6) | 0.667 (144) | 0.556 (9) | N/A | 0.268 (41) | N/A | 0.550 | 0.616 | 1.2 |
| RoBERTa-large ANLI | 355M | ragtruth_test | 1.000 (23) | 0.697 (122) | 1.000 (1) | N/A | 0.778 (54) | N/A | 0.650 | 0.721 | 1.2 |
| RoBERTa-large ANLI | 355M | halu_eval | 0.833 (6) | 0.681 (144) | 0.667 (9) | N/A | 0.537 (41) | N/A | 0.593 | 0.622 | 1.5 |
| ALBERT-xlarge VitaminC | 59M | ragtruth_test | 1.000 (23) | 0.877 (122) | 1.000 (1) | N/A | 0.870 (54) | N/A | 0.708 | 0.791 | 0.2 |
| ALBERT-xlarge VitaminC | 59M | halu_eval | 0.833 (6) | 0.750 (144) | 0.667 (9) | N/A | 0.512 (41) | N/A | 0.568 | 0.605 | 0.3 |
| CrossEncoder DeBERTa-v3-base | 184M | ragtruth_test | 0.913 (23) | 0.779 (122) | 1.000 (1) | N/A | 0.852 (54) | N/A | 0.530 | 0.534 | 1.7 |
| CrossEncoder DeBERTa-v3-base | 184M | halu_eval | 1.000 (6) | 0.826 (144) | 0.667 (9) | N/A | 0.902 (41) | N/A | 0.520 | 0.558 | 2.5 |
| DeBERTa-v3-large zeroshot v2 | 435M | ragtruth_test | 0.696 (23) | 0.713 (122) | 1.000 (1) | N/A | 0.741 (54) | N/A | 0.742 | 0.809 | 0.7 |
| DeBERTa-v3-large zeroshot v2 | 435M | halu_eval | 0.667 (6) | 0.681 (144) | 0.778 (9) | N/A | 0.537 (41) | N/A | 0.647 | 0.706 | 1.0 |
| ModernBERT-large zeroshot v2 | 396M | ragtruth_test | 0.957 (23) | 0.721 (122) | 1.000 (1) | N/A | 0.704 (54) | N/A | 0.718 | 0.787 | 0.9 |
| ModernBERT-large zeroshot v2 | 396M | halu_eval | 1.000 (6) | 0.750 (144) | 0.778 (9) | N/A | 0.561 (41) | N/A | 0.657 | 0.692 | 1.1 |
| BGE-M3 zeroshot v2 | 568M | ragtruth_test | 0.870 (23) | 0.779 (122) | 1.000 (1) | N/A | 0.648 (54) | N/A | 0.725 | 0.777 | 0.9 |
| BGE-M3 zeroshot v2 | 568M | halu_eval | 0.667 (6) | 0.611 (144) | 0.333 (9) | N/A | 0.341 (41) | N/A | 0.595 | 0.654 | 1.0 |
| AlignScore-base | 125M | ragtruth_test | 0.913 (23) | 0.615 (122) | 1.000 (1) | N/A | 0.648 (54) | N/A | 0.657 | 0.745 | 3.3 |
| AlignScore-base | 125M | halu_eval | 0.667 (6) | 0.722 (144) | 0.556 (9) | N/A | 0.512 (41) | N/A | 0.627 | 0.669 | 3.9 |
| AlignScore-large | 355M | ragtruth_test | 1.000 (23) | 0.779 (122) | 1.000 (1) | N/A | 0.741 (54) | N/A | 0.703 | 0.765 | 1.0 |
| AlignScore-large | 355M | halu_eval | 1.000 (6) | 0.736 (144) | 0.667 (9) | N/A | 0.561 (41) | N/A | 0.610 | 0.666 | 1.2 |
| MiniCheck-RoBERTa | 355M | ragtruth_test | 0.957 (23) | 0.754 (122) | 1.000 (1) | N/A | 0.778 (54) | N/A | 0.765 | 0.834 | 1.1 |
| MiniCheck-RoBERTa | 355M | halu_eval | 0.833 (6) | 0.701 (144) | 0.556 (9) | N/A | 0.439 (41) | N/A | 0.617 | 0.662 | 1.5 |
| MiniCheck-DeBERTa | 435M | ragtruth_test | 0.957 (23) | 0.885 (122) | 1.000 (1) | N/A | 0.833 (54) | N/A | 0.787 | 0.852 | 0.6 |
| MiniCheck-DeBERTa | 435M | halu_eval | 0.833 (6) | 0.708 (144) | 0.667 (9) | N/A | 0.415 (41) | N/A | 0.605 | 0.643 | 0.7 |
| FactCG-DeBERTa | 435M | ragtruth_test | 1.000 (23) | 0.934 (122) | 1.000 (1) | N/A | 0.870 (54) | N/A | 0.775 | 0.887 | 0.4 |
| FactCG-DeBERTa | 435M | halu_eval | 0.833 (6) | 0.764 (144) | 0.667 (9) | N/A | 0.561 (41) | N/A | 0.655 | 0.679 | 0.5 |
| MiniCheck-Flan-T5 | 783M | ragtruth_test | 1.000 (23) | 0.893 (122) | 1.000 (1) | N/A | 0.796 (54) | N/A | 0.752 | 0.855 | 0.4 |
| MiniCheck-Flan-T5 | 783M | halu_eval | 0.833 (6) | 0.681 (144) | 0.556 (9) | N/A | 0.341 (41) | N/A | 0.633 | 0.647 | 0.6 |
| LettuceDetect v2 | 308M | ragtruth_test | 1.000 (23) | 0.852 (122) | 0.000 (1) | N/A | 0.685 (54) | N/A | 0.853 | 0.909 | 2.2 |
| LettuceDetect v2 | 308M | halu_eval | 0.667 (6) | 0.576 (144) | 0.444 (9) | N/A | 0.195 (41) | N/A | 0.583 | 0.617 | 2.8 |
| LettuceDetect-large | 396M | ragtruth_test | 1.000 (23) | 0.885 (122) | 0.000 (1) | N/A | 0.741 (54) | N/A | 0.877 | 0.918 | 0.8 |
| LettuceDetect-large | 396M | halu_eval | 0.833 (6) | 0.583 (144) | 0.333 (9) | N/A | 0.341 (41) | N/A | 0.565 | 0.615 | 1.0 |
| Qwen2.5-0.5B judge | 494M | ragtruth_test | 0.870 (23) | 0.730 (122) | 1.000 (1) | N/A | 0.796 (54) | N/A | 0.585 | 0.578 | 0.8 |
| Qwen2.5-0.5B judge | 494M | halu_eval | 1.000 (6) | 0.868 (144) | 1.000 (9) | N/A | 0.707 (41) | N/A | 0.505 | 0.500 | 1.1 |
| Qwen3-0.6B judge | 752M | ragtruth_test | 0.913 (23) | 0.656 (122) | 1.000 (1) | N/A | 0.667 (54) | N/A | 0.702 | 0.761 | 0.6 |
| Qwen3-0.6B judge | 752M | halu_eval | 0.833 (6) | 0.632 (144) | 0.667 (9) | N/A | 0.341 (41) | N/A | 0.532 | 0.569 | 0.8 |
| Qwen3-1.7B judge | 2.0B | ragtruth_test | 0.522 (23) | 0.385 (122) | 1.000 (1) | N/A | 0.315 (54) | N/A | 0.660 | 0.733 | 0.3 |
| Qwen3-1.7B judge | 2.0B | halu_eval | 0.500 (6) | 0.444 (144) | 0.333 (9) | N/A | 0.195 (41) | N/A | 0.615 | 0.615 | 0.3 |
| Granite Guardian 3.2 | 3.3B | ragtruth_test | 0.609 (23) | 0.541 (122) | 1.000 (1) | N/A | 0.481 (54) | N/A | 0.685 | 0.775 | 0.2 |
| Granite Guardian 3.2 | 3.3B | halu_eval | 0.667 (6) | 0.403 (144) | 0.333 (9) | N/A | 0.098 (41) | N/A | 0.597 | 0.623 | 0.2 |
| Bespoke-MiniCheck-7B | 7.7B | NOT_RUN: Needs a CUDA GPU; a 7.7B-parameter model is impractical on CPU. | — | — | — | — | — | — | — | — | — |
| LLM judge (llama3.1:8b-ctx8k) | — | ragtruth_test | 0.522 (23) | 0.459 (122) | 0.000 (1) | N/A | 0.407 (54) | N/A | 0.680 | 0.681 | 0.1 |
| LLM judge (llama3.1:8b-ctx8k) | — | halu_eval | 0.833 (6) | 0.688 (144) | 0.778 (9) | N/A | 0.415 (41) | N/A | 0.650 | 0.675 | 0.1 |
| SelfCheckGPT | — | INCOMPATIBLE: Official SelfCheckGPT inputs are sampled generations, not the retrieved passages available in this task. | — | — | — | — | — | — | — | — | — |

Notes:

- LettuceDetect v2: Trained on RAGTruth data; its RAGTruth scores are not a fair comparison.
- LettuceDetect-large: Trained on the RAGTruth train split; its RAGTruth scores are not a fair comparison.
