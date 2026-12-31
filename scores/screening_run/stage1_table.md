## Evaluation sets

Evaluated sample: class-balanced, up to 400 per class.

| Dataset | Status | Sentences (full set) | Unsupported (full set) | Evaluated | Evaluated unsupported |
| --- | --- | --- | --- | --- | --- |
| ragtruth_test | OK | 18,919 | 1,454 (7.7%) | 800 | 400 |
| halu_eval | OK | 127,426 | 63,332 (49.7%) | 800 | 400 |
| halu_eval_single | OK | 26,098 | 13,049 (50.0%) | 800 | 400 |
| faithbench | OK | 3,057 | 664 (21.7%) | 800 | 400 |
| llm_aggrefact | UNAVAILABLE: Could not load gated LLM-AggreFact. Confirm access at https://huggingface.co/datasets/lytang/LLM-AggreFact and authenticate with `hf auth login`; the dataset is licensed for evaluation only. | — | — | — | — |
| ragtruth_validation | OK | 11,655 | 1,036 (8.9%) | 800 | 400 |

## Error types of unsupported sentences (tagger: rules only)

| Dataset | NUMERIC | ENTITY | NEGATION | MULTI_PASSAGE | OTHER | UNRESOLVED |
| --- | --- | --- | --- | --- | --- | --- |
| ragtruth_test | 51 (12.8%) | 27 (6.8%) | 2 (0.5%) | 0 (0.0%) | 0 (0.0%) | 320 (80.0%) |
| halu_eval | 10 (2.5%) | 73 (18.2%) | 7 (1.8%) | 0 (0.0%) | 0 (0.0%) | 310 (77.5%) |
| halu_eval_single | 47 (11.8%) | 138 (34.5%) | 17 (4.2%) | 0 (0.0%) | 0 (0.0%) | 198 (49.5%) |
| faithbench | 42 (10.5%) | 35 (8.8%) | 4 (1.0%) | 0 (0.0%) | 0 (0.0%) | 319 (79.8%) |

## Verifier recall by error type (n unsupported in parentheses)

| Verifier | Params | Dataset | NUMERIC | ENTITY | NEGATION | MULTI_PASSAGE | OTHER | UNRESOLVED | Balanced accuracy | AUROC | Sentences/s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| HHEM-2.1-Open | 110M | ragtruth_test | 0.961 (51) | 0.889 (27) | 0.500 (2) | N/A | N/A | 0.678 (320) | 0.738 | 0.811 | 1.7 |
| HHEM-2.1-Open | 110M | halu_eval | 0.900 (10) | 0.959 (73) | 1.000 (7) | N/A | N/A | 0.384 (310) | 0.607 | 0.633 | 1.6 |
| HHEM-2.1-Open | 110M | halu_eval_single | 1.000 (47) | 0.935 (138) | 1.000 (17) | N/A | N/A | 0.465 (198) | 0.718 | 0.719 | 20.6 |
| HHEM-2.1-Open | 110M | faithbench | 0.643 (42) | 0.457 (35) | 0.000 (4) | N/A | N/A | 0.201 (319) | 0.585 | 0.639 | 2.3 |
| DeBERTa-base long NLI | 184M | ragtruth_test | 0.902 (51) | 0.852 (27) | 0.500 (2) | N/A | N/A | 0.791 (320) | 0.750 | 0.809 | 1.4 |
| DeBERTa-base long NLI | 184M | halu_eval | 0.700 (10) | 0.904 (73) | 0.571 (7) | N/A | N/A | 0.458 (310) | 0.633 | 0.699 | 1.5 |
| DeBERTa-base long NLI | 184M | halu_eval_single | 0.894 (47) | 0.877 (138) | 0.706 (17) | N/A | N/A | 0.571 (198) | 0.772 | 0.854 | 20.8 |
| DeBERTa-base long NLI | 184M | faithbench | 0.476 (42) | 0.343 (35) | 0.500 (4) | N/A | N/A | 0.229 (319) | 0.557 | 0.588 | 2.1 |
| RoBERTa-large MNLI | 356M | ragtruth_test | 0.765 (51) | 0.889 (27) | 1.000 (2) | N/A | N/A | 0.713 (320) | 0.601 | 0.635 | 1.2 |
| RoBERTa-large MNLI | 356M | halu_eval | 1.000 (10) | 0.973 (73) | 0.714 (7) | N/A | N/A | 0.739 (310) | 0.586 | 0.635 | 1.5 |
| RoBERTa-large MNLI | 356M | halu_eval_single | 0.979 (47) | 0.913 (138) | 1.000 (17) | N/A | N/A | 0.495 (198) | 0.734 | 0.722 | 6.9 |
| RoBERTa-large MNLI | 356M | faithbench | 0.405 (42) | 0.257 (35) | 0.500 (4) | N/A | N/A | 0.386 (319) | 0.489 | 0.490 | 1.7 |
| DeBERTa-v3-large NLI | 435M | ragtruth_test | 0.824 (51) | 0.815 (27) | 0.500 (2) | N/A | N/A | 0.684 (320) | 0.736 | 0.807 | 0.7 |
| DeBERTa-v3-large NLI | 435M | halu_eval | 0.800 (10) | 0.959 (73) | 0.857 (7) | N/A | N/A | 0.487 (310) | 0.660 | 0.690 | 0.9 |
| DeBERTa-v3-large NLI | 435M | halu_eval_single | 0.979 (47) | 0.957 (138) | 0.882 (17) | N/A | N/A | 0.611 (198) | 0.762 | 0.804 | 5.5 |
| DeBERTa-v3-large NLI | 435M | faithbench | 0.310 (42) | 0.143 (35) | 0.500 (4) | N/A | N/A | 0.163 (319) | 0.540 | 0.577 | 1.1 |
| DeBERTa-v3-base NLI | 184M | ragtruth_test | 0.863 (51) | 0.852 (27) | 0.500 (2) | N/A | N/A | 0.688 (320) | 0.675 | 0.732 | 2.1 |
| DeBERTa-v3-base NLI | 184M | halu_eval | 0.800 (10) | 0.959 (73) | 0.714 (7) | N/A | N/A | 0.555 (310) | 0.607 | 0.645 | 2.8 |
| DeBERTa-v3-base NLI | 184M | halu_eval_single | 0.979 (47) | 0.942 (138) | 0.765 (17) | N/A | N/A | 0.636 (198) | 0.685 | 0.746 | 18.1 |
| DeBERTa-v3-base NLI | 184M | faithbench | 0.405 (42) | 0.371 (35) | 0.500 (4) | N/A | N/A | 0.213 (319) | 0.521 | 0.536 | 3.6 |
| BART-large MNLI | 407M | ragtruth_test | 0.843 (51) | 0.667 (27) | 1.000 (2) | N/A | N/A | 0.600 (320) | 0.667 | 0.712 | 0.9 |
| BART-large MNLI | 407M | halu_eval | 0.900 (10) | 0.973 (73) | 0.714 (7) | N/A | N/A | 0.503 (310) | 0.576 | 0.621 | 1.2 |
| BART-large MNLI | 407M | halu_eval_single | 0.957 (47) | 0.957 (138) | 0.941 (17) | N/A | N/A | 0.652 (198) | 0.561 | 0.715 | 5.5 |
| BART-large MNLI | 407M | faithbench | 0.262 (42) | 0.171 (35) | 0.500 (4) | N/A | N/A | 0.157 (319) | 0.501 | 0.525 | 1.4 |
| RoBERTa-large ANLI | 355M | ragtruth_test | 0.902 (51) | 0.889 (27) | 0.500 (2) | N/A | N/A | 0.703 (320) | 0.667 | 0.736 | 1.3 |
| RoBERTa-large ANLI | 355M | halu_eval | 0.800 (10) | 0.945 (73) | 0.714 (7) | N/A | N/A | 0.613 (310) | 0.621 | 0.658 | 1.5 |
| RoBERTa-large ANLI | 355M | halu_eval_single | 0.979 (47) | 0.906 (138) | 0.706 (17) | N/A | N/A | 0.556 (198) | 0.750 | 0.766 | 6.7 |
| RoBERTa-large ANLI | 355M | faithbench | 0.143 (42) | 0.057 (35) | 0.500 (4) | N/A | N/A | 0.166 (319) | 0.532 | 0.534 | 1.8 |
| ALBERT-xlarge VitaminC | 59M | ragtruth_test | 0.961 (51) | 0.889 (27) | 0.500 (2) | N/A | N/A | 0.794 (320) | 0.716 | 0.788 | 0.3 |
| ALBERT-xlarge VitaminC | 59M | halu_eval | 0.900 (10) | 0.986 (73) | 0.857 (7) | N/A | N/A | 0.542 (310) | 0.607 | 0.630 | 0.3 |
| ALBERT-xlarge VitaminC | 59M | halu_eval_single | 1.000 (47) | 0.971 (138) | 0.941 (17) | N/A | N/A | 0.657 (198) | 0.725 | 0.761 | 1.7 |
| ALBERT-xlarge VitaminC | 59M | faithbench | 0.595 (42) | 0.457 (35) | 0.500 (4) | N/A | N/A | 0.270 (319) | 0.544 | 0.590 | 0.4 |
| CrossEncoder DeBERTa-v3-base | 184M | ragtruth_test | 0.902 (51) | 1.000 (27) | 1.000 (2) | N/A | N/A | 0.809 (320) | 0.540 | 0.557 | 2.0 |
| CrossEncoder DeBERTa-v3-base | 184M | halu_eval | 0.900 (10) | 0.959 (73) | 0.857 (7) | N/A | N/A | 0.845 (310) | 0.518 | 0.586 | 2.5 |
| CrossEncoder DeBERTa-v3-base | 184M | halu_eval_single | 1.000 (47) | 0.957 (138) | 0.824 (17) | N/A | N/A | 0.591 (198) | 0.459 | 0.551 | 16.6 |
| CrossEncoder DeBERTa-v3-base | 184M | faithbench | 0.619 (42) | 0.486 (35) | 0.500 (4) | N/A | N/A | 0.398 (319) | 0.510 | 0.496 | 3.3 |
| DeBERTa-v3-large zeroshot v2 | 435M | ragtruth_test | 0.745 (51) | 0.741 (27) | 0.500 (2) | N/A | N/A | 0.713 (320) | 0.739 | 0.803 | 0.8 |
| DeBERTa-v3-large zeroshot v2 | 435M | halu_eval | 0.800 (10) | 0.959 (73) | 0.857 (7) | N/A | N/A | 0.581 (310) | 0.659 | 0.721 | 1.0 |
| DeBERTa-v3-large zeroshot v2 | 435M | halu_eval_single | 0.979 (47) | 0.920 (138) | 1.000 (17) | N/A | N/A | 0.677 (198) | 0.752 | 0.787 | 6.3 |
| DeBERTa-v3-large zeroshot v2 | 435M | faithbench | 0.333 (42) | 0.257 (35) | 0.500 (4) | N/A | N/A | 0.207 (319) | 0.549 | 0.603 | 1.0 |
| ModernBERT-large zeroshot v2 | 396M | ragtruth_test | 0.922 (51) | 0.852 (27) | 0.500 (2) | N/A | N/A | 0.719 (320) | 0.728 | 0.787 | 1.0 |
| ModernBERT-large zeroshot v2 | 396M | halu_eval | 1.000 (10) | 0.973 (73) | 0.857 (7) | N/A | N/A | 0.635 (310) | 0.657 | 0.698 | 1.1 |
| ModernBERT-large zeroshot v2 | 396M | halu_eval_single | 0.979 (47) | 0.964 (138) | 0.941 (17) | N/A | N/A | 0.667 (198) | 0.775 | 0.797 | 7.6 |
| ModernBERT-large zeroshot v2 | 396M | faithbench | 0.429 (42) | 0.400 (35) | 0.500 (4) | N/A | N/A | 0.213 (319) | 0.550 | 0.613 | 1.3 |
| BGE-M3 zeroshot v2 | 568M | ragtruth_test | 0.765 (51) | 0.852 (27) | 1.000 (2) | N/A | N/A | 0.681 (320) | 0.705 | 0.767 | 0.9 |
| BGE-M3 zeroshot v2 | 568M | halu_eval | 0.900 (10) | 0.932 (73) | 0.571 (7) | N/A | N/A | 0.442 (310) | 0.601 | 0.664 | 1.0 |
| BGE-M3 zeroshot v2 | 568M | halu_eval_single | 0.936 (47) | 0.949 (138) | 0.824 (17) | N/A | N/A | 0.510 (198) | 0.750 | 0.773 | 6.2 |
| BGE-M3 zeroshot v2 | 568M | faithbench | 0.333 (42) | 0.457 (35) | 0.500 (4) | N/A | N/A | 0.166 (319) | 0.566 | 0.628 | 1.3 |
| AlignScore-base | 125M | ragtruth_test | 0.961 (51) | 0.963 (27) | 0.500 (2) | N/A | N/A | 0.659 (320) | 0.690 | 0.757 | 4.3 |
| AlignScore-base | 125M | halu_eval | 0.900 (10) | 0.973 (73) | 0.714 (7) | N/A | N/A | 0.606 (310) | 0.644 | 0.671 | 3.9 |
| AlignScore-base | 125M | halu_eval_single | 1.000 (47) | 0.949 (138) | 0.765 (17) | N/A | N/A | 0.611 (198) | 0.746 | 0.770 | 20.1 |
| AlignScore-base | 125M | faithbench | 0.452 (42) | 0.371 (35) | 0.500 (4) | N/A | N/A | 0.251 (319) | 0.544 | 0.594 | 6.1 |
| AlignScore-large | 355M | ragtruth_test | 0.902 (51) | 0.852 (27) | 0.500 (2) | N/A | N/A | 0.606 (320) | 0.698 | 0.768 | 1.3 |
| AlignScore-large | 355M | halu_eval | 0.800 (10) | 0.973 (73) | 0.571 (7) | N/A | N/A | 0.571 (310) | 0.645 | 0.685 | 1.2 |
| AlignScore-large | 355M | halu_eval_single | 1.000 (47) | 0.957 (138) | 0.882 (17) | N/A | N/A | 0.621 (198) | 0.751 | 0.791 | 7.0 |
| AlignScore-large | 355M | faithbench | 0.262 (42) | 0.314 (35) | 0.500 (4) | N/A | N/A | 0.172 (319) | 0.554 | 0.576 | 1.8 |
| MiniCheck-RoBERTa | 355M | ragtruth_test | 0.941 (51) | 0.963 (27) | 0.500 (2) | N/A | N/A | 0.719 (320) | 0.765 | 0.826 | 1.3 |
| MiniCheck-RoBERTa | 355M | halu_eval | 0.900 (10) | 0.973 (73) | 0.714 (7) | N/A | N/A | 0.568 (310) | 0.641 | 0.677 | 1.5 |
| MiniCheck-RoBERTa | 355M | halu_eval_single | 1.000 (47) | 0.949 (138) | 0.941 (17) | N/A | N/A | 0.657 (198) | 0.716 | 0.763 | 6.0 |
| MiniCheck-RoBERTa | 355M | faithbench | 0.714 (42) | 0.429 (35) | 0.500 (4) | N/A | N/A | 0.251 (319) | 0.597 | 0.662 | 1.9 |
| MiniCheck-DeBERTa | 435M | ragtruth_test | 0.961 (51) | 0.963 (27) | 0.500 (2) | N/A | N/A | 0.800 (320) | 0.777 | 0.848 | 0.7 |
| MiniCheck-DeBERTa | 435M | halu_eval | 0.900 (10) | 0.959 (73) | 0.714 (7) | N/A | N/A | 0.542 (310) | 0.630 | 0.662 | 0.7 |
| MiniCheck-DeBERTa | 435M | halu_eval_single | 0.979 (47) | 0.957 (138) | 0.882 (17) | N/A | N/A | 0.626 (198) | 0.706 | 0.726 | 5.7 |
| MiniCheck-DeBERTa | 435M | faithbench | 0.833 (42) | 0.514 (35) | 0.250 (4) | N/A | N/A | 0.301 (319) | 0.579 | 0.614 | 1.0 |
| FactCG-DeBERTa | 435M | ragtruth_test | 1.000 (51) | 0.963 (27) | 0.500 (2) | N/A | N/A | 0.872 (320) | 0.779 | 0.884 | 0.5 |
| FactCG-DeBERTa | 435M | halu_eval | 0.800 (10) | 0.973 (73) | 0.714 (7) | N/A | N/A | 0.635 (310) | 0.661 | 0.693 | 0.5 |
| FactCG-DeBERTa | 435M | halu_eval_single | 1.000 (47) | 1.000 (138) | 0.941 (17) | N/A | N/A | 0.803 (198) | 0.800 | 0.846 | 4.6 |
| FactCG-DeBERTa | 435M | faithbench | 0.619 (42) | 0.686 (35) | 0.500 (4) | N/A | N/A | 0.339 (319) | 0.626 | 0.671 | 0.9 |
| MiniCheck-Flan-T5 | 783M | ragtruth_test | 0.961 (51) | 0.889 (27) | 0.500 (2) | N/A | N/A | 0.803 (320) | 0.778 | 0.855 | 0.6 |
| MiniCheck-Flan-T5 | 783M | halu_eval | 0.800 (10) | 0.932 (73) | 0.714 (7) | N/A | N/A | 0.423 (310) | 0.625 | 0.645 | 0.6 |
| MiniCheck-Flan-T5 | 783M | halu_eval_single | 0.915 (47) | 0.949 (138) | 0.765 (17) | N/A | N/A | 0.530 (198) | 0.758 | 0.763 | 5.0 |
| MiniCheck-Flan-T5 | 783M | faithbench | 0.381 (42) | 0.457 (35) | 0.250 (4) | N/A | N/A | 0.176 (319) | 0.560 | 0.597 | 0.9 |
| LettuceDetect v2 | 308M | ragtruth_test | 1.000 (51) | 0.889 (27) | 0.500 (2) | N/A | N/A | 0.803 (320) | 0.851 | 0.906 | 2.5 |
| LettuceDetect v2 | 308M | halu_eval | 0.900 (10) | 0.945 (73) | 0.571 (7) | N/A | N/A | 0.429 (310) | 0.586 | 0.627 | 2.8 |
| LettuceDetect v2 | 308M | halu_eval_single | 1.000 (47) | 0.978 (138) | 1.000 (17) | N/A | N/A | 0.662 (198) | 0.702 | 0.799 | 11.0 |
| LettuceDetect v2 | 308M | faithbench | 0.881 (42) | 0.657 (35) | 0.250 (4) | N/A | N/A | 0.292 (319) | 0.629 | 0.711 | 3.6 |
| LettuceDetect-large | 396M | ragtruth_test | 0.980 (51) | 0.963 (27) | 0.000 (2) | N/A | N/A | 0.784 (320) | 0.871 | 0.918 | 1.0 |
| LettuceDetect-large | 396M | halu_eval | 0.900 (10) | 0.945 (73) | 0.571 (7) | N/A | N/A | 0.358 (310) | 0.588 | 0.619 | 1.0 |
| LettuceDetect-large | 396M | halu_eval_single | 1.000 (47) | 0.986 (138) | 0.765 (17) | N/A | N/A | 0.576 (198) | 0.659 | 0.731 | 4.7 |
| LettuceDetect-large | 396M | faithbench | 0.762 (42) | 0.657 (35) | 0.250 (4) | N/A | N/A | 0.176 (319) | 0.598 | 0.661 | 1.4 |
| Qwen2.5-0.5B judge | 494M | ragtruth_test | 0.941 (51) | 0.926 (27) | 1.000 (2) | N/A | N/A | 0.869 (320) | 0.571 | 0.600 | 0.9 |
| Qwen2.5-0.5B judge | 494M | halu_eval | 1.000 (10) | 0.986 (73) | 1.000 (7) | N/A | N/A | 0.871 (310) | 0.487 | 0.499 | 1.1 |
| Qwen2.5-0.5B judge | 494M | halu_eval_single | 0.979 (47) | 1.000 (138) | 1.000 (17) | N/A | N/A | 0.763 (198) | 0.465 | 0.545 | 3.1 |
| Qwen2.5-0.5B judge | 494M | faithbench | 0.929 (42) | 0.971 (35) | 1.000 (4) | N/A | N/A | 0.853 (319) | 0.466 | 0.471 | 1.2 |
| Qwen3-0.6B judge | 752M | ragtruth_test | 0.922 (51) | 0.889 (27) | 0.500 (2) | N/A | N/A | 0.741 (320) | 0.696 | 0.771 | 0.6 |
| Qwen3-0.6B judge | 752M | halu_eval | 0.800 (10) | 0.973 (73) | 0.714 (7) | N/A | N/A | 0.558 (310) | 0.568 | 0.592 | 0.8 |
| Qwen3-0.6B judge | 752M | halu_eval_single | 0.979 (47) | 0.971 (138) | 1.000 (17) | N/A | N/A | 0.626 (198) | 0.661 | 0.761 | 2.1 |
| Qwen3-0.6B judge | 752M | faithbench | 0.643 (42) | 0.429 (35) | 0.750 (4) | N/A | N/A | 0.270 (319) | 0.559 | 0.577 | 0.8 |
| Qwen3-1.7B judge | 2.0B | ragtruth_test | 0.451 (51) | 0.481 (27) | 0.500 (2) | N/A | N/A | 0.334 (320) | 0.650 | 0.728 | 0.3 |
| Qwen3-1.7B judge | 2.0B | halu_eval | 0.700 (10) | 0.877 (73) | 0.714 (7) | N/A | N/A | 0.268 (310) | 0.624 | 0.635 | 0.3 |
| Qwen3-1.7B judge | 2.0B | halu_eval_single | 0.766 (47) | 0.797 (138) | 0.706 (17) | N/A | N/A | 0.298 (198) | 0.698 | 0.755 | 0.9 |
| Qwen3-1.7B judge | 2.0B | faithbench | 0.095 (42) | 0.171 (35) | 0.250 (4) | N/A | N/A | 0.063 (319) | 0.530 | 0.545 | 0.4 |
| Granite Guardian 3.2 | 3.3B | ragtruth_test | 0.745 (51) | 0.593 (27) | 0.500 (2) | N/A | N/A | 0.647 (320) | 0.719 | 0.780 | 0.2 |
| Granite Guardian 3.2 | 3.3B | halu_eval | 0.800 (10) | 0.918 (73) | 0.571 (7) | N/A | N/A | 0.332 (310) | 0.610 | 0.645 | 0.2 |
| Granite Guardian 3.2 | 3.3B | halu_eval_single | 0.872 (47) | 0.877 (138) | 0.765 (17) | N/A | N/A | 0.556 (198) | 0.768 | 0.837 | 0.6 |
| Granite Guardian 3.2 | 3.3B | faithbench | 0.048 (42) | 0.029 (35) | 0.250 (4) | N/A | N/A | 0.034 (319) | 0.509 | 0.507 | 0.3 |
| Bespoke-MiniCheck-7B | 7.7B | NOT_RUN: Needs a CUDA GPU; a 7.7B-parameter model is impractical on CPU. | — | — | — | — | — | — | — | — | — |
| Bespoke-MiniCheck-7B Q4 (Ollama) | 7.7B | ragtruth_test | 0.784 (51) | 0.815 (27) | 0.500 (2) | N/A | N/A | 0.731 (320) | 0.816 | 0.897 | 0.4 |
| Bespoke-MiniCheck-7B Q4 (Ollama) | 7.7B | halu_eval | 0.800 (10) | 0.959 (73) | 0.714 (7) | N/A | N/A | 0.455 (310) | 0.639 | 0.663 | 0.1 |
| Bespoke-MiniCheck-7B Q4 (Ollama) | 7.7B | halu_eval_single | 0.979 (47) | 0.920 (138) | 0.706 (17) | N/A | N/A | 0.556 (198) | 0.768 | 0.794 | 0.5 |
| Bespoke-MiniCheck-7B Q4 (Ollama) | 7.7B | faithbench | 0.429 (42) | 0.257 (35) | 0.500 (4) | N/A | N/A | 0.147 (319) | 0.575 | 0.658 | 0.8 |
| LLM judge (llama3.1:8b-ctx8k) | — | ragtruth_test | 0.412 (51) | 0.593 (27) | 0.000 (2) | N/A | N/A | 0.378 (320) | 0.650 | 0.653 | 0.1 |
| LLM judge (llama3.1:8b-ctx8k) | — | halu_eval | 0.900 (10) | 0.918 (73) | 0.857 (7) | N/A | N/A | 0.539 (310) | 0.660 | 0.686 | 0.1 |
| LLM judge (llama3.1:8b-ctx8k) | — | halu_eval_single | 0.957 (47) | 0.906 (138) | 0.941 (17) | N/A | N/A | 0.646 (198) | 0.770 | 0.793 | 0.3 |
| LLM judge (llama3.1:8b-ctx8k) | — | faithbench | 0.214 (42) | 0.200 (35) | 0.750 (4) | N/A | N/A | 0.226 (319) | 0.571 | 0.568 | 0.4 |
| LLM judge, P(Yes) (Llama-3.1-8B, 4-bit) | 8.0B | ragtruth_test | 0.784 (51) | 0.778 (27) | 1.000 (2) | N/A | N/A | 0.762 (320) | 0.754 | 0.818 | 0.2 |
| LLM judge, P(Yes) (Llama-3.1-8B, 4-bit) | 8.0B | halu_eval | 0.900 (10) | 0.959 (73) | 0.714 (7) | N/A | N/A | 0.577 (310) | 0.620 | 0.684 | 0.1 |
| LLM judge, P(Yes) (Llama-3.1-8B, 4-bit) | 8.0B | halu_eval_single | 1.000 (47) | 0.978 (138) | 0.941 (17) | N/A | N/A | 0.758 (198) | 0.662 | 0.833 | 0.5 |
| LLM judge, P(Yes) (Llama-3.1-8B, 4-bit) | 8.0B | faithbench | 0.643 (42) | 0.457 (35) | 0.500 (4) | N/A | N/A | 0.335 (319) | 0.609 | 0.641 | 0.8 |
| SelfCheckGPT | — | INCOMPATIBLE: Official SelfCheckGPT inputs are sampled generations, not the retrieved passages available in this task. | — | — | — | — | — | — | — | — | — |

Notes:

- LettuceDetect v2: Trained on RAGTruth data; its RAGTruth scores are not a fair comparison.
- LettuceDetect-large: Trained on the RAGTruth train split; its RAGTruth scores are not a fair comparison.
- Bespoke-MiniCheck-7B Q4 (Ollama): 4-bit (Q4_K_M) build of Bespoke-MiniCheck-7B run with Ollama on CPU, not the bf16 reference weights.
- LLM judge, P(Yes) (Llama-3.1-8B, 4-bit): Llama-3.1-8B-Instruct (Q4_K_M) with the MiniCheck prompt plus a one-word-answer line; not fine-tuned for fact-checking.
