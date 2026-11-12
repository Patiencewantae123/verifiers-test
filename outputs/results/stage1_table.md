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

| Verifier | Params | Dataset | NUMERIC | ENTITY | NEGATION | MULTI_PASSAGE | OTHER | UNRESOLVED | Balanced accuracy | AUROC | Sentences/s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| HHEM-2.1-Open | 110M | ragtruth_test | 1.000 (22) | 0.867 (15) | 1.000 (1) | N/A | N/A | 0.636 (162) | 0.712 | 0.793 | 1.3 |
| HHEM-2.1-Open | 110M | halu_eval | 0.800 (5) | 0.929 (42) | 1.000 (4) | N/A | N/A | 0.362 (149) | 0.597 | 0.621 | 1.7 |
| DeBERTa-base long NLI | 184M | ragtruth_test | 1.000 (22) | 0.933 (15) | 1.000 (1) | N/A | N/A | 0.870 (162) | 0.738 | 0.813 | 1.1 |
| DeBERTa-base long NLI | 184M | halu_eval | 0.800 (5) | 0.905 (42) | 0.500 (4) | N/A | N/A | 0.550 (149) | 0.637 | 0.710 | 1.5 |
| RoBERTa-large MNLI | 356M | ragtruth_test | 0.773 (22) | 0.867 (15) | 1.000 (1) | N/A | N/A | 0.698 (162) | 0.607 | 0.624 | 1.1 |
| RoBERTa-large MNLI | 356M | halu_eval | 1.000 (5) | 0.976 (42) | 0.500 (4) | N/A | N/A | 0.705 (149) | 0.560 | 0.614 | 1.5 |
| DeBERTa-v3-large NLI | 435M | ragtruth_test | 0.773 (22) | 0.800 (15) | 1.000 (1) | N/A | N/A | 0.691 (162) | 0.742 | 0.814 | 0.7 |
| DeBERTa-v3-large NLI | 435M | halu_eval | 0.800 (5) | 0.929 (42) | 0.750 (4) | N/A | N/A | 0.450 (149) | 0.640 | 0.669 | 0.9 |
| DeBERTa-v3-base NLI | 184M | ragtruth_test | 0.773 (22) | 0.800 (15) | 1.000 (1) | N/A | N/A | 0.617 (162) | 0.693 | 0.731 | 2.0 |
| DeBERTa-v3-base NLI | 184M | halu_eval | 0.800 (5) | 0.905 (42) | 0.500 (4) | N/A | N/A | 0.463 (149) | 0.617 | 0.640 | 2.8 |
| BART-large MNLI | 407M | ragtruth_test | 0.955 (22) | 0.667 (15) | 1.000 (1) | N/A | N/A | 0.580 (162) | 0.657 | 0.702 | 0.9 |
| BART-large MNLI | 407M | halu_eval | 1.000 (5) | 0.976 (42) | 0.500 (4) | N/A | N/A | 0.470 (149) | 0.550 | 0.616 | 1.2 |
| RoBERTa-large ANLI | 355M | ragtruth_test | 1.000 (22) | 0.867 (15) | 1.000 (1) | N/A | N/A | 0.710 (162) | 0.650 | 0.721 | 1.2 |
| RoBERTa-large ANLI | 355M | halu_eval | 0.800 (5) | 0.929 (42) | 0.750 (4) | N/A | N/A | 0.570 (149) | 0.593 | 0.622 | 1.5 |
| ALBERT-xlarge VitaminC | 59M | ragtruth_test | 1.000 (22) | 1.000 (15) | 1.000 (1) | N/A | N/A | 0.864 (162) | 0.708 | 0.791 | 0.2 |
| ALBERT-xlarge VitaminC | 59M | halu_eval | 0.800 (5) | 1.000 (42) | 0.750 (4) | N/A | N/A | 0.611 (149) | 0.568 | 0.605 | 0.3 |
| CrossEncoder DeBERTa-v3-base | 184M | ragtruth_test | 0.909 (22) | 1.000 (15) | 1.000 (1) | N/A | N/A | 0.784 (162) | 0.530 | 0.534 | 1.7 |
| CrossEncoder DeBERTa-v3-base | 184M | halu_eval | 1.000 (5) | 0.952 (42) | 0.750 (4) | N/A | N/A | 0.805 (149) | 0.520 | 0.558 | 2.5 |
| DeBERTa-v3-large zeroshot v2 | 435M | ragtruth_test | 0.682 (22) | 0.733 (15) | 1.000 (1) | N/A | N/A | 0.722 (162) | 0.742 | 0.809 | 0.7 |
| DeBERTa-v3-large zeroshot v2 | 435M | halu_eval | 0.600 (5) | 0.929 (42) | 0.750 (4) | N/A | N/A | 0.577 (149) | 0.647 | 0.706 | 1.0 |
| ModernBERT-large zeroshot v2 | 396M | ragtruth_test | 0.955 (22) | 0.733 (15) | 1.000 (1) | N/A | N/A | 0.716 (162) | 0.718 | 0.787 | 0.9 |
| ModernBERT-large zeroshot v2 | 396M | halu_eval | 1.000 (5) | 0.952 (42) | 0.750 (4) | N/A | N/A | 0.644 (149) | 0.657 | 0.692 | 1.1 |
| BGE-M3 zeroshot v2 | 568M | ragtruth_test | 0.864 (22) | 0.867 (15) | 1.000 (1) | N/A | N/A | 0.728 (162) | 0.725 | 0.777 | 0.9 |
| BGE-M3 zeroshot v2 | 568M | halu_eval | 0.800 (5) | 0.905 (42) | 0.500 (4) | N/A | N/A | 0.436 (149) | 0.595 | 0.654 | 1.0 |
| AlignScore-base | 125M | ragtruth_test | 0.909 (22) | 1.000 (15) | 1.000 (1) | N/A | N/A | 0.593 (162) | 0.657 | 0.745 | 3.3 |
| AlignScore-base | 125M | halu_eval | 0.800 (5) | 0.929 (42) | 0.750 (4) | N/A | N/A | 0.591 (149) | 0.627 | 0.669 | 3.9 |
| AlignScore-large | 355M | ragtruth_test | 1.000 (22) | 1.000 (15) | 1.000 (1) | N/A | N/A | 0.747 (162) | 0.703 | 0.765 | 1.0 |
| AlignScore-large | 355M | halu_eval | 1.000 (5) | 0.952 (42) | 0.500 (4) | N/A | N/A | 0.631 (149) | 0.610 | 0.666 | 1.2 |
| MiniCheck-RoBERTa | 355M | ragtruth_test | 0.955 (22) | 1.000 (15) | 1.000 (1) | N/A | N/A | 0.741 (162) | 0.765 | 0.834 | 1.1 |
| MiniCheck-RoBERTa | 355M | halu_eval | 0.800 (5) | 0.952 (42) | 0.500 (4) | N/A | N/A | 0.557 (149) | 0.617 | 0.662 | 1.5 |
| MiniCheck-DeBERTa | 435M | ragtruth_test | 0.955 (22) | 1.000 (15) | 1.000 (1) | N/A | N/A | 0.858 (162) | 0.787 | 0.852 | 0.6 |
| MiniCheck-DeBERTa | 435M | halu_eval | 0.800 (5) | 0.952 (42) | 0.750 (4) | N/A | N/A | 0.557 (149) | 0.605 | 0.643 | 0.7 |
| FactCG-DeBERTa | 435M | ragtruth_test | 1.000 (22) | 1.000 (15) | 1.000 (1) | N/A | N/A | 0.907 (162) | 0.775 | 0.887 | 0.4 |
| FactCG-DeBERTa | 435M | halu_eval | 0.800 (5) | 0.976 (42) | 0.500 (4) | N/A | N/A | 0.651 (149) | 0.655 | 0.679 | 0.5 |
| MiniCheck-Flan-T5 | 783M | ragtruth_test | 1.000 (22) | 0.867 (15) | 1.000 (1) | N/A | N/A | 0.864 (162) | 0.752 | 0.855 | 0.4 |
| MiniCheck-Flan-T5 | 783M | halu_eval | 0.800 (5) | 0.929 (42) | 0.750 (4) | N/A | N/A | 0.510 (149) | 0.633 | 0.647 | 0.6 |
| LettuceDetect v2 | 308M | ragtruth_test | 1.000 (22) | 0.800 (15) | 0.000 (1) | N/A | N/A | 0.802 (162) | 0.853 | 0.909 | 2.2 |
| LettuceDetect v2 | 308M | halu_eval | 0.800 (5) | 0.976 (42) | 0.500 (4) | N/A | N/A | 0.349 (149) | 0.583 | 0.617 | 2.8 |
| LettuceDetect-large | 396M | ragtruth_test | 1.000 (22) | 1.000 (15) | 0.000 (1) | N/A | N/A | 0.827 (162) | 0.877 | 0.918 | 0.8 |
| LettuceDetect-large | 396M | halu_eval | 1.000 (5) | 0.976 (42) | 0.500 (4) | N/A | N/A | 0.389 (149) | 0.565 | 0.615 | 1.0 |
| Qwen2.5-0.5B judge | 494M | ragtruth_test | 0.864 (22) | 0.800 (15) | 1.000 (1) | N/A | N/A | 0.747 (162) | 0.585 | 0.578 | 0.8 |
| Qwen2.5-0.5B judge | 494M | halu_eval | 1.000 (5) | 1.000 (42) | 1.000 (4) | N/A | N/A | 0.792 (149) | 0.505 | 0.500 | 1.1 |
| Qwen3-0.6B judge | 752M | ragtruth_test | 0.909 (22) | 0.800 (15) | 1.000 (1) | N/A | N/A | 0.648 (162) | 0.702 | 0.761 | 0.6 |
| Qwen3-0.6B judge | 752M | halu_eval | 0.800 (5) | 0.952 (42) | 0.500 (4) | N/A | N/A | 0.470 (149) | 0.532 | 0.569 | 0.8 |
| Qwen3-1.7B judge | 2.0B | ragtruth_test | 0.500 (22) | 0.533 (15) | 1.000 (1) | N/A | N/A | 0.352 (162) | 0.660 | 0.733 | 0.3 |
| Qwen3-1.7B judge | 2.0B | halu_eval | 0.600 (5) | 0.881 (42) | 0.500 (4) | N/A | N/A | 0.242 (149) | 0.615 | 0.615 | 0.3 |
| Granite Guardian 3.2 | 3.3B | ragtruth_test | 0.591 (22) | 0.467 (15) | 1.000 (1) | N/A | N/A | 0.531 (162) | 0.685 | 0.775 | 0.2 |
| Granite Guardian 3.2 | 3.3B | halu_eval | 0.600 (5) | 0.833 (42) | 0.250 (4) | N/A | N/A | 0.201 (149) | 0.597 | 0.623 | 0.2 |
| Bespoke-MiniCheck-7B | 7.7B | NOT_RUN: Needs a CUDA GPU; a 7.7B-parameter model is impractical on CPU. | — | — | — | — | — | — | — | — | — |
| LLM judge (API) | — | NOT_RUN: Set RAG_LLM_JUDGE_MODEL and RAG_LLM_API_KEY to run the configured LLM judge. | — | — | — | — | — | — | — | — | — |
| SelfCheckGPT | — | INCOMPATIBLE: Official SelfCheckGPT inputs are sampled generations, not the retrieved passages available in this task. | — | — | — | — | — | — | — | — | — |

Notes:

- LettuceDetect v2: Trained on RAGTruth data; its RAGTruth scores are not a fair comparison.
- LettuceDetect-large: Trained on the RAGTruth train split; its RAGTruth scores are not a fair comparison.
