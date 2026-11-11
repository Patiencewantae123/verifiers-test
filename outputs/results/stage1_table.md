## Evaluation sets

| Dataset | Status | Sentences | Unsupported |
| --- | --- | --- | --- |
| ragtruth_test | OK | 18919 | 1454 (7.7%) |
| halu_eval | OK | 127426 | 63332 (49.7%) |
| llm_aggrefact | UNAVAILABLE: Could not load gated LLM-AggreFact. Confirm access at https://huggingface.co/datasets/lytang/LLM-AggreFact and authenticate with `hf auth login`; the dataset is licensed for evaluation only. | — | — |
| ragtruth_validation | OK | 11655 | 1036 (8.9%) |

## Error types of unsupported sentences (tagger: rules only)

| Dataset | NUMERIC | ENTITY | NEGATION | MULTI_PASSAGE | OTHER | UNRESOLVED |
| --- | --- | --- | --- | --- | --- | --- |
| ragtruth_test | 163 (11.2%) | 101 (6.9%) | 5 (0.3%) | 0 (0.0%) | 0 (0.0%) | 1185 (81.5%) |
| halu_eval | 3239 (5.1%) | 12328 (19.5%) | 1814 (2.9%) | 0 (0.0%) | 0 (0.0%) | 45951 (72.6%) |

## Verifier recall by error type (n unsupported in parentheses)

| Verifier | Dataset | NUMERIC | ENTITY | NEGATION | MULTI_PASSAGE | OTHER | UNRESOLVED | Balanced accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| alignscore | NOT_RUN: Python package `alignscore` is not installed (see README setup). | — | — | — | — | — | — | — |
| minicheck | NOT_RUN: Python package `minicheck` is not installed (see README setup). | — | — | — | — | — | — | — |
| selfcheckgpt | INCOMPATIBLE: Official SelfCheckGPT inputs are sampled generations, not the retrieved passages available in this task. | — | — | — | — | — | — | — |
| llm_judge | NOT_RUN: Set RAG_LLM_JUDGE_MODEL and RAG_LLM_API_KEY to run the configured LLM judge. | — | — | — | — | — | — | — |
