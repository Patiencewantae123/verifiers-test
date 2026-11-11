# Dataset overview

## RAGTruth (train + test)

131,170 sentences, 12,217 unsupported (9.3%)

| Split | Sentences | Unsupported |
| --- | --- | --- |
| train | 112,251 | 10,763 (9.6%) |
| test | 18,919 | 1,454 (7.7%) |

| Task | Sentences | Unsupported |
| --- | --- | --- |
| Summary | 31,881 | 1,876 (5.9%) |
| Data2txt | 57,058 | 7,141 (12.5%) |
| QA | 42,231 | 3,200 (7.6%) |

| Generator model | Sentences | Unsupported |
| --- | --- | --- |
| gpt-4-0613 | 18,372 | 405 (2.2%) |
| gpt-3.5-turbo-0613 | 24,472 | 429 (1.8%) |
| mistral-7B-instruct | 19,660 | 3,066 (15.6%) |
| llama-2-7b-chat | 23,101 | 3,043 (13.2%) |
| llama-2-13b-chat | 24,434 | 3,057 (12.5%) |
| llama-2-70b-chat | 21,131 | 2,217 (10.5%) |

## HaluEval

127,426 sentences, 63,332 unsupported (49.7%)

| Task | Sentences | Unsupported |
| --- | --- | --- |
| QA | 20,078 | 10,069 (50.1%) |
| Dialogue | 36,050 | 19,524 (54.2%) |
| Summarization | 71,298 | 33,739 (47.3%) |

## RAGTruth annotated span types

| Type | Spans |
| --- | --- |
| Evident Baseless Info | 6,177 |
| Evident Conflict | 5,318 |
| Subtle Baseless Info | 666 |
| Subtle Conflict | 200 |

Spans marked implicit_true (excluded): 1,928
