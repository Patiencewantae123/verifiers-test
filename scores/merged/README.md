# Merged predictions

Every evaluated sentence from every evaluation set in one table per run, with each verifier's score and flag side by side and the evidence document the verifiers saw. Built by `scripts/first_run/collect_outputs.py` (`ragverifier.merged`) from the per-verifier `predictions_<verifier>_<set>.csv` files, after checking that all verifiers scored the same sentences with the same labels.

## `screening_all_sets.csv`

From `results/01_diagnose_20261117T160128Z`: 3,200 rows, 27 verifiers (listed in `screening_verifiers.csv`).

| Set | Sentences | Unsupported | Labels | Licence |
| --- | --- | --- | --- | --- |
| `ragtruth_test` (RAGTruth test) | 800 | 400 | human spans | MIT |
| `halu_eval` (HaluEval (output labels)) | 800 | 400 | output-level | MIT |
| `halu_eval_single` (HaluEval (exact labels)) | 800 | 400 | output-level = sentence-level | MIT |
| `faithbench` (FaithBench) | 800 | 400 | human spans, 1-4 annotators | CC BY-NC-SA 4.0 |

## `confirmatory_all_sets.csv`

From `results/01_diagnose_20261116T094503Z`: 7,118 rows, 10 verifiers (listed in `confirmatory_verifiers.csv`).

| Set | Sentences | Unsupported | Labels | Licence |
| --- | --- | --- | --- | --- |
| `ragtruth_test` (RAGTruth test) | 2,954 | 1,454 | human spans | MIT |
| `halu_eval` (HaluEval (output labels)) | 800 | 400 | output-level | MIT |
| `halu_eval_single` (HaluEval (exact labels)) | 2,000 | 1,000 | output-level = sentence-level | MIT |
| `faithbench` (FaithBench) | 1,364 | 664 | human spans, 1-4 annotators | CC BY-NC-SA 4.0 |

Each set is class-balanced and drawn with a fixed seed. The two HaluEval sets overlap: `halu_eval_single` keeps only items whose outputs are one sentence, so a sentence can appear in both (same `example_id`, different `eval_set`). Count rows per `eval_set`, not per `example_id`.

## Columns

| Column | Meaning |
| --- | --- |
| `eval_set` | Evaluation set key, as in the paper's tables and `metrics.csv` |
| `eval_set_name` | Readable set name |
| `example_id` | Sentence ID: `<dataset>:<output>:<sentence index>` |
| `dataset` | Source corpus (`ragtruth`, `halu_eval`, `faithbench`) |
| `source_id` | Source document or item; sentences with the same one share `context` |
| `task` | Task as named by the source corpus (RAGTruth: QA, Summary, Data2txt; HaluEval: QA, Dialogue, Summarization; FaithBench: Summary) |
| `generator` | Model that wrote the output (RAGTruth, FaithBench). Empty for HaluEval, which does not record it per answer |
| `sentence` | The sentence that was verified |
| `label` | Gold label: `supported` or `unsupported` |
| `is_unsupported` | The same label as 1/0 (1 = hallucinated) |
| `error_type` | Error type from the rule-based tagger (`SUPPORTED` for supported sentences; `NUMERIC`, `ENTITY`, `NEGATION`, or `UNRESOLVED` when no rule applied) |
| `score_<verifier>` | Unsupported score in [0, 1]; higher = more likely hallucinated |
| `flag_<verifier>` | 1 if the score is at or above that verifier's threshold, tuned on RAGTruth validation (`threshold` in the verifiers file) and applied unchanged to every set |
| `context` | The evidence the verifiers saw (QA keeps its question; HaluEval dialogue keeps its history) |

## Verifiers files

One row per verifier: `verifier` (the key used in the column names), `name`, `family`, `params`, `model`, `revision` (pinned weights), `trained_on_ragtruth` (if yes, its RAGTruth scores are not a fair comparison and the paper leaves it out of averages), `threshold`, and `auroc_<set>` as reported in that run's `metrics.csv`.

## Caveats

- `llm_judge_logprob` (Llama-3.1-8B scored by P(Yes)) was added after the other results were known. It is exploratory and appears in the screening run only.
- `llm_judge` asked the model to type a probability; most of its scores are 0, 0.5 or 1, so many ties.
- FaithBench text is CC BY-NC-SA 4.0: share-alike and non-commercial use only.
