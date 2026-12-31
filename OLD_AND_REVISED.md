# Old and revised results

| Folder | What it holds |
| --- | --- |
| `results_old/` | Results of the **first submission**, numbered as in that manuscript |
| `results_revised/` | Results of the **revised paper** (version of 25 December 2026) and its Supplementary Materials, numbered as in those files |
| `figures/old/`, `figures/revised/` | Figures of the two versions, each under its own figure numbers |
| `scores/` | Verifier scores for every sentence. **Both versions use the same scores**: no verifier was run again for the main comparisons, only the analysis changed |

Cite and copy numbers from `results_revised/` only, and figures from `figures/revised/`. `not_in_paper/` holds the tables, charts and later experiments
that neither version uses.

## Tables

The files are `results_old/tables/Table_N.csv` and `results_revised/tables/Table_N.csv`. S: Supplementary Materials.

| Content | Old | Revised | What changed |
| --- | --- | --- | --- |
| Earlier evaluations | – | 1 | New |
| Evaluation sets | 1 | 2 | Same samples; "confirmatory" is now "expanded" |
| Verifiers | 2 | 3 | Same 27 configurations |
| Screening run | 3 | 4 | Same values |
| Ten verifiers on larger samples | 4 | 5 | Same AUROC and balanced accuracy; wider intervals, because whole source documents are resampled; length baseline added |
| Thresholds | 5 | 6, S7 | Calculated again: all score boundaries, halves split by document, Holm correction, both runs |
| Ranking | 6 | 7 | Same Kendall's tau; intervals and ceiling calculated again; also for 24 distinct models |
| Recall by error rule | 7 | 8 | Same values |
| Judge comparisons | 8 | 9 | Same differences; intervals and p-values calculated again |
| Natural rate of unsupported sentences | 9 | 10 | Same AUPRC, precision and recall; new intervals; length baseline added |
| Combined verifiers | 10 | 11 | Fitted again on the RAGTruth test screening sample, because the validation scores were not stored |
| Recall by lexical novelty | A1 | S13 | Nine verifiers not trained on RAGTruth; differences with intervals and a regression added |
| Model size | A2 | S8 | 24 distinct models not trained on RAGTruth instead of 26; Holm correction added |
| Further analyses | – | S1–S6, S9–S12, S14–S23 | New |

A few values differ by 0.001 between the versions because they were rounded from four decimals.

## Figures

The files are `figures/old/Figure_N.png` and `figures/revised/Figure_N.png`.

| Content | Old | Revised |
| --- | --- | --- |
| Framework | 1 | 1 |
| Verifier architectures | 2 | 2 |
| AUROC of every verifier | 3 | 3 (length baseline and new intervals) |
| HaluEval, two label versions | 4 | 4 (by task and length) |
| Error types | 5 | 5 (same) |
| Precision and recall | – | 6 |
| Recall by the datasets' own labels | A1 | S5 (same) |
| Model size | A2 | S1 |
| Length, hallucinated share, evidence aggregation | – | S2–S4 |

## Statements that changed

| Topic | Old | Revised |
| --- | --- | --- |
| HaluEval | The loss disappears with exact labels (0.112 against 0.006), read as label noise | The two versions also differ in task and length, so the change cannot be put down to cleaner labels; sentence length alone reaches 0.878 there, the highest verifier 0.860 |
| FaithBench | Mean AUROC drop 0.185, best verifier 0.687 | Same values, with an interval for the drop (0.149–0.221); FactCG-DeBERTa and Bespoke-MiniCheck-7B are not clearly different there |
| Thresholds | A new threshold changes balanced accuracy by less than 0.01 (median) | Single verifiers gain up to 0.14 on exact-label HaluEval; little is recovered on FaithBench |
| Second run | "Pre-specified confirmatory run" | "Expanded evaluation": the ten verifiers were chosen after the screening results were known |
| Unsupported sentences that match no rule | 50–80% | 51–82% (expanded evaluation) |
| Combined verifiers, FaithBench | Stacking 0.702 (+0.045) | Stacking 0.686 (+0.028), not significant |

File names in `scores/` still say "confirmatory"; this is the expanded evaluation.
