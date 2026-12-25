# Analyses of the revised paper (electronics-4783212)

The results, with the table and figure numbers of the paper, are in `PAPER_RESULTS.md` at the top of the repository.
This folder replaces `analysis_scripts/`, which is an earlier version.

The labelling material and the file with a rule label for each sentence are added after the human check of the labels.

## What is inside

| Path | Content |
|---|---|
| `src/ragverifier/`, `configs/`, `tests/` | corrected MULTI_PASSAGE rule (best pair of all passages, passages from the dataset's structure) and "expanded evaluation" in place of "confirmatory" |
| `revision_round2/r2_*.py` | statistics by source document, thresholds, HaluEval controls, tagger checks, deployment, ensembles |
| `revision_round2/revision_analysis.py` | sentence length, hallucinated share, dataset characteristics, weights, unresolved errors |
| `revision_round2/aggregation_*.py`, `split_analysis.py` | evidence-aggregation experiment |
| `revision_round2/original_code_check/` | our scores against the authors' original code, with the results |
| `revision_round2/results/`, `figures/` | saved outputs and figures of the paper |

## Requirements

Python 3.12 or later with numpy 2.5.5, pandas 3.1.2, scipy 1.18.1, statsmodels 0.15.0, scikit-learn 1.10.0,
matplotlib 3.11.2 and PyYAML 6.0.5 (the versions used for the check below). The scripts marked "models" also need
PyTorch and transformers and download the pinned models.

`REPO` is the checkout. `DATA` holds the three public datasets at these commits:

| Folder in `DATA` | Repository | Commit |
|---|---|---|
| `ragtruth` | ParticleMedia/RAGTruth | `c103204` |
| `halu_eval` | RUCAIBox/HaluEval | `b7253db` |
| `faithbench` | vectara/FaithBench | `cf89797` |

The sampling seed is 17; every resampling step sets its own seed in the script. 

## Commands

Run inside `revision_round2/`. `OUT` is any new folder.

Numbers that start with S are in the Supplementary Materials.

| Command | Gives |
|---|---|
| `python r2_uncertainty.py REPO DATA OUT` | Tables 5, 7, 9, S4-S6, S8 |
| `python r2_thresholds.py REPO DATA OUT` | Tables 6, S7 |
| `python r2_halueval.py REPO DATA OUT` | Section 5.2, Table S3 |
| `python r2_tagger.py REPO DATA OUT` | Tables S1, S5, S13, Sections 5.6 and S16 |
| `python r2_deploy.py REPO DATA OUT` | Table S17, Section S2.1 |
| `python r2_final.py REPO DATA OUT` | Tables 10, 11, Figure 6 |
| `python revision_analysis.py REPO DATA OUT` | OUT/results.json: Tables S9, S10, S14, S15, S18, S19, Figures S2, S3 |
| `python aggregation_run.py REPO VERIFIER OUT.jsonl N` (models) | chunk scores, saved in `results/agg_*.jsonl` and `results/split_*.jsonl` |
| `python aggregation_analysis.py OUT/sentences.csv REPO/outputs/merged/screening_all_sets.csv OUT/aggregation.json factcg=results/agg_factcg.jsonl minicheck_flan_t5=results/agg_minicheck_flan_t5.jsonl deberta_base_nli=results/agg_deberta_base_nli.jsonl` | Table S11a, Figure S4b (`sentences.csv` comes from `revision_analysis.py`) |
| `python split_analysis.py OUT/sentences.csv OUT/split.json factcg:0.5796949080005288=results/split_factcg.jsonl,results/agg_factcg.jsonl minicheck_flan_t5:0.8957111760042608=results/split_minicheck_flan_t5.jsonl,results/agg_minicheck_flan_t5.jsonl` | Table S11b |
| `python implicit_run.py REPO VERIFIER IN.csv OUT.csv` (models) | the 105 implicit_true sentences, saved in `implicit_factcg.csv` |
| `python original_code_check/upstream_check.py REPO UPSTREAM KEY OUT.csv` (models) | Table S23 |
| `python tables_round2.py REPO results OUT.json` | LaTeX of the tables built from `r2_*.json` |
| `python make_tables.py results/results.json results/aggregation.json OUT.json results/split.json` | LaTeX of the tables built from `results.json` |
| `python fig_schemes.py OUTDIR` | Figures 1, 2 |
| `python fig_auroc.py REPO results OUTDIR` | Figures 3, 4, 6, S1 |
| `python make_figures.py results/results.json results/aggregation.json OUTDIR` | Figures S2-S4 |

The figure scripts write PDF files. The paper uses 600-dpi PNG images made from them (`pdftoppm -r 600 -png`).

The random draw of the eight sentences in Table S16 has no script here; the sentences are quoted from the dataset.
Tables 1-4, 8, S2, S12 and S20-S22 describe the study, its configuration or the released result files of the first
run. Figures 5 and S5 are drawn by the plotting code that is already in the repository.

## Check

On 24 December 2026 every analysis script that needs no model was run again from the command line on the released scores.
Each output file was byte-identical to the one in `results/`, and the tables generated from them equal those in the
manuscript, except the MULTI_PASSAGE row of Table S14, for which `make_tables.py` wrote the count of the first rule. This was
corrected on 25 December 2026, and all tables were compared with the paper again. The scripts marked "models" were not run again; their saved outputs are included.
