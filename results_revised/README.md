# Results of the revised paper

`PAPER_RESULTS.md` lists the results by table and figure number.
Each table is a CSV file in `tables/` and each figure a PNG file in `figures/`, under its number in the paper. The scripts
are in `scripts/`, their saved outputs in `saved_outputs/`, and the comparison with the authors' original code in
`original_code_check/`.

## Requirements

These scripts were run in a separate environment from the first run, whose versions are in `requirements-lock.txt` at
the top of the repository. They need Python 3.12 or later with numpy 2.5.5, pandas 3.1.2, scipy 1.18.1, statsmodels
0.15.0, scikit-learn 1.10.0, matplotlib 3.11.2 and PyYAML 6.0.5. The scripts marked "models" also need PyTorch and
transformers, and they download the pinned models.

`REPO` is the checkout. `DATA` holds the three public datasets at these commits:

| Folder in `DATA` | Repository | Commit |
|---|---|---|
| `ragtruth` | ParticleMedia/RAGTruth | `c103204` |
| `halu_eval` | RUCAIBox/HaluEval | `b7253db` |
| `faithbench` | vectara/FaithBench | `cf89797` |

The sampling seed is 17; every resampling step sets its own seed in the script.

## Commands

Run inside `results_revised/scripts/`. `OUT` is any new folder. Numbers that start with S are in the Supplementary Materials.

| Command | Gives |
|---|---|
| `python r2_uncertainty.py REPO DATA OUT` | Tables 5, 7, 9, S4-S6, S8 |
| `python r2_thresholds.py REPO DATA OUT` | Tables 6, S7 |
| `python r2_halueval.py REPO DATA OUT` | Section 5.2, Table S3 |
| `python r2_tagger.py REPO DATA OUT` | Tables S1, S5, S13, Sections 5.6 and S16 |
| `python r2_deploy.py REPO DATA OUT` | Table S17, Section S2.1 |
| `python r2_final.py REPO DATA OUT` | Tables 10, 11, Figure 6 |
| `python revision_analysis.py REPO DATA OUT` | OUT/results.json: Tables S9, S10, S14, S15, S18, S19, Figures S2, S3 |
| `python aggregation_run.py REPO VERIFIER OUT.jsonl N` (models) | chunk scores, saved in `../saved_outputs/agg_*.jsonl` |
| `python aggregation_run.py REPO VERIFIER OUT.jsonl 999 OUT/sentences.csv` (models) | the same for sentences whose support is split over chunks, saved in `../saved_outputs/split_*.jsonl` |
| `python aggregation_analysis.py OUT/sentences.csv REPO/outputs/merged/screening_all_sets.csv OUT/aggregation.json factcg=../saved_outputs/agg_factcg.jsonl minicheck_flan_t5=../saved_outputs/agg_minicheck_flan_t5.jsonl deberta_base_nli=../saved_outputs/agg_deberta_base_nli.jsonl` | Table S11a, Figure S4b (`sentences.csv` comes from `revision_analysis.py`) |
| `python split_analysis.py OUT/sentences.csv OUT/split.json factcg:0.5796949080005288=../saved_outputs/split_factcg.jsonl,../saved_outputs/agg_factcg.jsonl minicheck_flan_t5:0.8957111760042608=../saved_outputs/split_minicheck_flan_t5.jsonl,../saved_outputs/agg_minicheck_flan_t5.jsonl` | Table S11b |
| `python implicit_run.py REPO VERIFIER IN.csv OUT.csv` (models) | the 105 implicit_true sentences, saved in `../saved_outputs/implicit_factcg.csv` |
| `python ../original_code_check/upstream_check.py REPO UPSTREAM KEY OUT.csv` (models) | Table S23 |
| `python tables_round2.py REPO ../saved_outputs OUT.json` | LaTeX of the tables built from `r2_*.json` |
| `python make_tables.py ../saved_outputs/results.json ../saved_outputs/aggregation.json OUT.json ../saved_outputs/split.json` | LaTeX of the tables built from `results.json` |
| `python fig_schemes.py OUTDIR` | Figures 1, 2 |
| `python fig_auroc.py REPO ../saved_outputs OUTDIR` | Figures 3, 4, 6, S1 |
| `python make_figures.py ../saved_outputs/results.json ../saved_outputs/aggregation.json OUTDIR` | Figures S2-S4 |

`fast_deberta.py` is a faster, equivalent form of the DeBERTa attention for the CPU. `aggregation_run.py` uses it, with
bfloat16 weights, and `aggregation_analysis.py` prints the differences from the released scores.

The figure scripts write PNG files at 600 dpi. The files in `figures/` are the ones in the paper. They were converted from
PDF versions of the same drawings, so a new drawing can differ slightly in spacing.

Tables 1-4, 8, S2, S12 and S20-S22 describe the study or use the result files of the first run. The sentences in Table S16
are quoted from RAGTruth and have no script. Figures 5 and S5 are drawn by `scripts/03_paper.py`.
