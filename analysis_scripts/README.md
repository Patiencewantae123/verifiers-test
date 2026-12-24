# Added analyses for the revision

These scripts reproduce the analyses that the revision adds. They read the released repository
(`verifiers-test`, branch `test-2`) and the public datasets, and change neither.

| Script | What it does | Time on 4 CPU cores |
|---|---|---|
| `revision_analysis.py REPO DATASETS OUTDIR` | Length, hallucinated share, dataset profile, weights, fixed FPR, tagger checks, unresolved errors, passage-level intervals. Writes `results.json` and `sentences.csv`. | 2 min |
| `implicit_run.py` | Scores the true but unstated RAGTruth test sentences with FactCG | about 15 min |
| `aggregation_run.py REPO VERIFIER OUT.jsonl N` | Scores every evidence chunk, the best two chunks jointly and all chunks as one input, for N randomly ordered sentences (seed 20261224) | 10 to 40 min per verifier |
| `aggregation_analysis.py SENTENCES.csv SCREENING.csv OUT.json KEY=FILE.jsonl ...` | Compares the aggregation rules with paired passage-level bootstrap intervals | seconds |
| `aggregation_run.py REPO VERIFIER OUT.jsonl 999 SENTENCES.csv` | The same scoring for every supported sentence whose support is split over chunks | 5 to 15 min per verifier |
| `split_analysis.py SENTENCES.csv OUT.json KEY:THRESHOLD=SPLIT.jsonl,RANDOM.jsonl ...` | False alarms and recall of each rule at the tuned threshold | seconds |
| `make_tables.py RESULTS.json AGG.json OUT.json [SPLIT.json]` | LaTeX rows of the new tables | seconds |
| `make_figures.py RESULTS.json AGG.json OUTDIR` | The three new figures | seconds |

`fast_deberta.py` replaces the DeBERTa attention of `transformers` with an equivalent faster form for
unpadded inputs on a CPU. `aggregation_run.py` uses bfloat16 weights. With the maximum rule it is checked
against the released scores, and `aggregation_analysis.py` prints the differences.

DATASETS holds the official RAGTruth, HaluEval and FaithBench files at the commits pinned in the
repository's configuration.
