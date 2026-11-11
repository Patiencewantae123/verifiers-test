# Small but Reliable: RAG sentence verifier

This repository implements **Stage 1 (diagnosis) only**. The requested workflow
explicitly stops after Stage 1 and its error-type results are a go/no-go gate for
later augmentation and training. No model results are committed or pre-filled.

## What Stage 1 does

- Downloads the official RAGTruth `response.jsonl` and `source_info.jsonl` files
  from a pinned repository revision and retains its `train`/`test` split.
- Splits answer text into sentences (line breaks always split; abbreviations,
  initials and list markers such as `2.` do not) and marks a sentence unsupported
  when it overlaps a non-`implicit_true` annotated span. QA contexts keep their
  question, since a bare answer cannot be checked without it.
- Uses the RAGTruth training split only for threshold tuning. The validation
  partition is split by source ID and the official test split is never used for
  threshold selection.
- Loads HaluEval from its official GitHub data files as an unseen test set.
  Correct and hallucinated answers/summaries are converted to sentence-level
  supported/unsupported instances; it is never used for training or tuning.
- Loads the gated LLM-AggreFact **test** split only. Its evaluation-only terms
  prohibit using its data for training or fine-tuning.
- Tags unsupported cases using precision-oriented numeric, entity, negation, and
  multi-passage rules, then an LLM for unresolved examples. Without tagger
  credentials, rule-unresolved cases are reported as `UNRESOLVED`, never folded
  into `OTHER`. The random audit CSV contains blank human-label and notes columns.
- Evaluates MiniCheck, AlignScore, and the configured LLM judge with thresholds
  tuned on the RAGTruth validation partition; SelfCheckGPT is marked
  incompatible rather than misapplied because its official method requires
  sampled generations, not retrieved evidence passages.
- Writes the exact config, metrics, predictions, audit CSV, and a Markdown table
  to a timestamped `results/` run directory. LLM requests are cached in SQLite.

## Setup

Use Python 3.10 or newer. Install PyTorch appropriate for your CUDA/Colab
runtime first if needed, then install this project:

```powershell
py -m pip install -e ".[test]"
```

Install the research baselines separately. AlignScore's upstream instructions
are to install PyTorch first, then install its repository (`pip install .`);
its official checkpoint path must be supplied in the YAML. MiniCheck's upstream
install command is:

```powershell
py -m pip install "minicheck @ git+https://github.com/Liyan06/MiniCheck.git@main"
```

SelfCheckGPT's upstream install command is `pip install selfcheckgpt`; it is
documented as incompatible for this particular evidence-grounding input.

LLM-AggreFact requires accepting its access terms at
<https://huggingface.co/datasets/lytang/LLM-AggreFact>. Its card permits
evaluation only. Authenticate locally with `hf auth login`; do not put tokens
in YAML or commit them. Configure the tagger and judge using these environment
variables (provider-compatible `/chat/completions` endpoint):

```powershell
$env:RAG_TAGGER_MODEL = "your-tagging-model"
$env:RAG_LLM_JUDGE_MODEL = "your-judge-model"
$env:RAG_LLM_BASE_URL = "https://api.openai.com/v1"
$env:RAG_LLM_API_KEY = "your-key"
```

The tagger and judge use the configured provider and model names, and never
substitute a model. Set API prices and local GPU-hour price in the YAML before
reporting cost; missing prices are not treated as zero.

## Dataset overview

```powershell
py scripts/00_describe_data.py
```

Downloads RAGTruth and HaluEval if needed, writes per-sentence CSV and JSON files
(with task and generator model) to `data/processed/`, and writes `data_summary.md`,
`data_summary.json` and three charts (unsupported share by task, RAGTruth by
generator model, RAGTruth span types) to `results/data_overview/`.

## Stage 1 command

```powershell
py scripts/01_diagnose.py --debug
```

`--debug` limits each dataset split to at most 100 records/examples for a smoke
run; it does not create simulated predictions. For the full Stage 1 run:

```powershell
py scripts/01_diagnose.py
```

Expected artifacts are `config.yaml`, `metrics.json`, `metrics.csv`,
`stage1_table.md`, `tagger_audit_200.csv`, and one prediction CSV per successful
verifier and evaluated test set. Charts are written alongside them:
`chart_evaluation_sets.png` and `chart_error_types.png` always, plus
`chart_verifier_recall.png` and `chart_balanced_accuracy.png` once at least one
verifier runs. Redraw them for an existing run with
`py scripts/plot_results.py [results/<run>]`. A verifier that cannot run here (package,
checkpoint or API key missing) is listed as `NOT_RUN` with the reason, one that
errors as `FAILED`, and an inaccessible dataset as `UNAVAILABLE`; there is no
silent fallback. The table reports `N/A` when a specific error type has no tagged
unsupported examples in that evaluation set.

On a CPU-only machine, set `sample.max_sentences` in the YAML to evaluate a
seeded random subsample of each evaluation set; the value is recorded in the
run's `config.yaml`.

## All outputs in one folder

```powershell
py scripts/collect_outputs.py
```

Copies the dataset-overview and latest Stage 1 charts to `outputs/graphs/`, their
JSON/CSV/Markdown results to `outputs/results/`, and the per-sentence data to
`outputs/data/` (git-ignored because of its size), with an index in
`outputs/README.md`.

## Unit tests

```powershell
py -m pytest
```

## Data sources and verified schemas

- [RAGTruth repository](https://github.com/ParticleMedia/RAGTruth): response
  records use `id`, `source_id`, `labels` (`start`, `end`, `implicit_true`),
  `split`, and `response`; source records use `source_id` and `source_info`.
- [HaluEval repository](https://github.com/RUCAIBox/HaluEval): QA, dialogue,
  and summarization JSON files use their documented `knowledge`/`document`,
  right-answer/response/summary, and hallucinated-answer/response/summary fields.
- [LLM-AggreFact dataset card](https://huggingface.co/datasets/lytang/LLM-AggreFact):
  gated Parquet dataset; its documented fields are `dataset`, `doc`, `claim`,
  `label`, and `contamination_identifier`. Only its `test` split is used here.
- Baseline interfaces verified from the upstream repositories:
  [AlignScore](https://github.com/yuh-zha/AlignScore) scores `contexts` and
  `claims`; [MiniCheck](https://github.com/Liyan06/MiniCheck) takes `docs` and
  `claims`; [SelfCheckGPT](https://github.com/potsawee/selfcheckgpt) takes a
  passage plus multiple sampled generations for its self-consistency methods.
