#  RAG sentence verifier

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
  HaluEval labels whole outputs, so every sentence of a hallucinated multi-sentence
  output counts as unsupported even when it is faithful. A second set,
  `halu_eval_single`, keeps only items whose correct and hallucinated outputs are
  each one sentence: there the sentence label is exact, and both classes share the
  same questions and evidence.
- Loads FaithBench (Vectara; CC BY-NC-SA 4.0, pinned commit) as a second human-labelled
  domain: LLM news summaries whose hallucinated spans were marked by several annotators.
  A sentence is unsupported if any annotator marked an Unwanted (intrinsic or extrinsic)
  span in it, supported if nobody marked anything, and excluded if it was marked only
  Questionable or Benign.
- Loads the gated LLM-AggreFact **test** split only. Its evaluation-only terms
  prohibit using its data for training or fine-tuning.
- Tags unsupported cases using precision-oriented numeric, entity, negation, and
  multi-passage rules, then an LLM for unresolved examples. Without tagger
  credentials, rule-unresolved cases are reported as `UNRESOLVED`, never folded
  into `OTHER`. The random audit CSV contains blank human-label and notes columns.
- Compares 26 verifier models plus the configured API LLM judge, each with a
  threshold tuned on the RAGTruth validation partition (see *Verifiers* below).
  SelfCheckGPT is marked incompatible rather than misapplied because its
  official method requires sampled generations, not retrieved evidence passages.
- Writes the exact config, metrics, predictions, audit CSV, and a Markdown table
  to a timestamped `results/` run directory. LLM responses are cached in SQLite.

## Setup

Use Python 3.10 or newer. Install PyTorch appropriate for your CUDA/Colab
runtime first if needed, then install this project:

```powershell
py -m pip install -e ".[test]"
```

No research packages are needed: every local verifier runs with plain
`transformers` (see *Verifiers*). Weights download from the Hugging Face Hub on
first use into the standard cache (about 42 GB for all CPU-runnable models).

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

To run both locally without an API key, point them at an [Ollama](https://ollama.com)
server. Ollama's default context window for `llama3.1:8b` is the model's full 131k
tokens, which needs a 16 GB KV cache on CPU, so first create a variant with an 8k
window (the longest sampled prompt is about 3k tokens):

```powershell
"FROM llama3.1:8b`nPARAMETER num_ctx 8192" | Out-File -Encoding ascii Modelfile
ollama create llama3.1:8b-ctx8k -f Modelfile
$env:RAG_LLM_BASE_URL = "http://localhost:11434/v1"
$env:RAG_LLM_API_KEY = "ollama"  # any non-empty value; Ollama ignores it
$env:RAG_TAGGER_MODEL = "llama3.1:8b-ctx8k"
$env:RAG_LLM_JUDGE_MODEL = "llama3.1:8b-ctx8k"
```

On a CPU, an 8B model takes about 15–20 s per new prompt. Responses are cached in
`results/llm_cache.sqlite3`, shared by all runs, so an interrupted run resumes.

The tagger and judge use the configured provider and model names, and never
substitute a model; the judge's model name is shown in the results. Set API prices and local GPU-hour price in the YAML before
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
`py scripts/plot_results.py [results/<run>]`. A verifier that cannot run here (no
GPU for a GPU-only model, or no API key) is listed as `NOT_RUN` with the reason, one that
errors as `FAILED`, and an inaccessible dataset as `UNAVAILABLE`; there is no
silent fallback. The table reports `N/A` when a specific error type has no tagged
unsupported examples in that evaluation set. Next to balanced accuracy at the tuned
threshold it reports threshold-free AUROC, which separates a verifier that cannot rank
unsupported sentences above supported ones from one whose RAGTruth-tuned threshold
does not transfer to another dataset.

On a CPU-only machine, evaluate a seeded subsample: `--per-class N` (or
`sample.per_class` in the YAML) takes up to N supported and N unsupported
sentences from every evaluation set. Balanced accuracy and per-type recall do not
depend on the class ratio, so this keeps them unbiased while giving many more
hallucinated examples per CPU hour; the full-set counts are still reported.
`sample.max_sentences` draws a plain random subsample instead. `--only a,b` runs
just the named verifiers. Local verifier scores are cached in
`results/score_cache.sqlite3`, so an interrupted run resumes where it stopped and
a later run over the same sample reuses earlier scores (and the speed measured when
they were computed, reported as sentences per second).

```powershell
py scripts/01_diagnose.py --per-class 200
```

## Verifiers

Configured under `verifiers:` in `configs/01_diagnose.yaml`, each pinned to a Hub
commit. `src/ragverifier/verifiers.py` reimplements each model's upstream
inference (input format, context chunking, score aggregation) and names the
source file it follows; the only deviation is that context sentences come from
this project's splitter rather than NLTK.

| Verifier | Hub model | Size | Kind |
| --- | --- | --- | --- |
| HHEM-2.1-Open | `vectara/hallucination_evaluation_model` | 110M | grounding classifier |
| DeBERTa-base long NLI | `tasksource/deberta-base-long-nli` | 184M | zero-shot NLI |
| RoBERTa-large MNLI | `FacebookAI/roberta-large-mnli` | 356M | zero-shot NLI |
| DeBERTa-v3-large NLI | `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` | 435M | zero-shot NLI |
| DeBERTa-v3-base NLI | `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` | 184M | zero-shot NLI |
| BART-large MNLI | `facebook/bart-large-mnli` | 407M | zero-shot NLI |
| RoBERTa-large ANLI | `ynie/roberta-large-snli_mnli_fever_anli_R1_R2_R3-nli` | 355M | zero-shot NLI |
| ALBERT-xlarge VitaminC | `tals/albert-xlarge-vitaminc-mnli` | 59M | fact verification (as in SummaC) |
| CrossEncoder DeBERTa-v3-base | `cross-encoder/nli-deberta-v3-base` | 184M | zero-shot NLI |
| DeBERTa-v3-large zeroshot v2 | `MoritzLaurer/deberta-v3-large-zeroshot-v2.0` | 435M | binary entailment |
| ModernBERT-large zeroshot v2 | `MoritzLaurer/ModernBERT-large-zeroshot-v2.0` | 396M | binary entailment, long context |
| BGE-M3 zeroshot v2 | `MoritzLaurer/bge-m3-zeroshot-v2.0` | 568M | binary entailment, long context |
| AlignScore-base / -large | `yzha/AlignScore` | 125M / 355M | alignment scorer |
| MiniCheck-RoBERTa / -DeBERTa / -Flan-T5 | `lytang/MiniCheck-*` | 355M / 435M / 783M | grounding classifier |
| FactCG-DeBERTa | `yaxili96/FactCG-DeBERTa-v3-Large` | 435M | grounding classifier |
| LettuceDetect v2 / -large † | `KRLabsOrg/lettucedect-*` | 308M / 396M | token-level detector |
| Qwen2.5-0.5B judge | `Qwen/Qwen2.5-0.5B-Instruct` | 0.49B | prompted yes/no judge |
| Qwen3-0.6B / -1.7B judge | `Qwen/Qwen3-0.6B`, `Qwen/Qwen3-1.7B` | 0.75B / 2.0B | prompted yes/no judge |
| Granite Guardian 3.2 | `ibm-granite/granite-guardian-3.2-3b-a800m` | 3.3B | groundedness judge |
| Bespoke-MiniCheck-7B | `bespokelabs/Bespoke-MiniCheck-7B` | 7.7B | grounding judge (GPU only) |
| Bespoke-MiniCheck-7B Q4 | Ollama `bespoke-minicheck` (Q4_K_M) | 7.7B | grounding judge, 4-bit, CPU |

† Trained on RAGTruth data (the v1 model on its train split, which contains this
project's validation partition), so their RAGTruth numbers are not a fair
comparison; HaluEval is unseen for them. HHEM is rebuilt from its config and
weights rather than loaded with `trust_remote_code`. Bespoke-MiniCheck-7B needs
`trust_remote_code` and a CUDA GPU, and is reported as `NOT_RUN` on CPU.

The Q4 build runs on CPU through a local Ollama server, scored like the reference
MiniCheck code (P(Yes) / (P(Yes) + P(No)) from the first token's log-probabilities). It
is a 4-bit quantization, not the bf16 reference weights. Ollama defaults to the model's
32k-token window, which does not fit in 15 GB of RAM, so create an 8k variant first:

```powershell
ollama pull bespoke-minicheck
"FROM bespoke-minicheck`nPARAMETER num_ctx 8192" | Out-File -Encoding ascii Modelfile
ollama create bespoke-minicheck:ctx8k -f Modelfile
```

## Full test sets on a GPU

Local verifiers run on CUDA automatically when it is available (`RAG_DEVICE=cpu` or
`cuda:1` overrides). Without `--per-class`, a run scores every sentence: RAGTruth test
18,919, HaluEval 127,426 and RAGTruth validation 11,655. Scores land in the same cache,
so a GPU run can be split with `--only` and resumed. Bespoke-MiniCheck-7B (bf16) needs
about 16 GB of GPU memory for its weights alone.

```powershell
py scripts/01_diagnose.py --only factcg,minicheck_deberta,deberta_long_nli,bespoke_minicheck_7b
```

### Hugging Face GPU jobs

`scripts/06_hf_gpu.py` runs the scoring on Hugging Face Jobs (billed per minute; needs
`hf auth login` with a write token on an account that can run Jobs). Code and data go to a
private bucket `<you>/rag-stage1-gpu`; each job installs the package versions of the local
runs (`scripts/hf_job/requirements-gpu.txt`), scores with `scripts/hf_job/run_gpu.sh`, and
copies its score cache to the bucket every 15 minutes.

```powershell
py scripts/06_hf_gpu.py stage
py scripts/06_hf_gpu.py launch pilot        # Bespoke-7B bf16 on the 400 + 400 samples, speed probe
py scripts/06_hf_gpu.py launch full-judges  # and full-confirm, full-rest (can run in parallel)
hf jobs list --label project=rag-stage1
py scripts/06_hf_gpu.py merge full-judges   # job scores -> results/score_cache.sqlite3
```

The full jobs cover every local verifier on the complete RAGTruth validation and test sets,
label-exact HaluEval and FaithBench, and 2,000 per class of output-level HaluEval and
LLM-AggreFact. Merging keeps an existing CPU score where both exist, and stores GPU speeds
in a separate `speeds_gpu` table, so the CPU sentences-per-second column is unchanged.
Then build the run locally from the cache; `RAG_CACHE_ONLY=1` makes a missing score fail
that verifier instead of being computed on the CPU:

```powershell
$env:RAG_CACHE_ONLY = "1"
py scripts/01_diagnose.py --per-class "default=all,halu_eval=2000,llm_aggrefact=2000" --only <verifiers>
```

Bespoke-MiniCheck-7B's model code (InternLM2, 2024) predates transformers 5: its config
check rejects the extra `rope_scaling` fields transformers 5 adds (skipped; the checked
values are unchanged), and its forward pass has no `logits_to_keep`, so it returns all
positions' logits, of which only the last is used.

## Robustness checks

```powershell
py scripts/02_robustness.py [results/<run>] [--audit filled_audit.csv]
```

Recomputes from a run's prediction files, without rescoring, and writes
`robustness.md`, `robustness.json`, `chart_ba_intervals.png` and
`chart_ragtruth_label_types.png`:

- class-stratified bootstrap 95% intervals for balanced accuracy and AUROC, and
  paired bootstrap tests of which verifiers are tied with the best one (and with the
  best one not trained on RAGTruth);
- recall by RAGTruth's own human span labels (evident/subtle conflict/baseless info),
  task and generator, independent of the error-type tagger;
- a lexical-novelty baseline and recall of rule-typed vs rule-unresolved sentences at
  matched novelty (are typed errors easy only because their words are absent from the
  evidence?);
- recall and false-positive rate for sentences that open with a pronoun;
- HaluEval recall by output type (one-sentence vs multi-sentence);
- model size: Spearman correlation with a bootstrap interval over models, and paired
  comparisons within model families;
- agreement and Cohen's kappa with the human tagger audit, once its
  `human_error_type` column is filled in.

## Interface: view results and correct labels

```powershell
py -m streamlit run app.py
```

Opens in the browser (http://localhost:8501) with three views:

- **Results**: pick a run; evaluation sets, every verifier's AUROC and balanced accuracy
  with 95% intervals and significance (computed on request if the run has no
  `robustness.json` yet), skipped verifiers and all charts.
- **Sentences**: browse one verifier's predictions on one set, filtered to missed
  hallucinations, false alarms or correct calls; click a row to see the evidence and the
  whole answer with the sentence marked.
- **Correct labels**: a blind human audit. The tagger's label is hidden and items come in
  an order fixed per annotator. For each sentence: is it really unsupported (measures label
  noise), its main error type, and whether it needs the answer's earlier sentences.
  Answers save to `audit/annotations/<name>.csv` after every item.

The audit sample is fixed and stratified: `py scripts/04_audit_sample.py` wrote
`audit/sample_200.csv`, 50 unsupported sentences each from RAGTruth test, HaluEval
one-sentence outputs, HaluEval multi-sentence outputs and FaithBench, drawn from the
confirmatory evaluation sets. `scripts/02_robustness.py` and `scripts/03_paper.py` read
every file in `audit/annotations/`: label noise per group with Wilson intervals, the
automatic tags' agreement with the human types (Cohen's kappa), rule precision, and
inter-annotator kappa once a second person has labelled the sample.

## Journal results: screening + confirmatory runs

On CPU, every verifier is screened on 400 + 400 sentences per set, and a pre-specified
subset is then evaluated on larger samples (every unsupported RAGTruth test sentence, 1,000 +
1,000 label-exact HaluEval sentences, every unsupported FaithBench sentence):

```powershell
py scripts/01_diagnose.py --per-class 400
py scripts/01_diagnose.py --per-class "default=400,ragtruth_validation=500,ragtruth_test=1500,halu_eval_single=1000,faithbench=700" --only factcg,minicheck_deberta,minicheck_flan_t5,deberta_long_nli,deberta_large_zeroshot,modernbert_large_zeroshot,hhem,alignscore_large,lettucedetect_large,bespoke_minicheck_q4
py scripts/03_paper.py --screening results/<screening run> --confirm results/<confirmatory run>
```

Samples are nested: a larger sample contains every smaller one with the same seed, so the
confirmatory run reuses the screening scores. `03_paper.py` writes to `paper/`, laid out like the manuscript:

| File | Replaces or adds |
| --- | --- |
| `tables/table1_evaluation_sets.tex` | Table 1, with the exact-label HaluEval (and FaithBench) rows |
| `tables/table2_verifiers.tex` | Table 2 |
| `tables/table3_detection.tex` | Table 3: BA and AUROC on every set, AUROC drop, speed; bold = best fair, underlined = tied with it |
| `tables/table4_recall_by_error_type.tex` | Table 4 |
| `tables/table5_confirmatory.tex` | New: confirmatory run with 95% intervals |
| `figures/figure4_auroc.pdf` | Figure 4 as AUROC with 95% intervals (`figure4b_balanced_accuracy.pdf` for BA) |
| `figures/figure5_error_types.pdf` | Figure 5 |
| `figures/figure6_halueval_label_noise.pdf` | New: HaluEval AUROC with output-level vs exact labels |
| `figures/figure7_confirmatory_auroc.pdf` | New: confirmatory run |
| `tables/table6_ensembles.tex`, `figures/figure8_ensembles.pdf` | New: ensembles of verifiers fitted on RAGTruth validation only (`src/ragverifier/ensemble.py`), with paired gains over the single verifier chosen on validation |
| `tables/table7_improvement.tex` | New: headline numbers of manuscript v1 next to the revised best verifier and ensemble |
| `tableA*`, `figureA*` | Appendix: RAGTruth's own labels, matched-novelty control, model size |
| `section_numbers.json` | Every number Sections 5.1-5.4 and 6.2 quote |

Figures are drawn at printed size (7 in wide, 7.5-8 pt text) as PDF with embedded fonts
and 300-dpi PNG. Tables are LaTeX (booktabs) and CSV. AUROC is the primary measure
because it needs no threshold; comparisons with the best verifier use a paired bootstrap
with Holm correction. `paper/claims_check.md` lists each claim of manuscript v1 with its
current number and whether it holds. `py scripts/05_dashboard_data.py` writes the data
files of the results dashboard (`outputs/dashboard/`).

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
