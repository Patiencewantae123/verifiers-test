# Sentence-level hallucination detection in RAG

Code, scores and results for the paper *Cross-Dataset Evaluation of Open Verifiers for Sentence-Level Hallucination
Detection in Retrieval-Augmented Generation*.

The study asks how well small open verifiers detect sentences that the retrieved evidence does not support, and whether
their ranking and thresholds carry over to other datasets. It scores 27 verifier configurations on RAGTruth, two label
versions of HaluEval, and FaithBench. Thresholds are tuned on RAGTruth validation data only. Ten verifiers are tested again on
larger samples.

**The results of the revised paper are in [results_revised](results_revised/PAPER_RESULTS.md), those of the first submission in
`results_old/`. [OLD_AND_REVISED.md](OLD_AND_REVISED.md) shows which old table became which new one and what changed.**

## Where things are

| Folder or file | Contents |
| --- | --- |
| `src/ragverifier/` | Data loading, sentence splitting, verifiers, error-type rules, metrics |
| `scripts/` | The numbered steps of the first run |
| `configs/01_diagnose.yaml` | Datasets, samples and verifiers, with pinned versions |
| `results_revised/` | Tables, figures, scripts and saved outputs of the revised paper |
| `results_old/` | Tables and figures of the first submission; `not_in_paper/` holds results that no version uses |
| `outputs/merged/` | One table per run with the score of every verifier for every sentence, used by both versions |
| `outputs/results/` | Metrics and predictions of the first run, used by both versions |
| `audit/` | Sample and answers for the human check |
| `app.py` | Viewer for the results and the form for the human check |
| `tests/` | Unit tests |

`scripts/03_paper.py` writes its tables and figures to `results/paper/`, so the files in `results_old/`
stay as they were submitted.

## Setup

Python 3.10 or newer. The reported runs used Python 3.14.6 on a Windows 11 desktop without a GPU. The exact package versions
of that first run are in `requirements-lock.txt`. The second-round analyses in `results_revised/` used a separate
environment, listed in `results_revised/README.md`.

```powershell
py -m pip install -e ".[test,app]"
```

The datasets and model weights (about 42 GB) are downloaded on first use. Bespoke-MiniCheck-7B and the Llama judge run
4-bit in [Ollama](https://ollama.com) with an 8k context window:

```powershell
ollama pull bespoke-minicheck
"FROM bespoke-minicheck`nPARAMETER num_ctx 8192" | Out-File -Encoding ascii Modelfile
ollama create bespoke-minicheck:ctx8k -f Modelfile
"FROM llama3.1:8b`nPARAMETER num_ctx 8192" | Out-File -Encoding ascii Modelfile
ollama create llama3.1:8b-ctx8k -f Modelfile

$env:RAG_LLM_BASE_URL = "http://localhost:11434/v1"
$env:RAG_LLM_API_KEY = "ollama"
$env:RAG_TAGGER_MODEL = "llama3.1:8b-ctx8k"
$env:RAG_LLM_JUDGE_MODEL = "llama3.1:8b-ctx8k"
```

LLM-AggreFact is a gated dataset and is not part of the reported results. To use it, accept its terms on
[Hugging Face](https://huggingface.co/datasets/lytang/LLM-AggreFact) and run `hf auth login`.

## Commands

The analyses of the current paper need only the saved scores and the three public datasets. The commands are in
[results_revised/README.md](results_revised/README.md).

To score the sentences again:

```powershell
py scripts/00_describe_data.py
py scripts/01_diagnose.py --debug            # short test
py scripts/01_diagnose.py --per-class 400    # screening run, all verifiers
py scripts/01_diagnose.py --per-class "default=400,ragtruth_validation=500,ragtruth_test=1500,halu_eval_single=1000,faithbench=700" --only factcg,minicheck_deberta,minicheck_flan_t5,deberta_long_nli,deberta_large_zeroshot,modernbert_large_zeroshot,hhem,alignscore_large,lettucedetect_large,bespoke_minicheck_q4
py scripts/02_robustness.py results/<screening run>
py scripts/03_paper.py --screening results/<screening run> --confirm results/<expanded run>
py scripts/collect_outputs.py --screening results/<screening run> --confirm results/<expanded run>
```

Scoring took about 56 CPU hours. Scores are cached in `results/score_cache.sqlite3`, so a stopped run continues where it
ended. The files call the expanded run "confirmatory", which was its earlier name.

Other commands:

```powershell
py -m streamlit run app.py    # view results, label sentences
py -m pytest                  # tests
```

### Hugging Face GPU jobs

`scripts/06_hf_gpu.py` can score the complete test sets on Hugging Face Jobs, which are billed per minute. The paper does
not use this. The steps are `stage`, `launch <job>` and `merge <job>`; the start of the script explains them.

## Limits

- The samples have equal numbers of supported and unsupported sentences. Precision at the natural rate is calculated
  separately.
- HaluEval with one-sentence outputs also differs in task and length from the output-level version, so its higher scores
  cannot be put down to cleaner labels. Sentence length alone reaches an AUROC of 0.878 there; the highest verifier has 0.860.
- Both LettuceDetect models were trained on RAGTruth. They are reported but left out of averages, rankings and tests.
- The error types come from rules. The human check is not finished.

## Data sources

[RAGTruth](https://github.com/ParticleMedia/RAGTruth), [HaluEval](https://github.com/RUCAIBox/HaluEval) and
[FaithBench](https://github.com/vectara/FaithBench) (CC BY-NC-SA 4.0). Each verifier's model page and version are in
`configs/01_diagnose.yaml`.
