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
| **Results** | |
| `figures/` | Figures of both versions: `revised/` for the revised paper, `old/` for the first submission, each under its own figure numbers |
| `results_revised/` | Tables and saved outputs of the revised paper, under the numbers in the paper |
| `results_old/` | Tables and saved outputs of the first submission, under its own numbers |
| `OLD_AND_REVISED.md` | Which old table or figure became which new one, and what changed |
| `scores/` | Verifier scores, used by both versions: `screening_run/` (27 verifiers), `expanded_run/` (10 verifiers, larger samples) and `merged/` (one table per run with every sentence) |
| `not_in_paper/` | Results of later experiments and earlier charts that no version of the paper uses. The scripts of those experiments are no longer here; they are in the Git history, for example at commit 91b9c73 |
| **Code** | |
| `configs/` | Datasets, samples and verifiers with pinned versions |
| `src/ragverifier/` | Data loading, sentence splitting, verifiers, error-type rules, metrics |
| `scripts/first_run/` | Scoring, and the tables of the first submission |
| `scripts/revised_analysis/` | Analyses, tables and figures of the revised paper; its `README.md` lists the commands |
| `tests/` | Unit tests |
| **Human check** | |
| `audit/` | Sample and answers |
| `app.py` | Form for the human check, and viewer for new runs |

`scripts/first_run/03_paper.py` writes to `results/paper/`, so the files in `results_old/` and `figures/old/` stay as they were submitted.

## Setup

Python 3.10 or newer. The reported runs used Python 3.14.6 on a Windows 11 desktop without a GPU. The exact package versions
of that first run are in `requirements-lock.txt`. The analyses in `scripts/revised_analysis/` used a separate
environment, listed in the `README.md` there.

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
[scripts/revised_analysis/README.md](scripts/revised_analysis/README.md).

To score the sentences again:

```powershell
py scripts/first_run/00_describe_data.py
py scripts/first_run/01_diagnose.py --debug            # short test
py scripts/first_run/01_diagnose.py --per-class 400    # screening run, all verifiers
py scripts/first_run/01_diagnose.py --per-class "default=400,ragtruth_validation=500,ragtruth_test=1500,halu_eval_single=1000,faithbench=700" --only factcg,minicheck_deberta,minicheck_flan_t5,deberta_long_nli,deberta_large_zeroshot,modernbert_large_zeroshot,hhem,alignscore_large,lettucedetect_large,bespoke_minicheck_q4
py scripts/first_run/02_robustness.py results/<screening run>
py scripts/first_run/03_paper.py --screening results/<screening run> --confirm results/<expanded run>
py scripts/first_run/collect_outputs.py --screening results/<screening run> --confirm results/<expanded run>
```

Scoring took about 56 CPU hours. Scores are cached in `results/score_cache.sqlite3`, so a stopped run continues where it
ended. The files call the expanded run "confirmatory", which was its earlier name.

Other commands:

```powershell
py -m streamlit run app.py    # view results, label sentences
py -m pytest                  # tests
```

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
