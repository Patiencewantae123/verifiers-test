#  RAG sentence verifier

This repository implements **Stage 1 (diagnosis) only**. The requested workflow
explicitly stops after Stage 1 and its error-type results are a go/no-go gate for
later augmentation and training. Nothing is pre-filled or simulated: every number below
comes from the committed runs. The paper's tables and figures are in `paper/`, and the
charts, per-sentence predictions and run times are in `outputs/`.

## Results

These are the final runs, finished on 2026-11-18. Two runs supply the numbers:

- **Screening run** (`results/01_diagnose_20261117T160128Z`): every verifier, 27 in all, on
  400 unsupported + 400 supported sentences per set.
- **Confirmatory run** (`results/01_diagnose_20261116T094503Z`): 10 verifiers chosen in
  advance, on larger samples that contain the screening ones.

Terms used below:

- **AUROC** is the primary measure because it needs no threshold.
- **Tied** means not significantly below the best: paired bootstrap, Holm-corrected.
- **Fair** means not trained on RAGTruth, which excludes the two LettuceDetect models.

Every AUROC and balanced accuracy was recomputed from the saved prediction files on
2026-11-22. All 148 values match `metrics.json` exactly.

**Best verifier per set** (confirmatory samples):

| Set (unsupported + supported) | Best fair verifier | AUROC [95% CI] | Next best |
| --- | --- | --- | --- |
| RAGTruth test (1,454 + 1,500) | Bespoke-MiniCheck-7B (4-bit) | 0.896 [0.885, 0.908] | FactCG-DeBERTa 0.875, significantly lower |
| HaluEval, exact sentence labels (1,000 + 1,000) | DeBERTa-base long NLI | 0.860 [0.843, 0.875] | FactCG-DeBERTa 0.851, tied |
| FaithBench (664 + 700) | FactCG-DeBERTa | 0.687 [0.659, 0.716] | word-overlap baseline 0.606, which FactCG beats by 0.081 [0.044, 0.118] |

Each set has a different leader, so no single verifier is best across domains. On exact-label
HaluEval, sentence length alone beats every verifier (see *Best system*).

**What the results show:**

1. **Most of the HaluEval drop is label noise; the FaithBench drop is real.** Moving from
   RAGTruth to each other set, the fair verifiers' mean AUROC changes by:
   - −0.112 on HaluEval with its output-level labels;
   - −0.006 on HaluEval items whose sentence labels are exact;
   - −0.185 on FaithBench, whose labels come from human annotators.
2. **Out of domain, ranking fails, not the threshold.** Re-tuning the threshold inside each
   set changes the median fair verifier's balanced accuracy by less than 0.01 (Table A6).
3. **The in-domain leaderboard does not transfer.** The order of verifiers on RAGTruth and on
   exact-label HaluEval agrees only weakly: Kendall's τ = 0.40 [0.33, 0.52], where sampling
   alone would allow 0.83. The best model on RAGTruth ranks 7th on exact-label HaluEval
   (Table A7).
4. **Rules can type only the easy errors.** No error-type rule matches 80% of the
   unsupported RAGTruth sentences.
   - On RAGTruth, verifiers catch the rule-typed errors far more often than the rest: median
     recall 0.90 for numeric errors and 0.85 for entity errors, against a mean of 0.70 for
     untyped ones.
   - On FaithBench all three are low: 0.43, 0.37 and 0.25.
   - The gap holds when typed and untyped sentences have the same share of words that are
     not in the evidence (Table A2).
5. **Model size does not predict accuracy.** Spearman's ρ between parameter count and
   balanced accuracy is 0.12–0.20 on every set (p > 0.3, 25 fair verifiers from 59M to 8B
   parameters).
6. **How an LLM judge's answer is read matters.** The same Llama-3.1-8B model reaches AUROC
   0.653 on RAGTruth when asked to type a probability. Scored by its probability of answering
   "Yes" (P(Yes)), it reaches 0.818 [0.789, 0.846]. This judge is exploratory: it was added
   after the other results were known.
7. **At the real error rate, most flags are false alarms.** RAGTruth test is 7.7% unsupported
   (Table A5).
   - The best fair verifier there (Bespoke) has precision 0.35 [0.32, 0.38] and AUPRC 0.565.
   - The median fair verifier's precision is 0.18.
8. **On the screening sample, ensembles help out of domain, not in domain.** On the exam's unseen
   sentences, a fair ensemble of 9 verifiers beats Bespoke on every set (see *Best system*). On the
   screening sample, the stacked ensemble is fitted on RAGTruth validation only (Table 6).
   - It adds 0.034–0.045 AUROC on the three other sets. The gain is significant on both
     HaluEval sets. On FaithBench it is significant only when the exploratory P(Yes) judge is
     in the ensemble.
   - On RAGTruth it adds 0.017, which is not significant.

**Limits of these results:**

- The samples are class-balanced CPU samples, not the complete test sets. GPU jobs for the
  complete sets are ready (see *Full test sets on a GPU*).
- Bespoke-MiniCheck-7B is a 4-bit build, not the bf16 reference model.
- LLM-AggreFact is gated and was not evaluated.
- FaithBench has only 74 passages. The intervals above resample sentences as if they were
  independent, so they are too narrow there. Resampling passages changes FactCG's lead over the
  word-overlap baseline from 0.081 [0.044, 0.118] to 0.081 [0.030, 0.133], which still excludes 0.
- Error types come from rules only. The human audit has 1 of 200 sentences labelled, so how
  well the rules agree with people is not yet measured.

**Where the details are:**

- [paper/claims_check.md](paper/claims_check.md) checks every claim of manuscript v1 against
  these numbers.
- `paper/tables/` and `paper/figures/` hold the tables and figures.
- `paper/section_numbers.json` holds every quoted value.
- `outputs/graphs/` holds the charts.

### CAS v1 verifier

CAS v1 is the author's conflict-aware RAG system
([repository](https://github.com/Patiencewantae123/CAS-pregeneration-verification-RAG-)). It filters
retrieved passages with an NLI conflict graph built from `cross-encoder/nli-deberta-v3-base`. Its verifier
was added on 2026-11-23, after the results above were known.

- It ran on its own (`results/01_diagnose_20261123T040406Z`) over the same screening sentences, so none of
  the numbers above include it.
- It is scored with CAS's own rule (`verifiers.CasNliScorer`):
  - each sentence and evidence chunk is scored in both directions;
  - the probabilities are averaged;
  - the scale is contradiction 1, neutral 0.5, entailment 0.
- On 40 pairs that fit in one chunk, its scores match CAS's own code to within 10⁻⁶.

| Set | CAS AUROC [95% CI] | Rank among 28 | DeBERTa-base long NLI − CAS |
| --- | --- | ---: | --- |
| RAGTruth test | 0.566 [0.527, 0.605] | 27 | +0.243 [+0.199, +0.287] |
| HaluEval, output-level labels | 0.581 [0.543, 0.620] | 27 | +0.118 [+0.076, +0.162] |
| HaluEval, exact labels | 0.628 [0.590, 0.667] | 26 | +0.226 [+0.187, +0.265] |
| FaithBench | 0.472 [0.431, 0.511] | 27 | +0.116 [+0.070, +0.163] |

- **CAS's verifier is close to chance on every set.** On FaithBench its interval contains 0.5.
- **Reading both directions helps only on exact-label HaluEval.** There it adds 0.078 [0.043, 0.115]
  over the same model read one way. On the other three sets the change is within ±0.03 and not
  significant (Holm-corrected).
- **A replacement of the same size is far better.** DeBERTa-base long NLI has the same size (184M) and
  the same three labels. It is better by 0.12–0.24 AUROC on every set.
- **It is slower.** CAS scores 0.90 sentences/s on RAGTruth test, against 2.04 for the one-way reading,
  because it runs every input twice.
- **This agrees with the CAS paper,** whose detector caught under 10% of conflicts. Stage 1 tests whether
  a sentence is supported by its evidence, while CAS needs contradictions between passages, so the two
  measure related but different tasks.

Details, including AUROC by error type, are in `outputs/results/cas_verifier.md`.

### Best system

This is the strongest detector these verifiers allow. It was added on 2026-11-29, after the results
above were known, so none of the numbers above include it.

- **System:** a logistic regression with non-negative weights on the scores of 11 verifiers: 9
  fair ones and both LettuceDetect models. It uses no text features.
- **Design:** more than 200 fitted combinations were compared on RAGTruth validation and the screening
  samples. The design was then frozen in [configs/09_best.yaml](configs/09_best.yaml).
- **Exam:** the frozen design was then tested once on confirmatory sentences that no ensemble had been
  tested on. They are outside the screening samples and are not exact copies of sentences there.
  Single-verifier results on the confirmatory samples were already known.
- **No leakage from exam labels:** the system is fitted on 800 RAGTruth test sentences from the
  screening sample. For the RAGTruth exam it is cross-fitted by passage. For the other two exams it
  uses no labels from their domain.
- **Why not validation?** LettuceDetect was trained on RAGTruth's train split, which contains the
  Stage 1 validation sentences. Its scores there look too good, so nothing that uses it is fitted there.

AUROC on the exam [95% CI, resampling passages]:

| System or verifier | RAGTruth test (1,053 + 1,099) | HaluEval, exact labels (600 + 600) | FaithBench (261 + 295) |
| --- | --- | --- | --- |
| **Best system** (11 verifiers, 2 trained on RAGTruth) | **0.935** [0.914, 0.950] | 0.812 [0.787, 0.838] | **0.725** [0.674, 0.775] |
| Fair system (the 9 fair verifiers) | 0.911 [0.893, 0.926] | 0.818 [0.793, 0.843] | 0.677 [0.628, 0.729] |
| Bespoke-MiniCheck-7B (4-bit), the choice on validation | 0.895 [0.875, 0.911] | 0.787 [0.759, 0.814] | 0.612 [0.554, 0.666] |
| Strongest single verifier on the design data | LettuceDetect-large 0.918 | DeBERTa-base long NLI 0.863 | LettuceDetect v2 0.718 |
| Sentence length only, no model | 0.507 | **0.878** | 0.577 |

The design-data AUROCs were 0.933, 0.820 and 0.724, so there was almost no drop on new sentences.

Planned comparisons (AUROC difference; Holm-corrected over the 9 primary tests):

| Best system minus | RAGTruth test | HaluEval, exact labels | FaithBench |
| --- | --- | --- | --- |
| Bespoke, the choice on validation | +0.039 [+0.030, +0.049] | +0.026 [+0.011, +0.041] | +0.113 [+0.062, +0.165] |
| Strongest single verifier for that set | +0.017 [+0.010, +0.024] | **−0.050** [−0.068, −0.033] | +0.007 [−0.027, +0.044] n.s. |
| Paper's stacking method on the same 9 fair verifiers | +0.024 [+0.016, +0.031] | −0.008 [−0.018, +0.002] n.s. | +0.047 [+0.013, +0.085] |

- **RAGTruth: the best result.** The system beats all three comparators. It is not "fair" in the
  paper's sense, because LettuceDetect was trained on RAGTruth's train split.
- **FaithBench: the highest score, but tied with LettuceDetect v2.** The interval is wide because the
  set has only 74 passages. Balanced accuracy is 0.613, so a threshold set on RAGTruth still works poorly here.
- **HaluEval: the system is not the best.** DeBERTa-base long NLI beats it significantly. Sentence
  length on its own also scores higher (0.878), but that difference was not tested.
- **The fair system is also better than Bespoke on all three sets:** +0.016, +0.031 and +0.066,
  all significant (3 secondary tests). Non-negative weights do no better than the paper's stacking
  method on the same verifiers (0.911, 0.820 and 0.677).

**HaluEval can reward a detector for noticing length.** In exact-label HaluEval the unsupported
answers have a median of 10 words and the supported ones 2. On the QA items, length alone reaches
0.968 (screening sample).

- Show results on this set beside a length-only baseline, and do not train or tune on its labels.
  During design, a model that was given length and fitted on HaluEval labels reached 0.939. It was
  rejected for that reason.
- This does not show that length hides a drop from RAGTruth. Among sentences of similar length, the
  fair verifiers' mean change on HaluEval is −0.073 if pairs may mix tasks (as planned) and +0.101 if
  each pair comes from one task (post hoc, added after the exam). The sign depends on the pairing.
- The FaithBench drop stays under every way of pairing (−0.149 to −0.185).

Details, including balanced accuracy, weights and the length checks, are in
`outputs/results/best_system.md`. To reproduce them:

```powershell
py scripts/09_best.py --score   # scores missing from the cache (LettuceDetect v2: 20 min)
py scripts/09_best.py           # exam report
py scripts/11_journal.py        # journal tables, figures and page (outputs/journal/results.html)
```

## Run time

All runs used one CPU-only desktop:

- Intel Core Ultra 5 225 (10 cores), 15 GB RAM, Windows 11;
- Python 3.14.6, PyTorch 2.15 (CPU), transformers 5.21;
- Ollama 0.40 on the same CPU for the 4-bit 7–8B models.

### Timeline of the final runs

Times are Korea time (KST, UTC+9), from the run logs.

| Step | Run folder (`results/`) | What it scored | Start | End | Wall clock |
| --- | --- | --- | --- | --- | --- |
| Pilot runs | `01_diagnose_20261111T082430Z` to `…20261113T014418Z` | 200 + 200 per set, half of the screening sample | 11-11 17:24 | 11-13 14:53 | several runs, with code fixes in between |
| Screening, attempt 1 | `01_diagnose_20261113T055449Z` | 400 + 400 per set, 24 of 26 verifiers; then a reboot stopped it | 11-13 14:54 | 11-14 07:43 | 16 h 48 min |
| Screening, restart | `01_diagnose_20261116T034445Z` | the last two verifiers (Bespoke 4-bit, Llama judge with a typed probability); the rest came from the cache | 11-16 12:44 | 11-16 18:45 | 6 h 00 min |
| Confirmatory | `01_diagnose_20261116T094503Z` | 10 verifiers on the larger samples; the screening part came from the cache | 11-16 18:45 | 11-17 05:58 | 11 h 13 min |
| P(Yes) Llama judge | `01_diagnose_20261117T112601Z` | one verifier, 400 + 400 per set | 11-17 20:26 | 11-18 01:01 | 4 h 35 min |
| Screening rebuilt with the judge | `01_diagnose_20261117T160128Z` | nothing new; every score came from the cache | 11-18 01:01 | 11-18 01:01 | 24 s |
| Paper, outputs, dashboard | `03_paper.py`, `collect_outputs.py`, `05_dashboard_data.py` | 2,000 bootstrap draws for every interval and test | 11-18 01:01 | 11-18 01:03 | 1 min 45 s |
| CAS v1 verifier (added later) | `01_diagnose_20261123T040406Z` | one verifier, 400 + 400 per set; not in the paper's runs | 11-23 13:04 | 11-23 13:56 | 51 min 58 s |
| Best-system exam (added later) | none; scores in the cache | LettuceDetect v2 on 3,896 exam sentences; the other verifiers were already scored | 11-29 20:04 | 11-29 20:24 | 20 min 5 s |

From the first pilot run to the final tables took 6 days 8 hours of calendar time. Of that,
2 days 5 hours passed between the last verifier saved before the reboot and the restart.

### Time per verifier

The table below is `outputs/results/runtime.md`, written by `py scripts/07_runtime.py
--screening <run> --confirm <run>` (`collect_outputs.py` also writes it).

- **Speed** is sentences per second, measured only on sentences the model actually computed.
  Answers read back from the cache are excluded.
- **CPU time** is the time to score that many sentences with an empty cache.
- **Complete sets** means every sentence of RAGTruth validation (11,655), RAGTruth test
  (18,919), exact-label HaluEval (26,098) and FaithBench (3,057). Output-level HaluEval is
  capped at 2,000 + 2,000, as in the GPU jobs.

| Verifier | Params | Sentences/s, RAGTruth test | Slowest–fastest set | Screening sample (4,000 sent.) | Confirmatory sample (8,118 sent.) | Complete sets (63,729 sent.) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| AlignScore-base | 125M | 4.3 | 3.9–20.1 | 12 min |  | 2 h 43 min |
| LettuceDetect v2† | 308M | 2.5 | 2.5–11.0 | 20 min |  | 4 h 40 min |
| DeBERTa-v3-base NLI | 184M | 2.1 | 2.1–18.1 | 22 min |  | 5 h 06 min |
| CrossEncoder DeBERTa-v3-base | 184M | 2.0 | 2.0–16.6 | 23 min |  | 5 h 14 min |
| HHEM-2.1-Open | 110M | 1.7 | 1.5–20.6 | 31 min | 59 min | 6 h 33 min |
| DeBERTa-base long NLI | 184M | 1.4 | 1.3–20.8 | 35 min | 1 h 08 min | 7 h 33 min |
| MiniCheck-RoBERTa | 355M | 1.3 | 1.3–6.0 | 39 min |  | 9 h 04 min |
| RoBERTa-large ANLI | 355M | 1.3 | 1.3–6.7 | 39 min |  | 8 h 59 min |
| RoBERTa-large MNLI | 356M | 1.2 | 1.2–6.9 | 41 min |  | 9 h 20 min |
| AlignScore-large | 355M | 1.3 | 1.2–7.0 | 41 min | 1 h 19 min | 8 h 57 min |
| ModernBERT-large zeroshot v2 | 396M | 1.0 | 0.88–7.6 | 52 min | 1 h 41 min | 11 h 26 min |
| LettuceDetect-large† | 396M | 1.0 | 0.96–4.7 | 52 min | 1 h 43 min | 11 h 48 min |
| BART-large MNLI | 407M | 0.92 | 0.91–5.5 | 52 min |  | 12 h 09 min |
| BGE-M3 zeroshot v2 | 568M | 0.89 | 0.89–6.2 | 56 min |  | 12 h 22 min |
| Qwen2.5-0.5B judge | 494M | 0.91 | 0.90–3.1 | 57 min |  | 13 h 24 min |
| DeBERTa-v3-large zeroshot v2 | 435M | 0.78 | 0.68–6.3 | 1 h 06 min | 2 h 09 min | 14 h 35 min |
| DeBERTa-v3-large NLI | 435M | 0.67 | 0.67–5.5 | 1 h 09 min |  | 15 h 50 min |
| MiniCheck-DeBERTa | 435M | 0.66 | 0.65–5.7 | 1 h 15 min | 2 h 27 min | 16 h 36 min |
| Qwen3-0.6B judge | 752M | 0.63 | 0.62–2.1 | 1 h 23 min |  | 19 h 27 min |
| MiniCheck-Flan-T5 | 783M | 0.57 | 0.56–5.0 | 1 h 28 min | 2 h 51 min | 19 h 12 min |
| FactCG-DeBERTa | 435M | 0.51 | 0.51–4.6 | 1 h 34 min | 3 h 05 min | 20 h 55 min |
| Qwen3-1.7B judge | 2.0B | 0.28 | 0.28–0.93 | 3 h 04 min |  | 43 h 15 min |
| ALBERT-xlarge VitaminC | 59M | 0.25 | 0.25–1.7 | 3 h 09 min |  | 43 h 45 min |
| Granite Guardian 3.2 | 3.3B | 0.21 | 0.21–0.60 | 4 h 05 min |  | 2.4 days |
| LLM judge, P(Yes) (Llama-3.1-8B, 4-bit) | 8.0B | 0.21 | 0.10–0.79 | 4 h 35 min |  | 2.6 days |
| Bespoke-MiniCheck-7B (4-bit) | 7.7B | 0.38 | 0.10–0.85 | 4 h 48 min | 7 h 35 min | 2.5 days |
| LLM judge (Llama-3.1-8B, local) | 8.0B | 0.12 | 0.09–0.38 | 7 h 43 min |  | 4.7 days |
| **All 27 verifiers** | | | | **44 h 51 min** | **24 h 57 min** | **25.7 days** |

† Trained on RAGTruth. A blank confirmatory cell means the verifier was not in that run. The
typed-probability Llama judge has no recorded validation speed, so its RAGTruth test speed is
used for validation.

What the table shows:

- **Scoring took about 56 CPU hours in all.** The screening sample takes 44 h 51 min for the
  27 verifiers. The confirmatory run adds 11 h 14 min for the sentences that are not in the
  screening sample.
- **Scoring is nearly all of a run's time.** The confirmatory run's wall clock (11 h 13 min)
  agrees with its scoring time to within a minute. Loading data, tagging and writing files
  add almost nothing.
- **Evidence length drives speed more than model size does.**
  - Exact-label HaluEval, with short QA and dialogue evidence, is scored at a median of
    5.7 sentences/s. RAGTruth is scored at 0.9/s.
  - ALBERT-xlarge has only 59M parameters, because its layers share weights. Yet it is the
    slowest encoder (0.25/s): it runs a 2,048-wide layer 24 times per input.
- **Speed and accuracy do not go together.** The fastest model, AlignScore-base (4.3/s), is
  mid-table.
  - DeBERTa-base long NLI, the leader on exact-label HaluEval, needs 35 min for the screening
    sample.
  - FactCG, the FaithBench leader, needs 1 h 34 min.
  - Bespoke, the RAGTruth leader, needs 4 h 48 min.
  - The 4-bit LLM judges are the slowest, at 0.1–0.4 sentences/s.
- **The complete sets do not fit on this CPU.** Scoring them would take 25.7 CPU days for the
  27 verifiers, which is why they are planned as GPU jobs.

From 2026-11-22, each run records its own time. `metrics.json` has a `timing` block with the
start, the end, and each verifier's wall clock and number of sentences computed.
`stage1_table.md` ends with a *Run time* table.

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
- Compares 26 verifier models plus the configured LLM judge, each with a
  threshold tuned on the RAGTruth validation partition (see *Verifiers* below). The
  judge is scored in two ways: by the probability it types, and by P(Yes). On this
  CPU-only machine, 27 of these ran; Bespoke-MiniCheck-7B at bf16 needs a GPU.
  CAS v1's NLI verifier was added afterwards and is reported on its own (*CAS v1 verifier*).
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
verifier and evaluated test set. `metrics.json` records the run's start, end and wall clock,
and each verifier's wall clock, under `timing`; `stage1_table.md` ends with the same as a
table. Charts are written alongside them:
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
| LLM judge | `RAG_LLM_JUDGE_MODEL` (in these runs Ollama `llama3.1:8b-ctx8k`, Q4_K_M) | 8.0B | prompted judge that types an unsupported probability |
| LLM judge, P(Yes) | Ollama `llama3.1:8b-ctx8k` (Q4_K_M) | 8.0B | the same model with the MiniCheck prompt, scored by P(Yes); added post hoc |
| CAS v1 NLI verifier | `cross-encoder/nli-deberta-v3-base`, scored as CAS scores it | 184M | the conflict checker of the author's CAS system; both directions averaged; added post hoc and reported on its own (*CAS v1 verifier* under *Results*) |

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
| `tableA*`, `figureA*` | Appendix: RAGTruth's own labels (A1), matched-novelty control (A2), model size (A3), LLM judge scoring (A4), precision and AUPRC at the natural rate (A5, A5b), threshold transfer (A6), leaderboard transfer (A7) |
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
`outputs/README.md`. It also writes the run-time table (`outputs/results/runtime.md` and
`runtime.csv`, see *Run time*). Pass `--screening` and `--confirm` to choose the runs, as in
`paper/claims_check.md`; with `--cas <run>` it also writes the CAS comparison
(`cas_verifier.md` and `cas_verifier.json`, see *CAS v1 verifier*), and with
`--best configs/09_best.yaml` it writes the exam report (`best_system.md` and
`best_system.json`, see *Best system*). The results folder is rebuilt each time, so pass both
flags to keep both reports. Without `--screening`
it takes the newest finished run that scored more than one verifier, so a single-verifier
run such as the CAS run is never taken for the screening run.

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
