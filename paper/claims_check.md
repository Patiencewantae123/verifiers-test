# Claims check: manuscript v1 against the revised results

Every claim the reviewer highlighted, in the paper's order, with the number it now has.

**Source of the numbers.** Run `results/01_diagnose_20261117T160128Z`, built on 2026-11-18. It
is the 2026-11-16 screening run (`01_diagnose_20261116T034445Z`) rebuilt from the score cache,
with one verifier added: the Llama-3.1-8B judge scored by P(Yes) (see "LLM judge scoring"
below). The other 26 verifiers have identical scores, thresholds and metrics. Every verifier
is scored on **400 unsupported + 400 supported sentences per set**, twice the paper's
200 + 200. The confirmatory run `results/01_diagnose_20261116T094503Z`, finished on
2026-11-17, scores the 10 pre-specified verifiers on larger samples (see "Confirmatory run"
below).

**Changes since manuscript v1:**

- **Label-exact HaluEval set added.** It contains items whose correct and hallucinated
  outputs are both one sentence, so each sentence's label is exact.
- **FaithBench added** as a second human-labelled domain. It contains news summaries from
  10 LLMs, with span labels from human annotators.
- **Three more models scored:** Bespoke-MiniCheck-7B (a 4-bit build) and a local
  Llama-3.1-8B judge, scored in two ways: by the probability it types, and by P(Yes).
- **Intervals and tests on every number.** Each has a 95% bootstrap interval. "Tied with the
  best" means not significantly below the best, by a paired bootstrap with Holm correction.

"Fair" means not trained on RAGTruth. That excludes the two LettuceDetect models, as in the
paper, and leaves 25 fair verifiers instead of 22.

**Where the files are.** All values are in `paper/section_numbers.json`, and the tables and
figures are in `paper/`. Rebuild everything with:

```
py scripts/03_paper.py --screening results/01_diagnose_20261117T160128Z --confirm results/01_diagnose_20261116T094503Z
py scripts/collect_outputs.py --screening results/01_diagnose_20261117T160128Z --confirm results/01_diagnose_20261116T094503Z
```

The second command copies the graphs into `outputs/graphs`, the screening results into
`outputs/results` and the confirmatory results into `outputs/results/confirmatory`. The
paper figures there are the copies sized for Word.

**Still to come.** The numbers will move once more when the complete test sets have been
scored (GPU jobs, see the README) and Bespoke-MiniCheck-7B at full precision replaces the
4-bit build. Rerun `03_paper.py` then, and recheck this file.

**Verdicts:**

- **Holds:** the claim stands as written.
- **Revise:** the number or the conclusion changes.
- **Soften:** the direction holds, but the wording is too strong.
- **Done:** a stated limitation has been addressed.

## Abstract and the three findings

| Claim in v1 | v1 value | Now (400 + 400) | Verdict |
| --- | --- | --- | --- |
| Fair verifiers' mean BA falls from RAGTruth to HaluEval | 0.695 → 0.599 | Output-level labels: 0.704 → 0.616. **Exact labels: 0.704 → 0.708.** FaithBench: 0.704 → 0.549 | Revise |
| "AUROC falls by a similar 0.123, so the loss is in ranking" | −0.123 | Output-level: −0.112. **Exact labels: −0.006.** **FaithBench: −0.185** | Revise |
| "Parameter count does not predict accuracy" (Spearman ρ, size vs BA) | 0.15 (RAGTruth), 0.02 (HaluEval) | 0.16 (p = 0.45), 0.12 (p = 0.58), 0.15 on exact labels (p = 0.47), 0.20 on FaithBench (p = 0.35); n = 25 | Soften |
| A 184M long-context NLI model ranks best on HaluEval | AUROC 0.710 | Exact labels: still first, at 0.854 [0.828, 0.879]. It is tied with FactCG (0.846), Granite Guardian (0.837) and the P(Yes) Llama judge (0.833). Output-level labels: second (0.699), behind DeBERTa-v3-large zeroshot (0.721), with seven others tied | Holds, with a tie |
| Rule-typed errors are caught at median recall 0.80–0.94, unresolved ones at a mean of 0.71 / 0.54 | as stated | NUMERIC / ENTITY medians vs mean unresolved recall: RAGTruth 0.90 / 0.85 vs 0.70; HaluEval 0.90 / 0.96 vs 0.55; exact labels 0.98 / 0.95 vs 0.61. **FaithBench: 0.43 / 0.37 vs 0.25** | Holds for RAGTruth and HaluEval only |
| "Argue for verification layers that target relational and semantic errors" | — | The typed-vs-unresolved gap survives exact labels (0.96 vs 0.62) and holds at matched lexical novelty (table A2). For example, on RAGTruth sentences with 0–25% novel words: 0.83 vs 0.43 | Holds |

**Suggested new finding 1:** *"With HaluEval's output-level labels, the mean AUROC of fair
verifiers falls by 0.112 from RAGTruth, as in earlier work. On HaluEval items whose labels
are exact at the sentence level, it falls by only 0.006, and mean BA rises by 0.004. Most
of the apparent loss on HaluEval therefore comes from labelling every sentence of a
hallucinated output as unsupported. A real loss remains on FaithBench, whose labels come
from human annotators. There, mean AUROC falls by 0.185. Even the best verifier
(FactCG-DeBERTa) reaches only 0.687 on the confirmatory sample of 664 + 700 sentences, 0.08
above a word-overlap baseline."*

On the 400 + 400 sample, FactCG's lead over the word-overlap baseline was not significant
after Holm correction. On the larger confirmatory sample it is: +0.081 [0.044, 0.118]. Quote
the confirmatory number.

This replaces the single "cross-domain drop" story with two separate results:

1. On HaluEval, most of the drop is label noise.
2. On FaithBench, the drop is real.

**Caveats to state in the paper:**

- **What the exact set covers.** It contains only QA and dialogue, because HaluEval
  summaries are never one sentence. Recall on HaluEval's multi-sentence summaries is 0.41,
  against 1.00 on one-sentence dialogue outputs. Whether that gap is label noise or harder
  content is settled by the human audit, which includes 50 sentences from multi-sentence
  HaluEval outputs.
- **How FaithBench was built.** Its summaries were chosen where existing detectors
  disagreed, so low scores are partly by design. Check the wording against the FaithBench
  paper before you cite this.

## Section 4: setup

| Text in v1 | Now | Verdict |
| --- | --- | --- |
| "Bespoke-MiniCheck-7B requires a CUDA GPU" | Scored as a 4-bit (Q4_K_M) build through Ollama on CPU. Say it is not the bf16 reference model. A GPU job for the bf16 model is ready | Revise |
| "The API LLM judge requires credentials that were not configured" | A local Llama-3.1-8B judge (4-bit) was scored two ways: asked to type a probability with the v1 prompt, and by P(Yes) with the MiniCheck prompt (see "LLM judge scoring") | Revise |
| Sampling: "200 supported and 200 unsupported" | **400 + 400 per set**. Samples are nested, so the paper's 200 are inside the 400 | Revise |
| "Python 3.10 … transformers ≥ 4.48" | The runs used Python 3.14.6 and transformers 5.21 | Revise (fact check) |
| Table 1 | `tables/table1_evaluation_sets.tex` adds the exact-label HaluEval row (26,098 sentences) and FaithBench (3,057 sentences, 664 unsupported) | Replace |
| Table 2 | `tables/table2_verifiers.tex`: Bespoke (4-bit) and both Llama judges go under *Prompted judges* | Replace |

## Section 5.1: in-domain

| Claim in v1 | v1 value | Now | Verdict |
| --- | --- | --- | --- |
| MiniCheck-DeBERTa has the best BA | 0.787 | Bespoke-MiniCheck-7B (4-bit): **0.816** [0.790, 0.842]. FactCG, MiniCheck-DeBERTa (0.778) and MiniCheck-Flan-T5 are tied with it | Revise |
| FactCG-DeBERTa has the best AUROC | 0.887 | Bespoke (4-bit): **0.897** [0.875, 0.918]. Only FactCG (0.884) is tied | Revise |
| LettuceDetect BA (trained on RAGTruth) | 0.853, 0.877 | LettuceDetect-large 0.871, v2 0.851. Still the two highest, as expected from in-domain training | Holds (check which v1 value belongs to which model) |
| CrossEncoder and Qwen2.5-0.5B are close to chance | AUROC 0.534, 0.578 | 0.557, 0.600 | Holds |

## Section 5.2: transfer to an unseen domain

| Claim in v1 | v1 value | Now | Verdict |
| --- | --- | --- | --- |
| "Every verifier loses accuracy on HaluEval" | 22/22 | Output-level: 24/25. **Exact labels: 10/25.** FaithBench: 25/25 | Revise |
| "The loss is mainly a ranking failure" | — | True for output-level HaluEval and for FaithBench. On exact-label HaluEval there is almost no loss | Revise |
| Spearman of BA between the two sets | 0.67 (p < 0.001) | Output-level 0.51 (p = 0.009); exact 0.48 (p = 0.016); FaithBench 0.75 (p < 0.001) | Soften |
| "Long-context binary-entailment models transfer best" (lose 0.095–0.103) | — | Exact labels: DeBERTa-base long NLI gains 0.045 AUROC, ModernBERT gains 0.010, DeBERTa-v3-large zeroshot loses 0.016. Granite Guardian (+0.058), the P(Yes) Llama judge (+0.015) and the typed-probability Llama judge (+0.139) also gain, the last from a low start. **FaithBench: DeBERTa-base long NLI loses 0.221**, about as much as the rest | Soften: holds on HaluEval only |
| Grounding classifiers lose about twice as much (≈0.21) | 0.21 | Output-level AUROC loss: FactCG 0.190, MiniCheck-Flan-T5 0.210, MiniCheck-DeBERTa 0.186, MiniCheck-RoBERTa 0.149, so v1 reproduces. Exact labels: 0.038, 0.092, 0.122, 0.063 | Soften |
| LettuceDetect drops most (0.29–0.30), "which shows how quickly in-domain training overfits" | 0.29–0.30 | Output-level: 0.300 and 0.279 (reproduced). Exact labels: LettuceDetect-large 0.187 (still the largest), v2 0.107. FaithBench: 0.257, 0.195 | Soften |

## Section 5.3: model size and cost

| Claim in v1 | v1 value | Now | Verdict |
| --- | --- | --- | --- |
| "Parameter count does not predict accuracy" | ρ 0.15 / 0.02 | ρ between 0.12 and 0.20 on all four sets, all p > 0.3, n = 25. Table A3 (AUROC, 26 models) gives intervals that reach about +0.5: RAGTruth 0.14 [−0.22, 0.50], exact labels 0.23 [−0.16, 0.55]. A moderate positive effect therefore cannot be ruled out. See the note on judges below | Soften |
| The two largest models rank 15th and 16th of 22 on RAGTruth BA | Granite, Qwen3-1.7B | The largest are now the two Llama-3.1-8B judges, 6th (P(Yes)) and 21st (typed probability) of 25, and Bespoke 7.7B (**1st**). Granite (3.3B) is 12th. The same 8B model ranks 6th or 21st depending on how it is scored. On output-level HaluEval the typed-probability judge is 2nd | Revise |
| "Mid-sized encoders … offer the best accuracy per unit of compute" | — | DeBERTa-base long NLI (184M, 1.4 sentences/s on CPU) leads exact-label HaluEval. FactCG (435M, 0.5/s) leads FaithBench. Bespoke 7.7B leads RAGTruth at 0.4/s | Holds |

**Judges only (new rows in Table A3).** With the P(Yes) judge, six prompted judges have a
known size (0.5B–8B), the minimum for this test. Among them AUROC rises with size: ρ = 0.89
[0.20, 1.00] on RAGTruth (p = 0.02), 0.77 [0.00, 1.00] on exact labels, 0.71 [−0.09, 1.00] on
FaithBench, and a perfect 1.00 on output-level HaluEval (its bootstrap interval collapses to
[1.00, 1.00] because the six are perfectly ordered). Six models, and a test that exists only
because of a post-hoc verifier, cannot carry a claim. Mention it at most as a direction for
future work.

**Suggested wording:** *"Between 59M and 8B parameters, size does not reliably predict
accuracy on any of the four sets (Spearman ρ 0.12–0.20, p > 0.3, 25 verifiers). The
intervals still allow a moderate positive relation. The largest grounding judge,
Bespoke-MiniCheck-7B, leads in domain but not elsewhere. On exact-label HaluEval a 184M
long-context NLI model is statistically tied for first, and on FaithBench a 435M grounding
classifier leads."*

**Speed correction.** The speeds in the earlier tables listed the typed-probability Llama
judge at 0.25 sentences/s on RAGTruth. That figure counted answers read back from the cache.
Measured on answers the model computed, it is 0.12/s; Table 3 now uses that value. Each
speed is now the measurement taken over the most sentences. For the confirmatory verifiers
that is the confirmatory run: for example, Bespoke is now 0.38/s over 2,152 sentences, not
0.14/s over 246.

## Section 5.4: error types

| Claim in v1 | v1 value | Now | Verdict |
| --- | --- | --- | --- |
| "No sentence met the MULTI_PASSAGE rule" | 0 | 0 in all four sets | Holds |
| Share of unsupported sentences that no rule types | 81.0% / 74.5% | RAGTruth 80.0%, HaluEval 77.5%, exact labels 49.5%, FaithBench 79.8% | Holds; add the new sets |
| "Surface errors are largely solved" | 0.93 / 0.87 (RAGTruth) | Medians 0.90 / 0.85 on RAGTruth; 0.98 / 0.95 on exact labels. **FaithBench: 0.43 / 0.37** | Revise: true for RAGTruth and HaluEval, not for FaithBench |
| Mean recall on UNRESOLVED | 0.71 / 0.54 | 0.70 / 0.55; 0.61 on exact labels; 0.25 on FaithBench | Holds |
| 19 of 22 catch ≥80% of ENTITY errors; only the two near-chance models catch >70% of UNRESOLVED | 19/22; 2 | ENTITY ≥ 0.80: RAGTruth 19/25, HaluEval 25/25, exact 24/25, FaithBench 1/25. UNRESOLVED > 0.70 on HaluEval: 3, all near chance (CrossEncoder, Qwen2.5-0.5B, RoBERTa-large MNLI). On exact labels: FactCG (0.80), the P(Yes) Llama judge (0.76) and Qwen2.5-0.5B | Revise: on exact labels accurate verifiers (FactCG, the P(Yes) judge) recover most unresolved errors |
| "Larger judges do worst on this class" (Granite 20%, Qwen3-1.7B 24%) | 0.20 / 0.24 | Output-level: Qwen3-1.7B 0.27 and Granite 0.33, still the two lowest. Exact labels: Qwen3-1.7B 0.30 is lowest, but Granite rises to 0.56 (mid-table). The largest judge, Llama-3.1-8B scored by P(Yes), reaches 0.58 and 0.76 | Soften: say "Qwen3-1.7B does worst"; size is not the cause |

## New: LLM judge scoring (Table A4)

The Llama-3.1-8B judge was first scored the way v1 describes the API judge: asked to type an
`unsupported_probability`. It answered almost only 0, 0.5 or 1 (5–8 distinct values on 800
sentences), so most of its AUROC came from ties. The same model was rescored the way
Bespoke-MiniCheck is scored: the MiniCheck prompt, one generated token, and
unsupported = 1 − P(Yes) / (P(Yes) + P(No)). This gives a continuous score (790–800 distinct
values).

| Set | Typed probability | P(Yes) | Difference [95% CI] | Bespoke-MiniCheck-7B, same protocol: difference to P(Yes) Llama |
| --- | --- | --- | --- | --- |
| RAGTruth test | 0.653 | **0.818** [0.789, 0.846] | +0.165 [0.136, 0.193] | Bespoke better: +0.078 [0.054, 0.106] |
| HaluEval, output labels | 0.686 | 0.684 | −0.002 [−0.028, 0.023], n.s. | tied: −0.020 [−0.042, 0.002] |
| HaluEval, exact labels | 0.793 | **0.833** [0.805, 0.861] | +0.041 [0.019, 0.065] | Llama better: −0.040 [−0.060, −0.019] |
| FaithBench | 0.568 | **0.641** [0.602, 0.680] | +0.072 [0.035, 0.109] | tied: +0.017 [−0.015, 0.049] |

All values are AUROC. The intervals come from a paired bootstrap over sentences; the p-values
in Table A4 are Holm-corrected over all eight comparisons.

What this shows:

1. **How the judge is read out matters as much as which model is used.** The same weights
   gain 0.04–0.17 AUROC on three of the four sets. On output-level HaluEval nothing changes,
   which fits finding 1: those labels are too noisy to separate verifiers.
2. **Fine-tuning for fact-checking helps in domain but not out of domain.** With the prompt
   and scoring held fixed, Bespoke beats the general Llama model on RAGTruth. It loses to it
   on exact-label HaluEval and ties on FaithBench.
3. **The P(Yes) judge is tied with the best fair verifier** on exact-label HaluEval,
   output-level HaluEval and FaithBench, but not on RAGTruth.
4. **It also recovers unresolved errors.** Recall on rule-unresolved errors rises from 0.38
   to 0.76 on RAGTruth and from 0.65 to 0.76 on exact labels.

Caveats to state:

- **Post hoc.** This verifier was added on 2026-11-17, after the screening and confirmatory
  results were known. It is not one of the 10 pre-specified confirmatory verifiers. Report it
  as exploratory.
- **One prompt line differs from Bespoke's.** Llama's prompt ends with "Answer with one word:
  Yes or No." Without it, about 2.5% of RAGTruth sentences made Llama start with "I" or
  "Since" instead of Yes/No, so no P(Yes) could be read. These are meta sentences such as
  "Here is a summary of the article in 89 words:".
- **Balanced accuracy can fall while AUROC rises.** On exact-label HaluEval, BA falls from
  0.770 to 0.663. The threshold is tuned on RAGTruth validation and does not carry over to
  this set, although the ranking improves. This is one more reason to keep AUROC primary.
- **Both models are 4-bit builds** run with Ollama on CPU. P(Yes) scoring is also faster than
  a typed answer (0.21 vs 0.12 sentences/s on RAGTruth), because it generates one token.

**Suggested wording:** *"How an LLM judge's verdict is read out matters as much as which
LLM is used. Asked to state a probability, Llama-3.1-8B gave only 5–8 distinct values per
set and reached an AUROC of 0.653 on RAGTruth. Scored by the probability of answering 'Yes',
the same model reached 0.818 [0.789, 0.846]. On exact-label HaluEval it reached 0.833,
statistically tied with the best verifier. Under the same prompt and scoring, the
fact-checking model Bespoke-MiniCheck-7B is better in domain (+0.078 AUROC), worse on
exact-label HaluEval (−0.040) and tied on FaithBench."*

## New: combining verifiers (Table 6, Figure 8)

All ensembles are fitted on RAGTruth validation only. Each is compared with the verifier
that has the best validation AUROC (Bespoke, 4-bit). Significance is Holm-corrected over
all 12 comparisons (4 sets × 3 methods). The stacked ensemble uses every fair screening
verifier, so it now includes the post-hoc P(Yes) judge. The last column gives the earlier
result without it.

| Set | Best single (chosen on validation) | Stacked | Gain [95% CI] | Significant after Holm? | Without the P(Yes) judge |
| --- | --- | --- | --- | --- | --- |
| RAGTruth test | 0.897 | 0.913 | +0.017 [+0.003, +0.030] | No (p = 0.065) | 0.911, +0.015, No (p = 0.17) |
| HaluEval, output labels | 0.663 | 0.705 | +0.041 [+0.026, +0.057] | Yes (p = 0.012) | 0.698, +0.034, Yes (p = 0.012) |
| HaluEval, exact labels | 0.794 | 0.828 | +0.034 [+0.019, +0.050] | Yes (p = 0.012) | 0.819, +0.025, Yes (p = 0.036) |
| FaithBench | 0.658 | 0.702 | +0.045 [+0.018, +0.071] | **Yes (p = 0.012)** | 0.696, +0.038, **No (p = 0.056)** |

The FaithBench conclusion therefore depends on the post-hoc verifier: with it the gain is
significant, without it the gain is not. The one-per-family and top-3 ensembles do not
change. The one-per-family ensemble also gains significantly on both HaluEval sets (+0.029
and +0.037). On exact-label HaluEval, though, every ensemble stays below the best single
verifier for that set (DeBERTa-base long NLI, 0.854). That verifier could only be picked with
the test labels.

**Suggested wording:** *"Combining verifiers protects against a poor in-domain choice: the
model that is best on RAGTruth validation transfers poorly to HaluEval, and a stacked
ensemble recovers 0.03–0.04 AUROC there. Ensembles do not beat the best verifier for a
given domain, and their gain on RAGTruth is not significant after correction. On FaithBench
the gain is significant only when the exploratory P(Yes) judge is included."* Keep this a
secondary result, not a headline.

## Confirmatory run (Table 5, Figure 7)

The 10 verifiers were fixed before this run. The samples are larger than the screening ones
and contain them. HaluEval with output-level labels stays at 400 + 400. The P(Yes) judge is
not in this run.

| Set (sample) | Best fair verifier, AUROC [95% CI] | Tied with it (Holm) | Median interval half-width |
| --- | --- | --- | --- |
| RAGTruth test (1,454 + 1,500) | Bespoke-MiniCheck-7B (4-bit), 0.896 [0.885, 0.908] | none: FactCG (0.875) is now significantly below | ±0.015 |
| HaluEval, exact labels (1,000 + 1,000) | DeBERTa-base long NLI, 0.860 [0.843, 0.875] | FactCG-DeBERTa (0.851) | ±0.022 |
| FaithBench (664 + 700) | FactCG-DeBERTa, 0.687 [0.659, 0.716] | none; word-overlap baseline 0.606 | ±0.030 |
| HaluEval, output labels (400 + 400) | DeBERTa-v3-large zeroshot, 0.721 | 3 others | ±0.037 |

The screening conclusions hold. With the narrower intervals, each set now has one or two
clear leaders, and each is a different model. This supports the paper's point that no
single verifier is best across domains.

## New: what the results mean in deployment (Tables A5–A7)

Three questions a reviewer is likely to ask, which the balanced-sample results cannot answer
on their own. All three are computed from the saved predictions (`ragverifier/deployment.py`);
no model was rerun.

### 1. Precision at the real rate of hallucination (Table A5)

Every evaluation sample is half unsupported. In the full sets, unsupported sentences are
**7.7%** of RAGTruth test and **21.7%** of FaithBench. Each class in a sample is a uniform
random draw from that class, so reweighting the supported sentences gives exact precision and
AUPRC at the natural rate. Table A5 uses the confirmatory run (all 1,454 unsupported RAGTruth
test sentences); Table A5b repeats it for every screening verifier.

| RAGTruth test, 7.7% unsupported | AUROC | AUPRC [95% CI] | Precision [95% CI] | Recall | Flags per 100 sentences (false) |
| --- | --- | --- | --- | --- | --- |
| No skill | 0.500 | 0.077 | 0.077 | — | — |
| Bespoke-MiniCheck-7B (4-bit) | 0.896 | **0.565** [0.512, 0.621] | **0.35** [0.32, 0.38] | 0.75 | 16.6 (10.9) |
| FactCG-DeBERTa | 0.875 | 0.431 [0.383, 0.490] | 0.26 [0.24, 0.29] | 0.78 | 22.9 (16.9) |
| HHEM-2.1-Open | 0.808 | 0.351 [0.314, 0.397] | 0.19 [0.18, 0.21] | 0.70 | 28.1 (22.8) |
| Lexical novelty baseline | — | 0.127 [0.118, 0.139] | 0.13 | 0.70 | 41.6 (36.2) |
| LettuceDetect-large † | 0.918 | 0.678 [0.630, 0.728] | 0.46 [0.42, 0.51] | 0.77 | 12.7 (6.8) |

Precision and recall use the threshold tuned on RAGTruth validation.

What this shows:

1. **Most flags are false alarms.** Even the best fair verifier is right on only about one
   flag in three. Across the 25 fair screening verifiers the median precision is 0.18 (range
   0.08–0.36): roughly four of every five flags are false.
2. **Small AUROC gaps become large at the real rate.** Bespoke and FactCG differ by 0.021
   AUROC but by 0.134 AUPRC. The ordering of verifiers is the same, but the cost of picking
   the second-best one is much larger than AUROC suggests.
3. **FaithBench is harder still.** At its 21.7% rate the best AUPRC is 0.399 (FactCG), against
   0.217 for random scores and 0.249 for the word-overlap baseline.

Caveat to state: AUPRC at a 7.7% rate depends on the few highest-scoring supported sentences.
The 400 + 400 screening sample often misses them, so its AUPRC reads higher than the
confirmatory one for the best verifiers (Bespoke 0.659 vs 0.565). Precision at the threshold
agrees (0.36 vs 0.35). Quote Table A5; use Table A5b only to compare verifiers.

### 2. Is the out-of-domain drop a threshold problem? (Table A6)

Balanced accuracy uses one threshold, tuned on RAGTruth validation. A threshold tuned inside
each set, by two-fold cross-fitting so that it is never scored on the sentences it was tuned
on, gains a median of **+0.000** (RAGTruth), **−0.007** (HaluEval, output labels), **+0.003**
(exact labels) and **+0.008** (FaithBench) balanced accuracy over the 25 fair verifiers.

So the drop out of domain comes from worse ranking, not from a threshold that failed to
travel. This supports keeping AUROC primary. There are a few exceptions, all on single
verifiers. On exact-label HaluEval, BART-large MNLI gains +0.144, and the P(Yes) Llama judge
gains +0.100 (0.663 → 0.763), which explains why its balanced accuracy fell while its AUROC
rose (Table A4).

### 3. Does the in-domain leaderboard transfer? (Table A7)

This compares the order of the 25 fair verifiers by AUROC on RAGTruth with their order on
each other set, using Kendall's τ (1 = same order, 0 = unrelated). The noise ceiling is the τ
expected between two independent samples of the same set, i.e. the most agreement possible at
these sample sizes.

| Set | τ with RAGTruth [95% CI] | Noise ceiling | RAGTruth's best (Bespoke) ranks | Top 5 shared |
| --- | --- | --- | --- | --- |
| HaluEval, output labels | 0.31 [0.15, 0.43] | 0.77 | 12th | 1 of 5 |
| HaluEval, exact labels | **0.40** [0.33, 0.52] | 0.83 | **7th** | 1 of 5 |
| FaithBench | 0.65 [0.60, 0.75] | 0.79 | 3rd | 3 of 5 |

What this shows: **the average transfers but the leaderboard does not.** With exact labels,
mean AUROC barely changes from RAGTruth to HaluEval (−0.006), yet the order of verifiers
reshuffles: τ is half the noise ceiling, and the model you would pick on RAGTruth ranks 7th.
FaithBench keeps the order better. The confirmatory run, with only 9 fair verifiers, points
the same way but is too small to stand alone (exact labels τ = 0.11, FaithBench 0.56).

**Suggested wording:** *"Balanced samples hide how a detector behaves in use. At RAGTruth's
natural rate of 7.7% unsupported sentences, the best verifier not trained on RAGTruth
(Bespoke-MiniCheck-7B) reaches an AUPRC of 0.565 [0.512, 0.621], and two of every three
sentences it flags are supported (precision 0.35). The drop in accuracy outside RAGTruth
is not a threshold effect: re-tuning the threshold inside each set changes balanced accuracy
by less than 0.01 for the median verifier. Instead, the ranking of verifiers changes. Their
order on RAGTruth agrees only weakly with their order on exact-label HaluEval (Kendall's
τ = 0.40, against 0.83 expected from sampling alone), and the best model on RAGTruth ranks
seventh there. Choosing a verifier on in-domain data is therefore not a safe way to choose
one for a new domain."*

## New: best-system exam and a length check (2026-11-29)

These results are not in the paper's tables. They come from `outputs/results/best_system.md`, and the
protocol is `configs/09_best.yaml`. It was frozen before any ensemble was tested on the exam sentences.

1. **Report a length-only baseline for exact-label HaluEval.** Sentence length alone reaches AUROC 0.877
   [0.851, 0.902] on the screening sample. That is above every verifier there (best: 0.854). On the QA
   items it reaches 0.968. Unsupported answers have a median of 10 words and supported ones 2 on the
   exam sentences. Labels from this set should not be used to train or tune a detector.
2. **The exact-label result (−0.006) is not contradicted, but do not call it length-controlled.** With
   length-matched pairs, the change from RAGTruth is −0.073 [−0.136, −0.016] if pairs may mix tasks
   (planned). It is +0.101 [+0.051, +0.147] if each pair comes from one task (post hoc). The sign
   depends on the pairing, so neither number supports a claim about a hidden drop.
3. **The FaithBench drop holds up.** It is −0.185 over all pairs and between −0.149 and −0.174 in the
   four length-matched versions. Every interval excludes 0.
4. **FaithBench intervals are too narrow.** The confirmatory sample has 1,364 sentences but only 74
   passages. With passages resampled, FactCG's lead over the word-overlap baseline is 0.081
   [0.030, 0.133] instead of [0.044, 0.118], and still excludes 0. Other FaithBench intervals and tests
   in the paper have the same problem and have not been recomputed. `source_id` in FaithBench is one
   summary, not one passage, so it must not be used to split the data.
5. **Best system on unseen sentences.** Its AUROC is 0.935 on RAGTruth, 0.812 on exact-label HaluEval
   and 0.725 on FaithBench.
   - On RAGTruth it beats all three planned comparators. LettuceDetect was trained on RAGTruth's train
     split, so do not call this result fair or zero-shot.
   - On FaithBench it beats Bespoke and the 9-verifier stack, but ties with LettuceDetect v2
     (+0.007, n.s.).
   - On HaluEval it is significantly worse than DeBERTa-base long NLI (−0.050).
6. **Table 6 conclusion.** On the exam's unseen sentences, a fair ensemble of 9 verifiers beats Bespoke on
   every set: +0.016 on RAGTruth, +0.031 on exact-label HaluEval and +0.066 on FaithBench, all
   significant. This uses fewer verifiers than Table 6, and no judge is in the pool.

## Section 6.2: limitations, now addressed

| Limitation in v1 | Status |
| --- | --- |
| "Differences of a few points … are within sampling noise; confidence intervals … should be added" | **Done.** 95% intervals are on every number. At 400 + 400 the median half-width of AUROC is ±0.030 (RAGTruth), ±0.037 (HaluEval), ±0.033 (exact labels) and ±0.040 (FaithBench). Comparisons with the best verifier use a paired bootstrap with Holm correction. Figure 4 shows the intervals |
| Rule labels "have not yet been verified against human judgement" | **In progress: 1 of 200 labelled.** The blind audit tool and the fixed sample of 200 sentences are ready, and the labelling is yours to do. The local Llama tagger over-labels ENTITY, so it is excluded |
| "Part of the cross-domain drop may therefore reflect label noise" | **Confirmed for HaluEval** (Figure 6): with exact labels, AUROC rises for 26 of 27 verifiers, by a median of 0.108. **Not the explanation for FaithBench**, whose labels are human |
| LLM-AggreFact not available | Still needs `hf auth login`. FaithBench has been added as the second human-labelled domain |
| Bespoke-MiniCheck-7B and an API judge not run | Bespoke (4-bit) and a local 8B judge (two scorings) were run. The bf16 Bespoke job on a Hugging Face GPU is ready and needs a login. A frontier API judge still needs a key; if one is added, score it by P(Yes) where the API returns log-probabilities |
| Sample size | **Done.** All verifiers at 400 + 400, and the 10 pre-specified verifiers on every unsupported RAGTruth test sentence (1,454 + 1,500), 1,000 + 1,000 exact-label HaluEval and every unsupported FaithBench sentence (664 + 700). The GPU jobs would add the complete test sets |

## Items outside the results (also highlighted)

- Author email: `youremail@chosun.kr` is a placeholder.
- "Available in the authors' repository" needs the repository URL.
- Check the bibliographic details of [11] (LettuceDetect) and [37] (page numbers).

## Which file replaces what

| In v1 | Revised file (in `paper/`) |
| --- | --- |
| Table 1 | `tables/table1_evaluation_sets.tex` |
| Table 2 | `tables/table2_verifiers.tex` |
| Table 3 | `tables/table3_detection.tex`: adds exact-label HaluEval, FaithBench, Bespoke and both Llama judges. Underlined values are tied with the best (Holm) |
| Table 4 | `tables/table4_recall_by_error_type.tex`: adds exact-label HaluEval and FaithBench |
| Figure 4 (BA bars) | `figures/figure4_auroc.pdf`: AUROC with 95% intervals on four sets. The balanced-accuracy version is `figure4b_balanced_accuracy.pdf` |
| Figure 5 | `figures/figure5_error_types.pdf` |
| New Figure 6 | `figures/figure6_halueval_label_noise.pdf`: each verifier's HaluEval AUROC with output-level and with exact labels |
| New Table 6, Figure 8 | `tables/table6_ensembles.tex`, `figures/figure8_ensembles.pdf`: combining verifiers |
| New Table 7 | `tables/table7_improvement.tex`: v1 headline numbers next to the revised ones |
| Appendix | `tableA1_native_types` (RAGTruth's own human labels), `tableA2_typed_vs_unresolved` (matched lexical novelty), `tableA3_size`, `tableA4_judge_protocol` (LLM judge scoring and fine-tuning), `figureA1_native_labels`, `figureA2_size` |
| New appendix: deployment | `tableA5_natural_prevalence` (precision and AUPRC at the natural rate, confirmatory run), `tableA5b_natural_prevalence_screening` (every verifier), `tableA6_threshold_transfer`, `tableA7_rank_transfer` |

The figures are drawn at their printed size: full width is 7 in, with 7.5–8 pt text. The PDF
files embed their fonts, so they stay sharp at any zoom.
