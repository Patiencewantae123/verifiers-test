# Stage 1 run time

Screening run `results/01_diagnose_20261117T160128Z`, confirmatory run `results/01_diagnose_20261116T094503Z`. Written by `scripts/07_runtime.py`.

Speeds are sentences per second on the CPU, measured on the sentences each model actually computed (answers read back from the score cache are excluded). CPU time is the time to score that many sentences from an empty cache: sentences ÷ speed, summed over the sets. "Complete sets" is every sentence of RAGTruth val. (11,655), RAGTruth test (18,919), HaluEval (output labels) (4,000), HaluEval (exact labels) (26,098), FaithBench (3,057); output-level HaluEval is capped at 2,000 per class, as in the GPU jobs.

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

Per set, median over verifiers (sentences/s): RAGTruth val. 0.90; RAGTruth test 0.91; HaluEval (output labels) 1.05; HaluEval (exact labels) 5.73; FaithBench 1.25.
RAGTruth validation speed was not recorded for LLM judge (Llama-3.1-8B, local); its RAGTruth test speed is used instead.
