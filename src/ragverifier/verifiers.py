"""Local verifier models run with plain `transformers` (no research packages needed).

Each adapter reproduces its upstream inference code: the input text format, how the
context is chunked, and how chunk scores are combined.

- MiniCheck (RoBERTa / DeBERTa / Flan-T5): github.com/Liyan06/MiniCheck, minicheck/inference.py
- AlignScore, `nli_sp` mode: github.com/yuh-zha/AlignScore, src/alignscore/inference.py, model.py
- FactCG: github.com/derenlei/FactCG, factcg/inference.py and factcg/utils.py
- HHEM-2.1-Open: huggingface.co/vectara/hallucination_evaluation_model, modeling_hhem_v2.py
  (rebuilt here from its config and weights, so no remote code is executed)
- LettuceDetect: github.com/KRLabsOrg/LettuceDetect, detectors/transformer.py and prompts/
- Granite Guardian 3.2: its model card (groundedness risk; "Yes" means a risk was found)
- Prompted yes/no judges: the Bespoke-MiniCheck prompt from minicheck/utils.py
- Off-the-shelf NLI models: entailment probability, maximised over context chunks
  (the usual zero-shot NLI recipe for long premises)
- ALBERT-xlarge VitaminC: used as in SummaC (github.com/tingofurro/summac,
  summac/model_summac.py): (premise, hypothesis) pairs, P(SUPPORTS)
- CAS v1's NLI verifier (the author's CAS repository, python/services/nli_model_verifier.py):
  both directions averaged, scored on CAS's contradiction / neutral / entailment scale

Deliberate deviation: context sentences come from this project's splitter instead of
NLTK, which only moves chunk boundaries.

Every scorer returns an *unsupported* score in [0, 1]; higher means more likely hallucinated.
"""
from __future__ import annotations

import gc
import hashlib
import inspect
import math
import os
import re
import sqlite3
import time
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

from .schema import Example
from .sentences import split_sentences_with_offsets

# For repos that only ship pytorch_model.bin, transformers otherwise starts a background
# thread that fetches a bot-converted safetensors file from an unpinned PR revision.
os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")

LOCAL_KINDS = frozenset({
    "minicheck_encoder", "minicheck_t5", "factcg", "nli", "cas_nli", "alignscore", "hhem",
    "lettucedetect", "causal_judge",
})

_WORD_TOKEN = re.compile(r"\w+|[^\w\s]")  # NLTK-like word count (FactCG chunk budget)
_PASSAGE_MARKER = re.compile(r"(?im)^\s*passage\s+\d+\s*:\s*")

FACTCG_TEMPLATE = (
    "{text_a}\n\nChoose your answer: based on the paragraph above can we conclude that "
    "\"{text_b}\"?\n\nOPTIONS:\n- Yes\n- No\nI think the answer is "
)
HHEM_PROMPT = (
    "<pad> Determine if the hypothesis is true given the premise?\n\n"
    "Premise: {text1}\n\nHypothesis: {text2}"
)
LETTUCE_QA_PROMPT = (
    "Briefly answer the following question:\n{question}\nBear in mind that your response "
    "should be strictly based on the following {num_passages} passages:\n{context}\n"
    "In case the passages do not contain the necessary information to answer the question, "
    "please reply with: \"Unable to answer based on given passages.\"\noutput:"
)
LETTUCE_SUMMARY_PROMPT = "Summarize the following text:\n{text}\noutput:"
JUDGE_SYSTEM_PROMPT = (
    "Determine whether the provided claim is consistent with the corresponding document. "
    "Consistency in this context implies that all information presented in the claim is "
    "substantiated by the document. If not, it should be considered inconsistent. Please "
    "assess the claim's consistency with the document by responding with either \"Yes\" or \"No\"."
)
JUDGE_USER_PROMPT = "Document: {document}\nClaim: {claim}"


# --------------------------------------------------------------------------- chunking

def split_into_chunks(
    text: str, limit: int, count: Callable[[str], int], joiner: str = " "
) -> list[str]:
    """Pack whole sentences into chunks of at most `limit` units (tokens or words).

    A sentence longer than `limit` (e.g. a JSON record with no sentence breaks) is cut
    into equal word windows first, so no chunk silently loses its tail to truncation.
    """
    pieces: list[str] = []
    for sentence, _, _ in split_sentences_with_offsets(text):
        size = count(sentence)
        if size <= limit:
            pieces.append(sentence)
            continue
        words = sentence.split()
        step = max(1, math.ceil(len(words) / math.ceil(size / limit)))
        pieces += [" ".join(words[start:start + step]) for start in range(0, len(words), step)]
    chunks: list[str] = []
    current: list[str] = []
    used = 0
    for piece in pieces:
        size = count(piece)
        if current and used + size > limit:
            chunks.append(joiner.join(current))
            current, used = [], 0
        current.append(piece)
        used += size
    if current:
        chunks.append(joiner.join(current))
    return chunks or [""]


def alignscore_chunks(text: str) -> list[str]:
    """AlignScore's split: about 350 words per chunk, as equal runs of whole sentences."""
    sentences = [sentence for sentence, _, _ in split_sentences_with_offsets(text)] or [""]
    n_chunks = len(text.split()) // 350 + 1
    size = max(len(sentences) // n_chunks, 1)
    return [" ".join(sentences[start:start + size]) for start in range(0, len(sentences), size)]


def word_count(text: str) -> int:
    return len(text.split())


def word_token_count(text: str) -> int:
    return len(_WORD_TOKEN.findall(text))


def lettuce_prompt(context: str) -> str:
    """LettuceDetect's QA prompt when the context starts with a question, else its summary prompt."""
    parts = context.split("\n\n", 1)
    if parts[0].startswith("Question: ") and len(parts) == 2:
        question, body = parts[0][len("Question: "):], parts[1]
        passages = [p.strip() for p in _PASSAGE_MARKER.split(body) if p.strip()] or [body]
        block = "\n".join(f"passage {index + 1}: {text}" for index, text in enumerate(passages))
        return LETTUCE_QA_PROMPT.format(question=question, num_passages=len(passages), context=block)
    return LETTUCE_SUMMARY_PROMPT.format(text=f"passage 1: {context}")


# --------------------------------------------------------------------------- scorers

Encoding = dict[str, list[int]]


def device() -> str:
    """`RAG_DEVICE` if set (e.g. "cpu", "cuda:1"), otherwise CUDA when available."""
    import torch

    return os.environ.get("RAG_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")


def cache_only() -> bool:
    """`RAG_CACHE_ONLY=1`: build a run from cached scores (e.g. merged from GPU jobs); a
    missing score fails that verifier instead of being computed."""
    return os.environ.get("RAG_CACHE_ONLY", "") not in ("", "0")


def _pad(batch: Sequence[Encoding], pad_id: int) -> dict[str, Any]:
    import torch

    width = max(len(item["input_ids"]) for item in batch)
    return {
        key: torch.tensor([
            item[key] + [pad_id if key == "input_ids" else 0] * (width - len(item[key]))
            for item in batch
        ], device=device())
        for key in batch[0]
    }


def _keep(encoding: Any) -> Encoding:
    return {key: list(encoding[key]) for key in ("input_ids", "attention_mask", "token_type_ids")
            if key in encoding}


class _Scorer:
    """Score every (context chunk, sentence) input, then keep each sentence's best support."""

    max_batch = 8
    token_budget = 8192  # padded tokens per forward pass
    # `encode` returns its inputs in runs of this many per chunk, averaged into one support value
    # (CAS scores each chunk in both directions). With 1, a sentence's support is its best input.
    group_size = 1

    def __init__(self) -> None:
        self._chunk_cache: dict[str, list[str]] = {}

    def chunks(self, context: str) -> list[str]:
        if context not in self._chunk_cache:
            self._chunk_cache[context] = self.split(context)
        return self._chunk_cache[context]

    def split(self, context: str) -> list[str]:
        return [context]

    def modules(self) -> list[Any]:
        """The torch modules to place on the scoring device."""
        return [self.model]

    def place(self) -> None:
        for module in self.modules():
            module.to(device())

    def encode(self, context: str, sentence: str) -> list[Encoding]:
        raise NotImplementedError

    def forward(self, batch: Sequence[Encoding]) -> list[float]:
        """Support probability for each encoded input."""
        raise NotImplementedError

    def _batches(self, order: list[int], flat: list[tuple[int, Encoding]]) -> Iterator[list[int]]:
        batch: list[int] = []
        for position in order:
            width = len(flat[position][1]["input_ids"])
            if batch and (len(batch) >= self.max_batch or width * (len(batch) + 1) > self.token_budget):
                yield batch
                batch = []
            batch.append(position)
        if batch:
            yield batch

    def score(self, examples: Sequence[Example], progress: Callable[[int, int], None]) -> list[float]:
        import torch

        flat: list[tuple[int, Encoding]] = []
        units: list[int] = []  # which unit of evidence (a chunk) each input belongs to
        for index, example in enumerate(examples):
            for position, encoding in enumerate(self.encode(example.context, example.sentence)):
                flat.append((index, encoding))
                units.append(position // self.group_size)
        order = sorted(range(len(flat)), key=lambda position: len(flat[position][1]["input_ids"]))
        support: list[dict[int, list[float]]] = [{} for _ in examples]
        done = 0
        with torch.inference_mode():
            for batch in self._batches(order, flat):
                values = self.forward([flat[position][1] for position in batch])
                for position, value in zip(batch, values, strict=True):
                    support[flat[position][0]].setdefault(units[position], []).append(value)
                done += len(batch)
                progress(done, len(flat))
        # A unit's support is the mean of its inputs; a sentence keeps its best-supported unit.
        return [1.0 - max(sum(values) / len(values) for values in example.values()) for example in support]


def _remote_config(model: str, revision: str | None) -> Any:
    """Config of a `trust_remote_code` model, loaded with the model's own config class.

    InternLM2's 2024 config code (Bespoke-MiniCheck-7B) rejects the `rope_type` and
    `rope_theta` fields that transformers 5 adds to `rope_scaling`; the `type` and `factor`
    it checks are unchanged, so only that check is skipped.
    """
    from transformers import AutoConfig, PretrainedConfig
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    config_dict, _ = PretrainedConfig.get_config_dict(model, revision=revision)
    reference = (config_dict.get("auto_map") or {}).get("AutoConfig")
    if reference:
        config_class = get_class_from_dynamic_module(reference, model, revision=revision)
        if hasattr(config_class, "_rope_scaling_validation"):
            config_class._rope_scaling_validation = lambda self: None
    return AutoConfig.from_pretrained(model, revision=revision, trust_remote_code=True)


def _tokenizer(model: str, revision: str | None) -> Any:
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model, revision=revision, use_fast=True)


def support_index(label2id: dict[str, int | str], label: str) -> int:
    """Index of the 'evidence supports the claim' class, matched case-insensitively.

    Some configs store the indices as strings (VitaminC: {"SUPPORTS": "0", ...}).
    """
    labels = {name.lower(): int(index) for name, index in label2id.items()}
    if label.lower() not in labels:
        raise RuntimeError(f"Model has no {label!r} label; its labels are {sorted(label2id)}")
    return labels[label.lower()]


class SequenceClassifierScorer(_Scorer):
    """MiniCheck-RoBERTa/DeBERTa, FactCG and off-the-shelf NLI cross-encoders."""

    def __init__(self, settings: dict[str, Any]) -> None:
        super().__init__()
        from transformers import AutoModelForSequenceClassification

        self.kind = settings["kind"]
        self.max_length = int(settings["max_length"])
        self.chunk_size = int(settings["chunk_size"])
        if settings.get("tokenizer"):  # same vocabulary, prebuilt fast tokenizer from the base model
            self.tokenizer = _tokenizer(settings["tokenizer"], settings.get("tokenizer_revision"))
        else:
            self.tokenizer = _tokenizer(settings["model"], settings.get("revision"))
        extra = {} if self.kind == "nli" else {"num_labels": 2}
        self.model = AutoModelForSequenceClassification.from_pretrained(
            settings["model"], revision=settings.get("revision"), **extra
        ).eval()
        if self.kind == "nli":
            self.support_index = support_index(self.model.config.label2id,
                                               settings.get("support_label", "entailment"))
        else:
            self.support_index = 1
        # Models with segment embeddings (ALBERT) need token_type_ids to tell premise from
        # hypothesis, but some fast tokenizers omit them unless asked. RoBERTa (1 type) and
        # DeBERTa-v3 (0 types) have none, so their inputs are unchanged.
        self.pair_kwargs = (
            {"return_token_type_ids": True} if getattr(self.model.config, "type_vocab_size", 0) > 1 else {}
        )

    def _tokens(self, text: str) -> int:
        return len(self.tokenizer(text, add_special_tokens=False)["input_ids"])

    def split(self, context: str) -> list[str]:
        if self.kind == "factcg":
            return split_into_chunks(context, self.chunk_size, word_token_count, joiner="\n")
        return split_into_chunks(context, self.chunk_size, self._tokens)

    def encode(self, context: str, sentence: str) -> list[Encoding]:
        tokenizer = self.tokenizer
        if self.kind == "minicheck_encoder":
            texts = [chunk + tokenizer.eos_token + sentence for chunk in self.chunks(context)]
            return [_keep(tokenizer(text, max_length=self.max_length, truncation=True)) for text in texts]
        if self.kind == "factcg":
            return [
                _keep(tokenizer(FACTCG_TEMPLATE.format(text_a=chunk, text_b=sentence),
                                max_length=self.max_length, truncation=True))
                for chunk in self.chunks(context)
            ]
        return [  # NLI premise/hypothesis pair
            _keep(tokenizer(chunk, sentence, max_length=self.max_length, truncation="only_first",
                            **self.pair_kwargs))
            for chunk in self.chunks(context)
        ]

    def forward(self, batch: Sequence[Encoding]) -> list[float]:
        logits = self.model(**_pad(batch, self.tokenizer.pad_token_id)).logits
        return logits.softmax(dim=-1)[:, self.support_index].tolist()


class CasNliScorer(SequenceClassifierScorer):
    """The NLI verifier of CAS v1 (conflict-aware synthesis; the author's repository
    github.com/Patiencewantae123/CAS-pregeneration-verification-RAG-, file
    python/services/nli_model_verifier.py), used as a sentence verifier.

    CAS scores a pair of texts in both directions, (A, B) and (B, A), and averages each label's
    probability. Its RAGTruth check (evaluation/run_evaluation.py, run_hallucination) maps the
    relation to 1 (contradiction), 0.5 (neutral) or 0 (entailment). The unsupported score here is
    that value's expectation under the averaged probabilities, P(contradiction) + P(neutral) / 2,
    so it is continuous. Long evidence is chunked as for the other NLI models, and a sentence
    keeps its best-supported chunk; CAS itself compared whole passages, which were short.
    """

    group_size = 2  # each chunk in both directions

    def __init__(self, settings: dict[str, Any]) -> None:
        super().__init__({**settings, "kind": "nli"})  # the 3-way NLI head, unchanged
        self.kind = "cas_nli"
        labels = self.model.config.label2id
        self.entailment_index = support_index(labels, "entailment")
        self.neutral_index = support_index(labels, "neutral")

    def encode(self, context: str, sentence: str) -> list[Encoding]:
        inputs = []
        for chunk in self.chunks(context):
            inputs.append(_keep(self.tokenizer(chunk, sentence, max_length=self.max_length,
                                               truncation="only_first", **self.pair_kwargs)))
            inputs.append(_keep(self.tokenizer(sentence, chunk, max_length=self.max_length,
                                               truncation="only_second", **self.pair_kwargs)))
        return inputs

    def forward(self, batch: Sequence[Encoding]) -> list[float]:
        """Support = 1 - (P(contradiction) + P(neutral) / 2) = P(entailment) + P(neutral) / 2.
        It is linear in the probabilities, so averaging it over the two directions equals
        computing it from CAS's averaged probabilities."""
        probabilities = self.model(**_pad(batch, self.tokenizer.pad_token_id)).logits.softmax(dim=-1)
        support = probabilities[:, self.entailment_index] + probabilities[:, self.neutral_index] / 2
        return support.tolist()


class MiniCheckT5Scorer(_Scorer):
    """MiniCheck-Flan-T5: 'predict: ' + chunk </s> claim; P(token 209) vs P(token 3)."""

    def __init__(self, settings: dict[str, Any]) -> None:
        super().__init__()
        from transformers import AutoModelForSeq2SeqLM

        self.max_length = int(settings["max_length"])
        self.chunk_size = int(settings["chunk_size"])
        self.tokenizer = _tokenizer(settings["model"], settings.get("revision"))
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            settings["model"], revision=settings.get("revision")
        ).eval()

    def split(self, context: str) -> list[str]:
        return split_into_chunks(context, self.chunk_size, word_count)

    def encode(self, context: str, sentence: str) -> list[Encoding]:
        eos = self.tokenizer.eos_token
        return [
            _keep(self.tokenizer("predict: " + chunk + eos + sentence,
                                 max_length=self.max_length, truncation=True))
            for chunk in self.chunks(context)
        ]

    def forward(self, batch: Sequence[Encoding]) -> list[float]:
        import torch

        inputs = _pad(batch, self.tokenizer.pad_token_id)
        decoder_input_ids = torch.zeros((len(batch), 1), dtype=torch.long, device=device())
        logits = self.model(**inputs, decoder_input_ids=decoder_input_ids).logits[:, 0, :]
        return logits[:, [3, 209]].softmax(dim=-1)[:, 1].tolist()


class AlignScoreScorer(_Scorer):
    """AlignScore (nli_sp): RoBERTa pooler -> 3-way head, P(aligned), max over chunks."""

    def __init__(self, settings: dict[str, Any]) -> None:
        super().__init__()
        import torch
        from huggingface_hub import hf_hub_download
        from transformers import AutoConfig, RobertaModel

        backbone, backbone_revision = settings["backbone"], settings.get("backbone_revision")
        self.max_length = int(settings["max_length"])
        self.tokenizer = _tokenizer(backbone, backbone_revision)
        config = AutoConfig.from_pretrained(backbone, revision=backbone_revision)
        self.base = RobertaModel(config, add_pooling_layer=True).eval()
        self.head = torch.nn.Linear(config.hidden_size, 3).eval()
        path = hf_hub_download(settings["model"], settings["checkpoint"], revision=settings.get("revision"))
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)["state_dict"]
        base_state = {key[len("base_model."):]: value for key, value in state.items()
                      if key.startswith("base_model.")}
        missing, _ = self.base.load_state_dict(base_state, strict=False)
        if missing:
            raise RuntimeError(f"AlignScore checkpoint is missing backbone weights: {missing[:5]}")
        self.head.load_state_dict({"weight": state["tri_layer.weight"], "bias": state["tri_layer.bias"]})
        del state

    def modules(self) -> list[Any]:
        return [self.base, self.head]

    def split(self, context: str) -> list[str]:
        return alignscore_chunks(context)

    def encode(self, context: str, sentence: str) -> list[Encoding]:
        return [
            _keep(self.tokenizer(chunk, sentence, max_length=self.max_length, truncation="only_first"))
            for chunk in self.chunks(context)
        ]

    def forward(self, batch: Sequence[Encoding]) -> list[float]:
        pooled = self.base(**_pad(batch, self.tokenizer.pad_token_id)).pooler_output
        return self.head(pooled).softmax(dim=-1)[:, 0].tolist()


class HHEMScorer(_Scorer):
    """HHEM-2.1-Open: flan-t5-base token classifier, P(consistent) at the first position."""

    def __init__(self, settings: dict[str, Any]) -> None:
        super().__init__()
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file
        from transformers import AutoConfig, T5ForTokenClassification

        foundation, foundation_revision = settings["foundation"], settings.get("foundation_revision")
        self.tokenizer = _tokenizer(foundation, foundation_revision)
        config = AutoConfig.from_pretrained(foundation, revision=foundation_revision, num_labels=2)
        self.model = T5ForTokenClassification(config)
        weights = load_file(hf_hub_download(settings["model"], "model.safetensors",
                                            revision=settings.get("revision")))
        state = {key[len("t5."):]: value for key, value in weights.items() if key.startswith("t5.")}
        missing, unexpected = self.model.load_state_dict(state, strict=False)
        missing = [key for key in missing if "embed_tokens" not in key]  # tied to `shared`
        if missing or unexpected:
            raise RuntimeError(f"HHEM weights did not match: missing={missing[:5]} unexpected={unexpected[:5]}")
        self.model.eval()

    def encode(self, context: str, sentence: str) -> list[Encoding]:
        return [_keep(self.tokenizer(HHEM_PROMPT.format(text1=context, text2=sentence)))]

    def forward(self, batch: Sequence[Encoding]) -> list[float]:
        logits = self.model(**_pad(batch, self.tokenizer.pad_token_id)).logits[:, 0, :]
        return logits.softmax(dim=-1)[:, 1].tolist()


class LettuceDetectScorer(_Scorer):
    """LettuceDetect token classifier; a sentence's support is 1 - its most hallucinated token."""

    max_batch = 4
    token_budget = 16384

    def __init__(self, settings: dict[str, Any]) -> None:
        super().__init__()
        from transformers import AutoModelForTokenClassification

        self.max_length = int(settings["max_length"])
        self.tokenizer = _tokenizer(settings["model"], settings.get("revision"))
        self.model = AutoModelForTokenClassification.from_pretrained(
            settings["model"], revision=settings.get("revision")
        ).eval()

    def encode(self, context: str, sentence: str) -> list[Encoding]:
        encoding = self.tokenizer(lettuce_prompt(context), sentence,
                                  max_length=self.max_length, truncation="only_first")
        kept = {key: list(encoding[key]) for key in ("input_ids", "attention_mask")}
        kept["answer_mask"] = [1 if sequence == 1 else 0 for sequence in encoding.sequence_ids()]
        return [kept]

    def forward(self, batch: Sequence[Encoding]) -> list[float]:
        inputs = _pad(batch, self.tokenizer.pad_token_id)
        answer_mask = inputs.pop("answer_mask").bool()
        hallucinated = self.model(**inputs).logits.softmax(dim=-1)[..., 1]
        worst = hallucinated.masked_fill(~answer_mask, 0.0).max(dim=1).values
        return (1.0 - worst).tolist()


class CausalJudgeScorer(_Scorer):
    """Small generative judges: compare next-token P("Yes") and P("No") after the prompt."""

    max_batch = 1  # one prompt per pass; only the last position's logits are needed

    def __init__(self, settings: dict[str, Any]) -> None:
        super().__init__()
        import torch
        from transformers import AutoModelForCausalLM

        self.style = settings["style"]
        self.tokenizer = _tokenizer(settings["model"], settings.get("revision"))
        remote = bool(settings.get("trust_remote_code", False))
        extra = {"config": _remote_config(settings["model"], settings.get("revision"))} if remote else {}
        self.model = AutoModelForCausalLM.from_pretrained(
            settings["model"], revision=settings.get("revision"),
            dtype=getattr(torch, settings.get("dtype", "float32")),
            trust_remote_code=remote, **extra,
        ).eval()
        # Older remote model code (InternLM2) has no `logits_to_keep`; it then returns every
        # position's logits, of which only the last is used, and skips building a KV cache.
        self._call = ({"logits_to_keep": 1} if "logits_to_keep" in inspect.signature(self.model.forward).parameters
                      else {"use_cache": False})
        ids = {word: self.tokenizer.encode(word, add_special_tokens=False) for word in ("Yes", "No")}
        if any(len(tokens) != 1 for tokens in ids.values()):
            raise RuntimeError(f"'Yes'/'No' are not single tokens for {settings['model']}: {ids}")
        self.yes, self.no = ids["Yes"][0], ids["No"][0]

    def encode(self, context: str, sentence: str) -> list[Encoding]:
        if self.style == "granite_guardian":
            messages = [{"role": "context", "content": context}, {"role": "assistant", "content": sentence}]
            text = self.tokenizer.apply_chat_template(
                messages, guardian_config={"risk_name": "groundedness"},
                add_generation_prompt=True, tokenize=False,
            )
        else:
            messages = [
                {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                {"role": "user", "content": JUDGE_USER_PROMPT.format(document=context, claim=sentence)},
            ]
            text = self.tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=False, enable_thinking=False,
            )
        return [_keep(self.tokenizer(text, add_special_tokens=False))]

    def forward(self, batch: Sequence[Encoding]) -> list[float]:
        inputs = _pad(batch, self.tokenizer.pad_token_id or 0)
        logits = self.model(**inputs, **self._call).logits[:, -1, :]
        pair = logits[:, [self.yes, self.no]].float().softmax(dim=-1)
        # Granite Guardian answers "is there a risk?"; the yes/no judge answers "is it consistent?".
        support = pair[:, 1] if self.style == "granite_guardian" else pair[:, 0]
        return support.tolist()


_FACTORIES: dict[str, Callable[[dict[str, Any]], _Scorer]] = {
    "minicheck_encoder": SequenceClassifierScorer,
    "factcg": SequenceClassifierScorer,
    "nli": SequenceClassifierScorer,
    "cas_nli": CasNliScorer,
    "minicheck_t5": MiniCheckT5Scorer,
    "alignscore": AlignScoreScorer,
    "hhem": HHEMScorer,
    "lettucedetect": LettuceDetectScorer,
    "causal_judge": CausalJudgeScorer,
}


# --------------------------------------------------------------------------- cache + entry point

class ScoreCache:
    """Scores keyed by verifier identity and (context, sentence); makes long runs resumable."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path)
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS scores (verifier TEXT, item TEXT, score REAL, "
            "PRIMARY KEY (verifier, item))"
        )
        # Measured speed per verifier and evaluation set, so fully cached reruns still report it.
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS speeds (verifier TEXT, label TEXT, sentences_per_second REAL, "
            "sentences INTEGER, PRIMARY KEY (verifier, label))"
        )

    @staticmethod
    def item_key(example: Example) -> str:
        return hashlib.sha1(f"{example.context}\x00{example.sentence}".encode("utf-8")).hexdigest()

    def get(self, verifier: str, keys: Sequence[str]) -> dict[str, float]:
        found: dict[str, float] = {}
        unique = list(dict.fromkeys(keys))
        for start in range(0, len(unique), 500):
            part = unique[start:start + 500]
            rows = self._db.execute(
                f"SELECT item, score FROM scores WHERE verifier = ? AND item IN ({','.join('?' * len(part))})",
                [verifier, *part],
            )
            found.update(dict(rows.fetchall()))
        return found

    def put(self, verifier: str, scores: dict[str, float]) -> None:
        self._db.executemany(
            "INSERT OR REPLACE INTO scores VALUES (?, ?, ?)",
            [(verifier, key, value) for key, value in scores.items()],
        )
        self._db.commit()

    def get_speed(self, verifier: str, label: str) -> tuple[float, int] | None:
        row = self._db.execute(
            "SELECT sentences_per_second, sentences FROM speeds WHERE verifier = ? AND label = ?",
            (verifier, label),
        ).fetchone()
        return (float(row[0]), int(row[1])) if row else None

    def put_speed(self, verifier: str, label: str, sentences_per_second: float, sentences: int) -> None:
        """Keep the measurement taken over the most sentences (a short resume is noisier)."""
        stored = self.get_speed(verifier, label)
        if stored is None or sentences >= stored[1]:
            self._db.execute("INSERT OR REPLACE INTO speeds VALUES (?, ?, ?, ?)",
                             (verifier, label, sentences_per_second, sentences))
            self._db.commit()


def cache_identity(settings: dict[str, Any]) -> str:
    """Changing the model, revision or input settings invalidates cached scores."""
    fields = ("kind", "model", "revision", "checkpoint", "style", "max_length", "chunk_size", "dtype")
    # Optional fields are appended only when set, so other verifiers' identities (and cached
    # scores) are unchanged.
    optional = ("support_label", "tokenizer", "tokenizer_revision", "prompt_suffix", "top_logprobs")
    return "|".join([
        *(str(settings.get(field, "")) for field in fields),
        *(f"{field}={settings[field]}" for field in optional if settings.get(field)),
    ])


_LOADED: dict[str, _Scorer] = {}


def release(name: str) -> None:
    if _LOADED.pop(name, None) is not None:
        gc.collect()
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def score_local(
    name: str,
    settings: dict[str, Any],
    examples: Sequence[Example],
    cache: ScoreCache,
    label: str = "",
) -> tuple[list[float], dict[str, Any]]:
    """Unsupported scores for `examples`, computing only those missing from the cache."""
    identity = cache_identity(settings)
    keys = [ScoreCache.item_key(example) for example in examples]
    cached = cache.get(identity, keys)
    todo = {key: example for key, example in zip(keys, examples, strict=True) if key not in cached}
    started = time.perf_counter()
    if todo and cache_only():
        raise RuntimeError(f"{len(todo):,} of {len(keys):,} {label} scores are not in the cache "
                           "(RAG_CACHE_ONLY is set, so nothing is computed here)")
    if todo:
        if name not in _LOADED:
            print(f"  [{name}] loading {settings['model']} on {device()}", flush=True)
            _LOADED[name] = _FACTORIES[settings["kind"]](settings)
            _LOADED[name].place()
        scorer = _LOADED[name]
        last = [time.perf_counter()]

        def progress(done: int, total: int) -> None:
            now = time.perf_counter()
            if now - last[0] >= 30 or done == total:
                rate = done / max(now - started, 1e-9)
                print(f"  [{name}] {label} {done:,}/{total:,} model inputs, {rate:.1f}/s, "
                      f"~{(total - done) / max(rate, 1e-9) / 60:.0f} min left", flush=True)
                last[0] = now

        batch = list(todo.values())
        fresh = dict(zip(todo, scorer.score(batch, progress), strict=True))
        cache.put(identity, fresh)
        cached.update(fresh)
    elapsed = time.perf_counter() - started
    if todo and elapsed:
        cache.put_speed(identity, label, len(todo) / elapsed, len(todo))
    speed = cache.get_speed(identity, label)
    return [cached[key] for key in keys], {
        "computed_sentences": len(todo),
        "elapsed_seconds": elapsed,
        "sentences_per_second": speed[0] if speed else None,
    }
