import re
from collections import Counter

from .llm import CachedChatClient
from .schema import ERROR_TYPES

_NUMBER = re.compile(r"(?<!\w)(?:[$€£]\s*)?\d[\d,]*(?:\.\d+)?%?(?!\w)")
_NEGATION = re.compile(
    r"\b(?:not|no|never|neither|nor|cannot|can't|didn't|doesn't|isn't|wasn't|without|fail(?:ed)?)\b",
    re.IGNORECASE,
)
_CAPITALIZED = re.compile(r"\b(?:[A-Z][a-z]+|[A-Z]{2,})(?:[-'][A-Za-z]+)?\b")
_COMMON_CAPITALIZED = {
    "A", "An", "And", "As", "At", "But", "For", "From", "He", "Her", "I",
    "In", "It", "Its", "Of", "On", "Or", "She", "The", "They", "This", "To",
    "We", "What", "When", "Where", "Who", "Why", "You",
}
_TOKEN = re.compile(r"[a-z]{3,}")
_PASSAGE = re.compile(r"(?im)(?:^|\n)\s*passage\s*\d+\s*:")


def _entity_tokens(text: str) -> set[str]:
    return {
        match.group(0).casefold()
        for match in _CAPITALIZED.finditer(text)
        if match.group(0) not in _COMMON_CAPITALIZED
    }


def _has_multi_passage_evidence(sentence: str, context: str) -> bool:
    boundaries = list(_PASSAGE.finditer(context))
    if len(boundaries) < 2:
        return False
    passages: list[str] = []
    for index, boundary in enumerate(boundaries):
        end = boundaries[index + 1].start() if index + 1 < len(boundaries) else len(context)
        passages.append(context[boundary.end():end])
    terms = set(_TOKEN.findall(sentence.casefold()))
    if len(terms) < 4:
        return False
    coverage = [len(terms & set(_TOKEN.findall(passage.casefold()))) for passage in passages]
    contributing = sum(count >= 2 for count in coverage)
    total_coverage = len(terms & set(_TOKEN.findall(context.casefold())))
    return contributing >= 2 and total_coverage / len(terms) >= 0.45


def rule_tag(sentence: str, context: str) -> str | None:
    """Return a high-precision rule classification, or None for LLM review."""
    sentence_numbers = set(_NUMBER.findall(sentence))
    context_numbers = set(_NUMBER.findall(context))
    if sentence_numbers and not sentence_numbers.issubset(context_numbers):
        return "NUMERIC"

    sentence_entities = _entity_tokens(sentence)
    context_entities = _entity_tokens(context)
    if sentence_entities - context_entities:
        return "ENTITY"

    if bool(_NEGATION.search(sentence)) != bool(_NEGATION.search(context)):
        return "NEGATION"

    if _has_multi_passage_evidence(sentence, context):
        return "MULTI_PASSAGE"
    return None


def tag_unsupported(
    sentence: str,
    context: str,
    llm: CachedChatClient | None = None,
) -> tuple[str, str]:
    rule = rule_tag(sentence, context)
    if rule:
        return rule, "rule"
    if llm is None:
        raise RuntimeError(
            "The unsupported sentence is unresolved by rules; configure an LLM tagger "
            "instead of silently assigning OTHER."
        )
    answer, _ = llm.complete_json(
        "Classify the primary reason this sentence is unsupported by the supplied "
        "passages. Return JSON with an `error_type` field only. Permitted values: "
        + ", ".join(ERROR_TYPES)
        + ". Choose OTHER if no specific type applies; choose MULTI_PASSAGE only "
        "when the claim combines evidence from multiple passages.",
        json.dumps({"sentence": sentence, "passages": context}, ensure_ascii=False),
    )
    error_type = answer.get("error_type")
    if error_type not in ERROR_TYPES:
        raise RuntimeError(f"LLM tagger returned invalid error type: {error_type!r}")
    return error_type, "llm"


def tag_counts(types: list[str]) -> dict[str, int]:
    return dict(Counter(types))
