import json
import re
from collections import Counter
from functools import lru_cache

from .llm import CachedChatClient
from .schema import ERROR_TYPES, UNRESOLVED
from .sentences import split_sentences_with_offsets

_NUMBER = re.compile(r"(?<![\w.])(?:[$€£]\s*)?\d[\d,]*(?:\.\d+)?%?(?!\w)")
_NUMBER_WORDS = {
    word: str(value)
    for value, word in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve thirteen "
        "fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()
    )
}
_NUMBER_WORD = re.compile(r"\b(?:" + "|".join(_NUMBER_WORDS) + r")\b", re.IGNORECASE)
# In claims, "one"/"zero" are usually pronouns or idioms ("one of them"), not quantities.
_CLAIM_NUMBER_WORD = re.compile(
    r"\b(?:" + "|".join(w for w in _NUMBER_WORDS if w not in {"zero", "one"}) + r")\b",
    re.IGNORECASE,
)
_NEGATION = re.compile(
    r"\b(?:not|no|never|neither|nor|none|nobody|nothing|cannot|can't|couldn't|didn't|"
    r"doesn't|don't|hasn't|haven't|hadn't|isn't|aren't|wasn't|weren't|won't|wouldn't|"
    r"shouldn't|without|fail(?:ed|s)?)\b",
    re.IGNORECASE,
)
_CAPITALIZED = re.compile(r"\b[A-Z][A-Za-z]+(?:[-'’][A-Za-z]+)*")
_WORD = re.compile(r"[a-z0-9]+")
_TOKEN = re.compile(r"[a-z]{3,}")
_PASSAGE = re.compile(r"(?im)(?:^|\n)\s*passage\s*\d+\s*:")
_UNIT_SPLIT = re.compile(r"[;\n]|,\s*(?=\")")
_LEADING_MARKER = re.compile(r"^\s*(?:\(?\d{1,3}[.)]|[-*•])\s+")
_SENTENCE_OPENING = re.compile(r"^[\s\"'“‘(\[]*$")

# Capitalised words that are function words or common sentence openers, not names.
_COMMON_CAPITALIZED = frozenset("""
a about according additionally after afterwards again all also although among an and
another any anyway are as at based because before being besides both but by can
consequently could currently despite did do does during each either especially even
eventually every finally first firstly following for from further furthermore
generally given had has have he hence her here hers him his how however i if in
including indeed initially instead it its just lastly later let like likely many may
meanwhile moreover most mostly much my no nonetheless nor not notably now of often on
once one only or other otherwise our overall per perhaps please previously rather
recently regarding second secondly she similarly since so some specifically still such
summary that the their them then there therefore these they third this those though
thus to today together too ultimately under unfortunately unlike until upon us
usually was we were what whatever when where whereas whether which while who whom whose
why will with within without would yes yet you your
""".split())

# Function words ignored when aligning a claim with an evidence unit.
_FUNCTION_WORDS = frozenset("""
the and for are was were has have had but not with this that these those from into
about after before their there they them his her its our your you she him who whom
which what when where why how all any can could did does doing done may might must
shall should will would been being than then also just only very such some more most
other over under nor none never neither cannot without fail failed fails
""".split())


def _numbers(text: str, number_words: re.Pattern[str] = _NUMBER_WORD) -> set[str]:
    """Normalised quantities: '1,000' -> '1000', '$5' -> '5', 'three' -> '3'."""
    text = number_words.sub(lambda match: _NUMBER_WORDS[match.group(0).casefold()], text)
    return {
        re.sub(r"[$€£,%\s]", "", match.group(0))
        for match in _NUMBER.finditer(text)
    }


def _unseen_entities(sentence: str, context: str) -> set[str]:
    """Capitalised claim tokens whose words never occur in the context, in any case.

    A capitalised first word counts only when it starts a multi-word name ("Texas
    Governor"); alone it is usually an ordinary word ("Great movie.", "Use the ...").
    A word is also seen when the context has a word with the same first five letters,
    so inflections and demonyms ("Indian" for "India") do not count as new names.
    """
    context_words = set(_WORD.findall(context.casefold()))
    context_stems = {word[:5] for word in context_words if len(word) >= 5}
    matches = list(_CAPITALIZED.finditer(sentence))
    unseen: set[str] = set()
    for index, match in enumerate(matches):
        token = match.group(0)
        if token.casefold() in _COMMON_CAPITALIZED:
            continue
        if _SENTENCE_OPENING.match(sentence[:match.start()]):
            following = matches[index + 1] if index + 1 < len(matches) else None
            if following is None or sentence[match.end():following.start()].strip():
                continue
        parts = [part for part in _WORD.findall(token.casefold()) if len(part) > 1]
        if any(
            part not in context_words and (len(part) < 5 or part[:5] not in context_stems)
            for part in parts
        ):
            unseen.add(token)
    return unseen


def _content_terms(text: str) -> frozenset[str]:
    return frozenset(
        token for token in _TOKEN.findall(text.casefold()) if token not in _FUNCTION_WORDS
    )


@lru_cache(maxsize=8192)
def _evidence_units(context: str) -> tuple[tuple[frozenset[str], bool], ...]:
    """Context sentences (and structured-data fields) with their terms and polarity."""
    units = []
    for sentence, _, _ in split_sentences_with_offsets(context):
        for unit in _UNIT_SPLIT.split(sentence):
            terms = _content_terms(unit)
            if terms:
                units.append((terms, bool(_NEGATION.search(unit))))
    return tuple(units)


def _negation_conflict(sentence: str, context: str) -> bool:
    """True when the closest evidence unit has the opposite polarity to the claim."""
    terms = _content_terms(sentence)
    if len(terms) < 3:
        return False
    best_terms: frozenset[str] = frozenset()
    best_negated = False
    for unit_terms, negated in _evidence_units(context):
        if len(terms & unit_terms) > len(terms & best_terms):
            best_terms, best_negated = unit_terms, negated
    shared = len(terms & best_terms)
    if shared < 2 or shared / len(terms) < 0.5:
        return False
    return bool(_NEGATION.search(sentence)) != best_negated


def _has_multi_passage_evidence(sentence: str, context: str) -> bool:
    """True when the claim is a combination: no passage covers it, but two together do."""
    boundaries = list(_PASSAGE.finditer(context))
    if len(boundaries) < 2:
        return False
    terms = _content_terms(sentence)
    if len(terms) < 4:
        return False
    covered: list[frozenset[str]] = []
    for index, boundary in enumerate(boundaries):
        end = boundaries[index + 1].start() if index + 1 < len(boundaries) else len(context)
        covered.append(terms & _content_terms(context[boundary.end():end]))
    covered.sort(key=len, reverse=True)
    best = covered[0]
    pair = best | covered[1]
    return (
        len(best) / len(terms) <= 0.5
        and len(pair) / len(terms) >= 0.7
        and len(covered[1] - best) >= 2
    )


def rule_tag(sentence: str, context: str) -> str | None:
    """Return a high-precision rule classification, or None for LLM review."""
    claim = _LEADING_MARKER.sub("", sentence)  # "6. Bake ..." is not a claim about 6.
    if _numbers(claim, _CLAIM_NUMBER_WORD) - _numbers(context):
        return "NUMERIC"
    if _unseen_entities(claim, context):
        return "ENTITY"
    if _negation_conflict(claim, context):
        return "NEGATION"
    if _has_multi_passage_evidence(claim, context):
        return "MULTI_PASSAGE"
    return None


def tag_unsupported(
    sentence: str,
    context: str,
    llm: CachedChatClient | None = None,
) -> tuple[str, str]:
    """Tag an unsupported sentence by rule, then by LLM.

    Without a configured LLM, rule-unresolved cases are labelled UNRESOLVED and
    reported as such rather than being silently folded into OTHER.
    """
    rule = rule_tag(sentence, context)
    if rule:
        return rule, "rule"
    if llm is None:
        return UNRESOLVED, "none"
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
