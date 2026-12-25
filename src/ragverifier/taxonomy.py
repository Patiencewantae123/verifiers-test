import json
import re
from collections import Counter
from collections.abc import Sequence
from functools import lru_cache
from itertools import combinations

from .llm import CachedChatClient
from .schema import ERROR_TYPES, UNRESOLVED
from .sentences import split_sentences_with_offsets

_NUMBER = re.compile(r"(?<![\w.])(?:[$€£]\s*)?\d[\d,]*(?:\.\d+)?%?(?!\w)")
_TIME = re.compile(r"\b(\d{1,2})(?::(\d{2}))?\s*([ap])\.?\s*m\b\.?", re.IGNORECASE)
_NUMBER_WORDS = {
    word: str(value)
    for value, word in enumerate(
        ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty"]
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
_CAPITALIZED = re.compile(r"\b[A-Z][A-Za-z0-9]+(?:[-'’][A-Za-z0-9]+)*")
_WORD = re.compile(r"[a-z0-9]+")
_CAMEL_CASE = re.compile(r"(?<=[a-z])(?=[A-Z])")
_SCOPE_TOKENS = 4  # words after a negation cue treated as what it negates
_TOKEN = re.compile(r"[a-z]{3,}")
_UNIT_SPLIT = re.compile(r"[;\n]|,\s*(?=\")")
_LEADING_MARKER = re.compile(r"^\s*(?:\(?\d{1,3}[.)]|[-*•])\s+")
# Text before a token that puts it at the start of a sentence or of a "Label: Value".
_SENTENCE_OPENING = re.compile(r"(?:^|:)[\s\"'“‘(\[*•-]*$")
_US_STATES = dict(
    pair.split(":") for pair in ["alabama:al", "alaska:ak", "arizona:az", "arkansas:ar", "california:ca", "colorado:co", "connecticut:ct", "delaware:de", "florida:fl", "georgia:ga", "hawaii:hi", "idaho:id", "illinois:il", "indiana:in", "iowa:ia", "kansas:ks", "kentucky:ky", "louisiana:la", "maine:me", "maryland:md", "massachusetts:ma", "michigan:mi", "minnesota:mn", "mississippi:ms", "missouri:mo", "montana:mt", "nebraska:ne", "nevada:nv", "ohio:oh", "oklahoma:ok", "oregon:or", "pennsylvania:pa", "tennessee:tn", "texas:tx", "utah:ut", "vermont:vt", "virginia:va", "washington:wa", "wisconsin:wi", "wyoming:wy"]
)

# Capitalised words that are function words or common sentence openers, not names.
_COMMON_CAPITALIZED = frozenset(["a", "about", "according", "additionally", "after", "afterwards", "again", "all", "also", "although", "am", "amid", "among", "an", "and", "another", "any", "anyway", "are", "as", "at", "based", "because", "before", "being", "besides", "both", "but", "by", "can", "consequently", "could", "currently", "despite", "did", "do", "does", "during", "each", "either", "especially", "even", "eventually", "every", "finally", "first", "firstly", "following", "for", "from", "further", "furthermore", "generally", "given", "had", "has", "have", "he", "hence", "her", "here", "hers", "him", "his", "how", "however", "i", "if", "in", "including", "indeed", "initially", "instead", "it", "its", "just", "lastly", "later", "let", "like", "likely", "many", "may", "meanwhile", "moreover", "most", "mostly", "much", "my", "no", "nonetheless", "nor", "not", "notably", "now", "of", "often", "ok", "on", "once", "one", "only", "or", "other", "otherwise", "our", "overall", "per", "perhaps", "please", "pm", "previously", "rather", "recently", "regarding", "second", "secondly", "she", "similarly", "since", "so", "some", "specifically", "still", "such", "summary", "that", "the", "their", "them", "then", "there", "therefore", "these", "they", "third", "this", "those", "though", "thus", "to", "today", "together", "too", "ultimately", "under", "unfortunately", "unlike", "until", "upon", "us", "usually", "was", "we", "were", "what", "whatever", "when", "where", "whereas", "whether", "which", "while", "who", "whom", "whose", "why", "will", "with", "within", "without", "would", "yes", "yet", "you", "your"])

# Function words ignored when aligning a claim with an evidence unit.
_FUNCTION_WORDS = frozenset(["the", "and", "for", "are", "was", "were", "has", "have", "had", "but", "not", "with", "this", "that", "these", "those", "from", "into", "about", "after", "before", "their", "there", "they", "them", "his", "her", "its", "our", "your", "you", "she", "him", "who", "whom", "which", "what", "when", "where", "why", "how", "all", "any", "can", "could", "did", "does", "doing", "done", "may", "might", "must", "shall", "should", "will", "would", "been", "being", "than", "then", "also", "just", "only", "very", "such", "some", "more", "most", "other", "over", "under", "nor", "none", "never", "neither", "cannot", "without", "fail", "failed", "fails"])


def _to_24_hour(match: re.Match[str]) -> str:
    hour = int(match.group(1)) % 12 + (12 if match.group(3).casefold() == "p" else 0)
    return f"{hour}:{match.group(2) or '0'}"


def _numbers(text: str, number_words: re.Pattern[str] = _NUMBER_WORD) -> set[str]:
    """Normalised quantities: '1,000' -> '1000', '$5' -> '5', 'three' -> '3', '9 PM' -> 21:0."""
    text = _TIME.sub(_to_24_hour, text)
    text = number_words.sub(lambda match: _NUMBER_WORDS[match.group(0).casefold()], text)
    numbers = set()
    for match in _NUMBER.finditer(text):
        value = re.sub(r"[$€£,%\s]", "", match.group(0))
        whole, dot, fraction = value.partition(".")
        numbers.add((whole.lstrip("0") or "0") + dot + fraction)  # "05" -> "5"
    return numbers


def _unseen_entities(sentence: str, context: str) -> set[str]:
    """Capitalised claim tokens whose words never occur in the context, in any case.

    A capitalised first word counts only when it starts a multi-word name ("Texas
    Governor"); alone it is usually an ordinary word ("Great movie.", "Use the ...").
    A word is also seen when the context has a word with the same first five letters,
    so inflections and demonyms ("Indian" for "India") do not count as new names.
    """
    # Split camelCase structured-data keys ("BusinessParking") into words.
    context_words = set(_WORD.findall(_CAMEL_CASE.sub(" ", context).casefold()))
    context_words |= set(_WORD.findall(context.casefold()))
    context_words |= {state for state, code in _US_STATES.items() if code in context_words}
    context_stems = {word[:5] for word in context_words if len(word) >= 5}
    matches = list(_CAPITALIZED.finditer(sentence))
    unseen: set[str] = set()
    for index, match in enumerate(matches):
        token = match.group(0)
        if token.casefold() in _COMMON_CAPITALIZED:
            continue
        if _SENTENCE_OPENING.search(sentence[:match.start()]):
            following = matches[index + 1] if index + 1 < len(matches) else None
            if following is None or sentence[match.end():following.start()].strip():
                continue
        parts = [part for part in _WORD.findall(token.casefold()) if len(part) > 1]
        if "".join(parts) in context_words:
            continue  # "Wi-Fi" for "WiFi"
        if any(
            part not in context_words
            and part.removesuffix("s") not in context_words  # "TVs" for "TV"
            and (len(part) < 5 or part[:5] not in context_stems)
            for part in parts
        ):
            unseen.add(token)
    return unseen


def _content_terms(text: str) -> frozenset[str]:
    return frozenset(
        token for token in _TOKEN.findall(text.casefold()) if token not in _FUNCTION_WORDS
    )


def _negated_terms(text: str) -> frozenset[str]:
    """Content terms within a few words after each negation cue: what is negated."""
    scoped: set[str] = set()
    for match in _NEGATION.finditer(text):
        following = text[match.end():].split()[:_SCOPE_TOKENS]
        scoped |= _content_terms(" ".join(following))
    return frozenset(scoped)


@lru_cache(maxsize=8192)
def _evidence_units(context: str) -> tuple[tuple[frozenset[str], frozenset[str] | None], ...]:
    """Context sentences/fields: (terms, negated terms or None when the unit is affirmative)."""
    units = []
    for sentence, _, _ in split_sentences_with_offsets(context):
        for unit in _UNIT_SPLIT.split(sentence):
            terms = _content_terms(unit)
            if terms:
                units.append((terms, _negated_terms(unit) if _NEGATION.search(unit) else None))
    return tuple(units)


def _negation_conflict(sentence: str, context: str) -> bool:
    """True when the closest evidence unit flips the claim's polarity on shared content.

    The negated words must themselves be shared, so "X, who is not running, said Y"
    does not conflict with a claim about Y.
    """
    terms = _content_terms(sentence)
    if len(terms) < 3:
        return False
    best_terms: frozenset[str] = frozenset()
    best_negated: frozenset[str] | None = None
    for unit_terms, negated in _evidence_units(context):
        if len(terms & unit_terms) > len(terms & best_terms):
            best_terms, best_negated = unit_terms, negated
    shared = len(terms & best_terms)
    if shared < 2 or shared / len(terms) < 0.5:
        return False
    claim_negated = bool(_NEGATION.search(sentence))
    if claim_negated and best_negated is None:
        return bool(_negated_terms(sentence) & best_terms)
    if not claim_negated and best_negated is not None:
        return bool(best_negated & terms)
    return False


def split_passages(context: str) -> tuple[str, ...]:
    """Fallback when the caller has no passage list: blank-line-separated blocks.

    Loaders should pass the passages themselves (`Example.passages`), because only they know
    where one retrieved passage ends and the next begins.
    """
    return tuple(block.strip() for block in re.split(r"\n\s*\n", context) if block.strip())


def best_passage_pair(sentence: str, passages: Sequence[str]) -> tuple[float, float, int]:
    """Coverage of the sentence's content words by its best passage and by its best pair.

    Every pair is compared, so the pair is the one with the greatest combined coverage, not
    the two passages that cover most on their own. The third value is the smaller of the
    numbers of words that each member of the pair adds to the other.
    """
    terms = _content_terms(sentence)
    if not terms or not passages:
        return 0.0, 0.0, 0
    covered = [terms & _content_terms(passage) for passage in passages]
    single = max(len(words) for words in covered) / len(terms)
    pairs = [
        (len(first | second), min(len(first - second), len(second - first)))
        for first, second in combinations(covered, 2)
    ]
    combined, added = max(pairs, default=(0, 0))
    return single, combined / len(terms), added


def _has_multi_passage_evidence(sentence: str, passages: Sequence[str]) -> bool:
    """True when the claim is a combination: no passage covers it, but two together do."""
    if len(passages) < 2 or len(_content_terms(sentence)) < 4:
        return False
    single, pair, added = best_passage_pair(sentence, passages)
    return single <= 0.6 and pair >= 0.8 and added >= 2


def rule_tag(sentence: str, context: str, passages: Sequence[str] | None = None) -> str | None:
    """Return the first matching rule, or None for LLM review.

    `passages` are the retrieved passages as separate strings, without the question.
    """
    claim = _LEADING_MARKER.sub("", sentence)  # "6. Bake ..." is not a claim about 6.
    if _numbers(claim, _CLAIM_NUMBER_WORD) - _numbers(context):
        return "NUMERIC"
    if _unseen_entities(claim, context):
        return "ENTITY"
    if _negation_conflict(claim, context):
        return "NEGATION"
    if _has_multi_passage_evidence(claim, split_passages(context) if passages is None else passages):
        return "MULTI_PASSAGE"
    return None


def tag_unsupported(
    sentence: str,
    context: str,
    llm: CachedChatClient | None = None,
    passages: Sequence[str] | None = None,
) -> tuple[str, str]:
    """Tag an unsupported sentence by rule, then by LLM.

    Without a configured LLM, rule-unresolved cases are labelled UNRESOLVED and
    reported as such rather than being silently folded into OTHER.
    """
    rule = rule_tag(sentence, context, passages)
    if rule:
        return rule, "rule"
    if llm is None:
        return UNRESOLVED, "none"
    answer, _ = llm.complete_json(
        "Classify the primary reason this sentence is unsupported by the supplied "
        "passages. Return JSON with an `error_type` field only. Permitted values: "
        + ", ".join(ERROR_TYPES)
        + ". NUMERIC: a number, quantity, date, time, percentage or amount is wrong "
        "or absent from the passages. ENTITY: a named person, organization, place, "
        "product or title is wrong or absent from the passages. NEGATION: the "
        "sentence reverses what the passages state (affirms what they deny or "
        "denies what they affirm). MULTI_PASSAGE: the sentence wrongly combines "
        "facts from different passages, none of which supports it alone; choose it "
        "only when the claim combines evidence from multiple passages. OTHER: any "
        "other reason, such as an added detail, a wrong relation or attribute, or "
        "speculation. Choose OTHER if no specific type applies.",
        json.dumps({"sentence": sentence, "passages": context}, ensure_ascii=False),
    )
    error_type = answer.get("error_type")
    if isinstance(error_type, str):  # tolerate "numeric" or " ENTITY"
        error_type = error_type.strip().upper()
    if error_type not in ERROR_TYPES:
        raise RuntimeError(f"LLM tagger returned invalid error type: {error_type!r}")
    return error_type, "llm"


def tag_counts(types: list[str]) -> dict[str, int]:
    return dict(Counter(types))
