import re
from collections.abc import Iterable

# Terminal punctuation plus any closing quotes/brackets, followed by whitespace and
# an optional opening quote/bracket before an uppercase letter or digit.
_SENTENCE_END = re.compile(r"""[.!?]["'’”)\]]*(?=\s+["'“‘(\[]?[A-Z0-9])""")
_LINE_BREAK = re.compile(r"\n")
_LAST_TOKEN = re.compile(r"\S+$")
_INITIALS = re.compile(r"(?:[A-Za-z]\.)+")
_LIST_MARKER = re.compile(r"\(?(?:\d{1,3}|[A-Za-z])[.)]")

# Abbreviations that are followed by a period but almost never end a sentence.
_ABBREVIATIONS = frozenset({
    "adm", "al", "approx", "assn", "bros", "capt", "cf", "cmdr", "co", "col", "corp",
    "dept", "dr", "est", "ft", "gen", "gov", "hon", "inc", "jr", "llc", "ltd", "lt",
    "messrs", "mr", "mrs", "ms", "mt", "prof", "rep", "rev", "sen", "sgt", "sr", "st",
    "univ", "vs",
})
# Abbreviations that only skip a boundary when a number follows ("No. 5", "Jan. 12").
_NUMERIC_ABBREVIATIONS = frozenset({
    "art", "ch", "fig", "no", "nos", "p", "pp", "sec", "vol",
    "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
})


def _is_false_boundary(text: str, segment_start: int, cut: int) -> bool:
    """True when the punctuation before `cut` does not end a sentence."""
    segment = text[segment_start:cut].strip()
    if _LIST_MARKER.fullmatch(segment):
        return True  # "2." on its own is a list marker; keep it with its item.
    token_match = _LAST_TOKEN.search(text, segment_start, cut)
    if token_match is None:
        return False
    if _LIST_MARKER.fullmatch(token_match.group(0)):
        before = text[segment_start:token_match.start()].rstrip()
        if before.endswith(":"):
            return True  # "Options are: 1. Fast service." keeps "1." with its item.
    token = token_match.group(0).rstrip("\"'’”)]")
    if not token.endswith("."):
        return False
    if _INITIALS.fullmatch(token):
        return True  # "U.S.", "J.", "e.g."
    word = token[:-1].lstrip("\"'“‘([").casefold()
    if word in _ABBREVIATIONS:
        return True
    following = text[cut:].lstrip()
    return word in _NUMERIC_ABBREVIATIONS and following[:1].isdigit()


def split_sentences_with_offsets(text: str) -> list[tuple[str, int, int]]:
    """Split text at sentence boundaries and return exact character offsets.

    Line breaks always separate sentences. Punctuation boundaries are ignored after
    common abbreviations, initials, and bare list markers such as ``2.``.
    """
    candidates = sorted(
        {match.start() for match in _LINE_BREAK.finditer(text)}
        | {match.end() for match in _SENTENCE_END.finditer(text)}
    )
    sentences: list[tuple[str, int, int]] = []
    start = 0
    for cut in [*candidates, len(text)]:
        if cut < len(text) and text[cut] != "\n" and _is_false_boundary(text, start, cut):
            continue
        begin, end = start, cut
        while begin < end and text[begin].isspace():
            begin += 1
        while end > begin and text[end - 1].isspace():
            end -= 1
        if begin < end:
            sentences.append((text[begin:end], begin, end))
        start = cut
    return sentences


def span_overlaps(start: int, end: int, spans: Iterable[tuple[int, int]]) -> bool:
    return any(start < span_end and end > span_start for span_start, span_end in spans)
