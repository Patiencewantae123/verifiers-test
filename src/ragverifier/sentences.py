import re
from collections.abc import Iterable


_SENTENCE_END = re.compile(r"""(?<=[.!?])(?:["'’”)]*)\s+(?=(?:["'“‘(\[])?[A-Z0-9])""")


def split_sentences_with_offsets(text: str) -> list[tuple[str, int, int]]:
    """Split text at sentence boundaries and return exact character offsets."""
    sentences: list[tuple[str, int, int]] = []
    start = 0
    for boundary in _SENTENCE_END.finditer(text):
        end = boundary.start()
        while end > start and text[end - 1].isspace():
            end -= 1
        begin = start
        while begin < end and text[begin].isspace():
            begin += 1
        if begin < end:
            sentences.append((text[begin:end], begin, end))
        start = boundary.end()
    begin = start
    end = len(text)
    while begin < end and text[begin].isspace():
        begin += 1
    while end > begin and text[end - 1].isspace():
        end -= 1
    if begin < end:
        sentences.append((text[begin:end], begin, end))
    return sentences


def span_overlaps(start: int, end: int, spans: Iterable[tuple[int, int]]) -> bool:
    return any(start < span_end and end > span_start for span_start, span_end in spans)
