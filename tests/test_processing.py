from ragverifier.sentences import span_overlaps, split_sentences_with_offsets
from ragverifier.taxonomy import rule_tag


def test_sentence_split_preserves_text_and_offsets() -> None:
    text = "First sentence.  Second sentence! Third?"
    result = split_sentences_with_offsets(text)
    assert [sentence for sentence, _, _ in result] == [
        "First sentence.", "Second sentence!", "Third?"
    ]
    assert all(text[start:end] == sentence for sentence, start, end in result)


def test_sentence_split_handles_single_sentence_and_blank_text() -> None:
    assert split_sentences_with_offsets("  One sentence.  ") == [("One sentence.", 2, 15)]
    assert split_sentences_with_offsets(" \n ") == []


def test_span_to_sentence_label_uses_character_overlap() -> None:
    text = "Supported fact. Unsupported claim."
    sentences = split_sentences_with_offsets(text)
    spans = [(text.index("Unsupported"), text.index("Unsupported") + len("Unsupported"))]
    assert not span_overlaps(*sentences[0][1:], spans)
    assert span_overlaps(*sentences[1][1:], spans)


def test_numeric_rule_flags_unseen_quantity() -> None:
    assert rule_tag("The value is 42.", "The reported value is 24.") == "NUMERIC"


def test_entity_rule_flags_unseen_name() -> None:
    assert rule_tag("Alice founded Acme.", "Bob founded Acme.") == "ENTITY"


def test_negation_rule_flags_polarity_cue() -> None:
    assert rule_tag("The study did not include children.", "The study included children.") == "NEGATION"


def test_ambiguous_case_is_sent_to_llm() -> None:
    assert rule_tag("The result was significant.", "The result was reported.") is None
