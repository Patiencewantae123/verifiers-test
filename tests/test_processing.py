import json

from ragverifier.data import _halu_eval_context, _limit, _passage_list, _passages
from ragverifier.metrics import choose_threshold
from ragverifier.schema import Example
from ragverifier.sentences import span_overlaps, split_sentences_with_offsets
from ragverifier.taxonomy import best_passage_pair, rule_tag, tag_unsupported


def _sentences(text: str) -> list[str]:
    result = split_sentences_with_offsets(text)
    assert all(text[start:end] == sentence for sentence, start, end in result)
    return [sentence for sentence, _, _ in result]


def test_sentence_split_preserves_text_and_offsets() -> None:
    assert _sentences("First sentence.  Second sentence! Third?") == [
        "First sentence.", "Second sentence!", "Third?"
    ]


def test_sentence_split_handles_single_sentence_and_blank_text() -> None:
    assert split_sentences_with_offsets("  One sentence.  ") == [("One sentence.", 2, 15)]
    assert split_sentences_with_offsets(" \n ") == []


def test_sentence_split_keeps_abbreviations_and_initials() -> None:
    assert _sentences("Dr. Smith joined the U.S. Army in 1990. He left in 2001.") == [
        "Dr. Smith joined the U.S. Army in 1990.", "He left in 2001."
    ]
    assert _sentences("See No. 5 on Jan. 12 for details. J. K. Rowling agreed.") == [
        "See No. 5 on Jan. 12 for details.", "J. K. Rowling agreed."
    ]


def test_sentence_split_attaches_list_markers_to_items() -> None:
    assert _sentences("Options are: 1. Fast service. 2. Low prices. 3. Parking.") == [
        "Options are: 1. Fast service.", "2. Low prices.", "3. Parking."
    ]
    assert _sentences("Pros:\n1. Cheap\n2. Close by") == ["Pros:", "1. Cheap", "2. Close by"]


def test_sentence_split_keeps_closing_quotes() -> None:
    assert _sentences('He said "It works." Then he left.') == ['He said "It works."', "Then he left."]


def test_span_to_sentence_label_uses_character_overlap() -> None:
    text = "Supported fact. Unsupported claim."
    sentences = split_sentences_with_offsets(text)
    spans = [(text.index("Unsupported"), text.index("Unsupported") + len("Unsupported"))]
    assert not span_overlaps(*sentences[0][1:], spans)
    assert span_overlaps(*sentences[1][1:], spans)


def test_numeric_rule_flags_unseen_quantity() -> None:
    assert rule_tag("The value is 42.", "The reported value is 24.") == "NUMERIC"


def test_numeric_rule_normalises_formatting() -> None:
    context = "Revenue reached $1,000 across three stores."
    assert rule_tag("Revenue reached 1000 across 3 stores.", context) is None
    assert rule_tag("One of the stores closed.", "A store closed.") is None


def test_entity_rule_flags_unseen_name() -> None:
    assert rule_tag("Acme was founded by Alice.", "Acme was founded by Bob.") == "ENTITY"
    context = "Arizona Governor Doug Ducey signed the bill."
    assert rule_tag("Texas Governor Doug Ducey signed the bill.", context) == "ENTITY"


def test_entity_rule_ignores_capitalised_common_words() -> None:
    context = "three women were charged this week, police said in India."
    assert rule_tag("Three women were charged.", context) is None
    assert rule_tag("Additionally, police said women were charged.", context) is None
    assert rule_tag("Great movie.", "A film about horses.") is None
    assert rule_tag("Police said Indian women were charged.", context) is None


def test_leading_list_number_is_not_a_quantity() -> None:
    assert rule_tag("6. Bake the ribs until tender.", "Bake the ribs until tender.") is None


def test_multi_passage_requires_combining_passages() -> None:
    context = (
        "passage 1: The museum opened its west wing in March.\n\n"
        "passage 2: A new sculpture garden attracts many visitors."
    )
    combined = "The museum west wing sculpture garden attracts visitors."
    assert rule_tag(combined, context) == "MULTI_PASSAGE"
    single = "The museum opened its west wing for visitors."
    assert rule_tag(single, context) is None


def test_multi_passage_takes_the_pair_with_the_greatest_combined_coverage() -> None:
    # The two passages with the highest coverage of their own overlap; the best pair is another one.
    passages = [
        "museum west wing opened",
        "museum west wing closed",
        "sculpture garden visitors",
    ]
    sentence = "The museum west wing sculpture garden attracts visitors."
    single, pair, added = best_passage_pair(sentence, passages)
    assert (round(single, 2), round(pair, 2), added) == (0.43, 0.86, 3)
    assert rule_tag(sentence, "\n".join(passages), passages) == "MULTI_PASSAGE"


def test_multi_passage_needs_no_text_markers() -> None:
    first, second = "The museum opened its west wing in March.", "A new sculpture garden attracts many visitors."
    sentence = "The museum west wing sculpture garden attracts visitors."
    assert rule_tag(sentence, f"{first} {second}", [first, second]) == "MULTI_PASSAGE"
    assert rule_tag(sentence, f"{first}\n\n{second}") == "MULTI_PASSAGE"
    assert rule_tag(sentence, f"{first} {second}", [f"{first} {second}"]) is None


def test_ragtruth_loader_keeps_passage_boundaries() -> None:
    source = {"question": "Who?", "passages": "passage 1:Ann came.\n\npassage 2:Bob\n\nleft."}
    assert _passage_list(source) == ("Ann came.", "Bob\n\nleft.")
    assert _passage_list("One document.") == ("One document.",)


def test_threshold_search_tries_every_score_boundary() -> None:
    # All scores but one lie far below the first step of a 101-point grid.
    scores, labels = [0.001, 0.002, 0.003, 0.004, 1.0], [False, False, True, True, True]
    assert 0.002 < choose_threshold(labels, scores) <= 0.003
    grid = choose_threshold(labels, scores, 101)
    assert not 0.002 < grid <= 0.003


def test_negation_rule_flags_polarity_cue() -> None:
    assert rule_tag("The study did not include children.", "The study included children.") == "NEGATION"


def test_negation_rule_flags_negated_evidence() -> None:
    context = "Police said there was no history of domestic violence between the couple."
    assert rule_tag("The couple had a history of domestic violence.", context) == "NEGATION"


def test_negation_rule_requires_aligned_evidence() -> None:
    context = "The study included children. Funding was not renewed."
    assert rule_tag("The study included adults and children.", context) is None
    context = "The minister, who is not herself running for a seat, praised Labour MPs today."
    assert rule_tag("The minister praised Labour MPs for progressive policies.", context) is None


def test_entity_rule_matches_spelling_variants() -> None:
    context = '{"attributes": {"BusinessParking": true, "WiFi": "free"}, "flight": "MH370"}'
    assert rule_tag("The cafe has free Wi-Fi and Parking near MH370's gate.", context) is None
    context = '{"city": "Goleta", "state": "CA", "hours": "17:0-21:0", "HasTV": true}'
    assert rule_tag("It is in Goleta, California, with TVs, open until 9 PM.", context) is None
    assert rule_tag("* Price range: Moderate", '{"PriceRange": 2}') is None


def test_ambiguous_case_is_sent_to_llm() -> None:
    assert rule_tag("The result was significant.", "The result was reported.") is None


def test_unresolved_without_llm_is_explicit() -> None:
    assert tag_unsupported("The result was significant.", "The result was reported.") == (
        "UNRESOLVED", "none"
    )


def test_qa_context_keeps_question() -> None:
    assert _passages({"question": "Who?", "passages": "passage 1: Ann."}) == (
        "Question: Who?\n\npassage 1: Ann."
    )
    row = {"knowledge": "K.", "question": "Q?", "right_answer": "A"}
    assert _halu_eval_context(row) == "Question: Q?\n\nK."
    data2txt = {"name": "Cafe", "stars": 4}
    assert json.loads(_passages(data2txt)) == data2txt


def test_limit_is_seeded_and_order_preserving() -> None:
    items = [
        Example(str(index), "d", "test", "c", "s", True, "SUPPORTED") for index in range(50)
    ]
    sample = _limit(items, 10, seed=17)
    assert sample == _limit(items, 10, seed=17)
    assert len(sample) == 10
    assert [int(item.example_id) for item in sample] == sorted(int(item.example_id) for item in sample)
    assert _limit(items, None, seed=17) == items
