from pathlib import Path

from ragverifier.data import _balanced
from ragverifier.schema import Example
from ragverifier.verifiers import (
    ScoreCache,
    alignscore_chunks,
    cache_identity,
    lettuce_prompt,
    split_into_chunks,
    support_index,
    word_count,
)


def _example(index: int, supported: bool, context: str = "ctx") -> Example:
    return Example(f"id{index}", "test", "test", context, f"sentence {index}", supported,
                   "" if supported else "UNRESOLVED")


def test_chunks_pack_whole_sentences_within_limit() -> None:
    text = "One two three. Four five six. Seven eight nine. Ten eleven twelve."
    chunks = split_into_chunks(text, 6, word_count)
    assert chunks == ["One two three. Four five six.", "Seven eight nine. Ten eleven twelve."]


def test_overlong_sentence_is_cut_into_windows_not_truncated() -> None:
    text = " ".join(f"w{index}" for index in range(25))  # one 25-word "sentence"
    chunks = split_into_chunks(text, 10, word_count)
    assert all(word_count(chunk) <= 10 for chunk in chunks)
    assert " ".join(chunks).split() == text.split()


def test_empty_context_still_gives_one_chunk() -> None:
    assert split_into_chunks("", 10, word_count) == [""]


def test_alignscore_chunks_follow_350_word_rule() -> None:
    short = "A short premise. It has two sentences."
    assert alignscore_chunks(short) == [short]
    long_text = " ".join(f"Sentence {index} has some words in it." for index in range(100))  # 700 words
    chunks = alignscore_chunks(long_text)
    # Upstream arithmetic: 700 // 350 + 1 = 3 target chunks -> 100 // 3 = 33 sentences per
    # chunk, so the remainder sentence forms a fourth chunk.
    assert [chunk.count("Sentence") for chunk in chunks] == [33, 33, 33, 1]
    assert " ".join(chunks) == long_text


def test_lettuce_prompt_uses_qa_template_with_passages() -> None:
    prompt = lettuce_prompt("Question: Who won?\n\npassage 1: Alice won.\npassage 2: Bob lost.")
    assert "Briefly answer the following question:\nWho won?" in prompt
    assert "following 2 passages:\npassage 1: Alice won.\npassage 2: Bob lost." in prompt


def test_lettuce_prompt_falls_back_to_summary_template() -> None:
    assert lettuce_prompt("A news article.") == (
        "Summarize the following text:\npassage 1: A news article.\noutput:"
    )


def test_balanced_sample_takes_n_per_class_and_keeps_order() -> None:
    examples = [_example(index, supported=index % 10 != 0) for index in range(100)]  # 10 unsupported
    sample = _balanced(examples, 5, seed=1)
    assert sum(item.supported for item in sample) == 5
    assert sum(not item.supported for item in sample) == 5
    assert sample == sorted(sample, key=lambda item: int(item.example_id[2:]))
    assert _balanced(examples, 5, seed=1) == sample  # seeded


def test_balanced_sample_keeps_all_of_a_small_class() -> None:
    examples = [_example(index, supported=index != 3) for index in range(20)]
    assert sum(not item.supported for item in _balanced(examples, 5, seed=1)) == 1


def test_score_cache_round_trip(tmp_path: Path) -> None:
    cache = ScoreCache(tmp_path / "scores.sqlite3")
    first, second = _example(1, True), _example(2, False)
    identity = cache_identity({"kind": "nli", "model": "m", "revision": "r"})
    cache.put(identity, {ScoreCache.item_key(first): 0.25})
    keys = [ScoreCache.item_key(first), ScoreCache.item_key(second)]
    assert cache.get(identity, keys) == {keys[0]: 0.25}
    assert cache.get(cache_identity({"kind": "nli", "model": "m", "revision": "other"}), keys) == {}


def test_cache_key_depends_on_context_and_sentence() -> None:
    assert ScoreCache.item_key(_example(1, True, "a")) != ScoreCache.item_key(_example(1, True, "b"))


def test_support_index_matches_label_case_insensitively() -> None:
    assert support_index({"ENTAILMENT": 0, "NEUTRAL": 1, "CONTRADICTION": 2}, "entailment") == 0
    assert support_index({"SUPPORTS": "0", "REFUTES": "1", "NOT ENOUGH INFO": "2"}, "SUPPORTS") == 0


def test_support_index_rejects_a_missing_label() -> None:
    import pytest

    with pytest.raises(RuntimeError, match="SUPPORTS"):
        support_index({"LABEL_0": 0, "LABEL_1": 1}, "SUPPORTS")


def test_support_label_changes_identity_only_when_set() -> None:
    base = {"kind": "nli", "model": "m", "revision": "r", "max_length": 512, "chunk_size": 400}
    assert cache_identity(base) == "nli|m|r|||512|400|"  # unchanged for existing cached scores
    assert cache_identity({**base, "support_label": "SUPPORTS"}) != cache_identity(base)


def test_metrics_include_threshold_free_auroc() -> None:
    from ragverifier.metrics import compute_metrics

    examples = [_example(1, True), _example(2, True), _example(3, False), _example(4, False)]
    metrics = compute_metrics(examples, [0.1, 0.4, 0.35, 0.9], threshold=0.5)
    assert metrics["auroc"] == 0.75  # 3 of 4 (unsupported, supported) pairs ranked correctly
    assert metrics["balanced_accuracy"] == 0.75
    assert compute_metrics([_example(1, True)], [0.2], threshold=0.5)["auroc"] is None


def test_score_cache_keeps_the_larger_speed_measurement(tmp_path: Path) -> None:
    cache = ScoreCache(tmp_path / "scores.sqlite3")
    assert cache.get_speed("v", "halu_eval") is None
    cache.put_speed("v", "halu_eval", 1.5, 400)
    cache.put_speed("v", "halu_eval", 9.0, 3)  # short resume: ignored
    assert cache.get_speed("v", "halu_eval") == (1.5, 400)
    cache.put_speed("v", "halu_eval", 1.2, 400)
    assert cache.get_speed("v", "halu_eval") == (1.2, 400)
