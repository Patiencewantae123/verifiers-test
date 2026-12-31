from pathlib import Path

import pytest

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


def test_single_sentence_set_keeps_items_whose_outputs_are_all_one_sentence() -> None:
    from ragverifier.data import single_sentence_outputs

    def item(row: str, field: str, index: int, supported: bool) -> Example:
        return Example(f"halu_eval:qa:{row}:{field}:{index}", "halu_eval", "test", "ctx",
                       f"s{row}{field}{index}", supported, "", f"qa:{row}")

    examples = [item("1", "right_answer", 0, True), item("1", "hallucinated_answer", 0, False),
                item("2", "right_answer", 0, True), item("2", "hallucinated_answer", 0, False),
                item("2", "hallucinated_answer", 1, False)]  # row 2 has a two-sentence output
    kept = single_sentence_outputs(examples)
    assert [example.source_id for example in kept] == ["qa:1", "qa:1"]
    assert sorted(example.supported for example in kept) == [False, True]


def test_device_override_and_placement(monkeypatch) -> None:
    import torch

    from ragverifier.verifiers import _pad, _Scorer, device

    monkeypatch.setenv("RAG_DEVICE", "cpu")
    assert device() == "cpu"
    batch = _pad([{"input_ids": [5, 6, 7], "attention_mask": [1, 1, 1]}, {"input_ids": [5], "attention_mask": [1]}], 0)
    assert batch["input_ids"].tolist() == [[5, 6, 7], [5, 0, 0]]
    assert batch["attention_mask"].device.type == "cpu"

    class Dummy(_Scorer):
        def __init__(self) -> None:
            super().__init__()
            self.model = torch.nn.Linear(2, 2)

    scorer = Dummy()
    scorer.place()
    assert next(scorer.model.parameters()).device.type == "cpu"


def test_faithbench_sentence_labels_follow_worst_aggregation(tmp_path: Path) -> None:
    import json

    from ragverifier.data import _faithbench_examples

    summary = "Alice won the race. She trained for years. It rained all day."
    sample = {"sample_id": 7, "source": "Alice won the race after years of training.", "summary": summary,
              "metadata": {"summarizer": "m"},
              "annotations": [
                  {"label": ["Unwanted", "Unwanted.Extrinsic"], "summary_start": 43, "summary_end": 61},
                  {"label": ["Benign"], "summary_start": 20, "summary_end": 41},
              ]}
    (tmp_path / "faithbench").mkdir()
    (tmp_path / "faithbench" / "batch_1.json").write_text(json.dumps({"samples": [sample]}), encoding="utf-8")
    config = {"datasets": {"faithbench": {"base_url": "unused", "batches": [1]}}}
    examples = _faithbench_examples(tmp_path, config)
    # sentence 0 unannotated -> supported; 1 Benign only -> excluded; 2 Unwanted -> unsupported
    assert [(e.example_id, e.supported) for e in examples] == [
        ("faithbench:1:7:0", True), ("faithbench:1:7:2", False)]


def test_per_class_sizes_per_set() -> None:
    from ragverifier.data import per_class_for

    assert per_class_for(200, "faithbench") == 200
    sizes = {"default": 200, "ragtruth_test": 1500, "faithbench": "all"}
    assert per_class_for(sizes, "ragtruth_test") == 1500
    assert per_class_for(sizes, "halu_eval") == 200
    assert per_class_for(sizes, "faithbench") is None
    assert per_class_for(None, "halu_eval") is None


def test_larger_balanced_samples_contain_smaller_ones() -> None:
    examples = [_example(index, supported=index % 3 != 0) for index in range(3000)]  # 1,000 unsupported
    ids = {n: {item.example_id for item in _balanced(examples, n, seed=17)} for n in (200, 400, 900)}
    assert ids[200] < ids[400] < ids[900]
    assert len(ids[400]) == 800 and len(ids[900]) == 1800
    assert sum(not item.supported for item in _balanced(examples, 1500, seed=17)) == 1000  # all of a small class


def test_ragtruth_training_is_an_explicit_flag_not_any_note() -> None:
    from ragverifier.schema import display_label, trained_on_ragtruth

    assert trained_on_ragtruth({"trained_on_ragtruth": True})
    assert trained_on_ragtruth({"note": "Trained on the RAGTruth train split."})  # runs before the flag
    assert not trained_on_ragtruth({"note": "4-bit (Q4_K_M) build run with Ollama."})
    assert display_label({"label": "LLM judge (llama3.1:8b-ctx8k)"}, "x") == "LLM judge (Llama-3.1-8B, local)"


def test_cache_only_runs_use_cached_scores_and_refuse_to_compute(tmp_path: Path, monkeypatch) -> None:
    import pytest

    from ragverifier.verifiers import score_local

    settings = {"kind": "nli", "model": "never/loaded", "revision": "r"}
    cache = ScoreCache(tmp_path / "scores.sqlite3")
    first, second = _example(1, True), _example(2, False)
    cache.put(cache_identity(settings), {ScoreCache.item_key(first): 0.25})
    monkeypatch.setenv("RAG_CACHE_ONLY", "1")
    scores, timing = score_local("x", settings, [first], cache, "test")
    assert scores == [0.25] and timing["computed_sentences"] == 0
    with pytest.raises(RuntimeError, match="1 of 2 test scores are not in the cache"):
        score_local("x", settings, [first, second], cache, "test")


def test_a_sentence_keeps_its_best_supported_chunk() -> None:
    pytest.importorskip("torch")
    from ragverifier.verifiers import _Scorer

    class Fixed(_Scorer):
        """Preset support values. Input lengths differ, so the length-sorted batches mix the order."""

        def encode(self, context: str, sentence: str) -> list[dict[str, list[int]]]:
            values = [float(part) for part in context.split("|")]
            return [{"input_ids": [k] * (len(values) - k), "value": [v]} for k, v in enumerate(values)]

        def forward(self, batch):
            return [item["value"][0] for item in batch]

    examples = [_example(0, True, "0.1|0.9|0.6"), _example(1, True, "0.3|0.2")]
    assert Fixed().score(examples, lambda *_: None) == [pytest.approx(0.1), pytest.approx(0.7)]
