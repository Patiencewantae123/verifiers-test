from pathlib import Path

import pytest

from ragverifier.diagnose import _client
from ragverifier.taxonomy import tag_unsupported


class _FakeLLM:
    def __init__(self, answer: dict) -> None:
        self.answer = answer
        self.prompts: list[str] = []

    def complete_json(self, system: str, user: str) -> tuple[dict, dict]:
        self.prompts.append(system)
        return self.answer, {}


# No number, new entity, negation or passage markers, so the rules leave it to the LLM.
SENTENCE = "the committee praised the plan warmly"
CONTEXT = "the committee discussed the plan at length"


def test_llm_tag_is_normalised_and_prompt_defines_every_type() -> None:
    llm = _FakeLLM({"error_type": " other "})
    assert tag_unsupported(SENTENCE, CONTEXT, llm) == ("OTHER", "llm")
    for error_type in ("NUMERIC:", "ENTITY:", "NEGATION:", "MULTI_PASSAGE:", "OTHER:"):
        assert error_type in llm.prompts[0]


def test_llm_tag_rejects_an_unknown_type() -> None:
    with pytest.raises(RuntimeError, match="invalid error type"):
        tag_unsupported(SENTENCE, CONTEXT, _FakeLLM({"error_type": "FABRICATION"}))


def test_llm_cache_is_shared_in_results_dir_with_configured_timeout(tmp_path: Path) -> None:
    settings = {"model_env": "X_MODEL", "base_url_env": "X_URL", "api_key_env": "X_KEY",
                "cache_file": "llm_cache.sqlite3", "timeout_seconds": 600}
    client = _client(settings, tmp_path)
    assert client.cache_path == tmp_path / "llm_cache.sqlite3"
    assert client.timeout_seconds == 600


def test_bespoke_support_normalises_yes_over_yes_and_no() -> None:
    import math

    from ragverifier.ollama_verifier import support_from_top_logprobs

    top = [{"token": "Yes", "logprob": math.log(0.6)}, {"token": "No", "logprob": math.log(0.2)},
           {"token": "The", "logprob": math.log(0.1)}]
    assert abs(support_from_top_logprobs(top) - 0.75) < 1e-9
    assert support_from_top_logprobs([{"token": "No", "logprob": -0.01}]) == 0.0
    with pytest.raises(RuntimeError):
        support_from_top_logprobs([{"token": "The", "logprob": -0.1}])


class _CountingJudge:
    """Stand-in client: the first `fresh` answers come from the server, the rest from cache."""

    def __init__(self, fresh: int) -> None:
        self.fresh_calls = 0
        self.remaining = fresh

    def complete_json(self, system: str, user: str) -> tuple[dict, dict]:
        if self.remaining:
            self.remaining -= 1
            self.fresh_calls += 1
        return {"unsupported_probability": 0.5}, {}


def test_judge_speed_counts_only_fresh_answers_and_survives_a_cached_rebuild(tmp_path: Path) -> None:
    from ragverifier.baselines import score_examples
    from ragverifier.schema import Example
    from ragverifier.verifiers import ScoreCache

    cache = ScoreCache(tmp_path / "scores.sqlite3")
    settings = {"kind": "api_judge", "model": "judge-x"}
    examples = [Example(f"e{i}", "d", "test", "ctx", f"s{i}", True, "SUPPORTED") for i in range(4)]
    _, first = score_examples("llm_judge", settings, examples, _CountingJudge(fresh=2), cache, "set")
    assert first["computed_sentences"] == 2 and first["sentences_per_second"] is not None
    _, rebuilt = score_examples("llm_judge", settings, examples, _CountingJudge(fresh=0), cache, "set")
    assert rebuilt["computed_sentences"] == 0
    assert rebuilt["sentences_per_second"] == first["sentences_per_second"]  # not the cache-hit rate
