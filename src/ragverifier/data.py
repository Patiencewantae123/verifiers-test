import json
import random
import urllib.request
from pathlib import Path
from typing import Any

from datasets import load_dataset

from .schema import Example
from .sentences import span_overlaps, split_sentences_with_offsets

RAGTRUTH_COMMIT = "c103204b9ce28d6bbad859304bf30de72b8ed8fe"
HALUEVAL_COMMIT = "b7253db3cdaa0ab2c382f92b26b390109174f77e"


def _download(url: str, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        request = urllib.request.Request(url, headers={"User-Agent": "rag-sentence-verifier"})
        with urllib.request.urlopen(request, timeout=120) as response, path.open("wb") as target:
            target.write(response.read())
    return path


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def _passages(source_info: Any) -> str:
    if isinstance(source_info, str):
        return source_info
    if isinstance(source_info, dict):
        for key in ("passages", "context", "document", "source"):
            if source_info.get(key):
                return str(source_info[key])
    return json.dumps(source_info, ensure_ascii=False, sort_keys=True)


def _ragtruth_examples(data_dir: Path, config: dict[str, Any]) -> list[Example]:
    dataset_config = config["datasets"]["ragtruth"]
    response_path = _download(dataset_config["response_url"], data_dir / "ragtruth" / "response.jsonl")
    source_path = _download(dataset_config["source_url"], data_dir / "ragtruth" / "source_info.jsonl")
    source_lookup = {row["source_id"]: row for row in _read_jsonl(source_path)}
    examples: list[Example] = []
    for response in _read_jsonl(response_path):
        source_row = source_lookup.get(response["source_id"])
        if source_row is None:
            raise ValueError(f"RAGTruth source_id missing from source_info: {response['source_id']}")
        source_info = source_row.get("source_info", source_row.get("source", ""))
        context = _passages(source_info)
        spans = [
            (int(label["start"]), int(label["end"]))
            for label in response.get("labels", [])
            if not label.get("implicit_true", False)
        ]
        split = str(response["split"])
        for sentence_index, (sentence, start, end) in enumerate(
            split_sentences_with_offsets(response["response"])
        ):
            unsupported = span_overlaps(start, end, spans)
            examples.append(
                Example(
                    example_id=f"ragtruth:{response['id']}:{sentence_index}",
                    dataset="ragtruth",
                    split=split,
                    context=context,
                    sentence=sentence,
                    supported=not unsupported,
                    error_type="OTHER" if unsupported else "SUPPORTED",
                    source_id=str(response["source_id"]),
                )
            )
    return examples


def _halu_eval_examples(data_dir: Path, config: dict[str, Any]) -> list[Example]:
    dataset_config = config["datasets"]["halu_eval"]
    base_url = dataset_config.get(
        "base_url",
        f"https://raw.githubusercontent.com/RUCAIBox/HaluEval/{HALUEVAL_COMMIT}/data",
    )
    output: list[Example] = []
    for filename in dataset_config["tasks"]:
        path = _download(f"{base_url}/{filename}", data_dir / "halu_eval" / filename)
        with path.open(encoding="utf-8") as file:
            rows = json.load(file)
        for index, row in enumerate(rows):
            task = filename.removesuffix("_data.json")
            context = str(row.get("knowledge", row.get("document", "")))
            if not context:
                raise ValueError(f"HaluEval row missing context: {filename} row {index}")
            candidates = (
                ("right_answer", True),
                ("right_response", True),
                ("right_summary", True),
                ("hallucinated_answer", False),
                ("hallucinated_response", False),
                ("hallucinated_summary", False),
            )
            for field, supported in candidates:
                text = row.get(field)
                if not text:
                    continue
                for sentence_index, (sentence, _, _) in enumerate(
                    split_sentences_with_offsets(str(text))
                ):
                    output.append(
                        Example(
                            example_id=f"halu_eval:{task}:{index}:{field}:{sentence_index}",
                            dataset="halu_eval",
                            split="test",
                            context=context,
                            sentence=sentence,
                            supported=supported,
                            error_type="OTHER" if not supported else "SUPPORTED",
                            source_id=f"{task}:{index}",
                        )
                    )
    return output


def _aggrefact_examples(config: dict[str, Any]) -> list[Example]:
    dataset_config = config["datasets"]["llm_aggrefact"]
    try:
        rows = load_dataset(
            dataset_config["repo_id"],
            split=dataset_config["split"],
            token=True,
        )
    except Exception as error:
        raise RuntimeError(
            "Could not load gated LLM-AggreFact. Confirm access at "
            "https://huggingface.co/datasets/lytang/LLM-AggreFact and authenticate "
            "with `hf auth login`; the dataset is licensed for evaluation only."
        ) from error
    excluded = set(dataset_config.get("exclude_sources", []))
    output: list[Example] = []
    for index, row in enumerate(rows):
        source = str(row["dataset"])
        if source in excluded:
            continue
        if row["label"] not in (0, 1):
            raise ValueError(f"Unexpected LLM-AggreFact label: {row['label']!r}")
        output.append(
            Example(
                example_id=f"llm_aggrefact:{index}",
                dataset="llm_aggrefact",
                split="test",
                context=str(row["doc"]),
                sentence=str(row["claim"]),
                supported=bool(row["label"]),
                error_type="OTHER" if row["label"] == 0 else "SUPPORTED",
                source_id=source,
            )
        )
    return output


def load_all(config: dict[str, Any], data_dir: Path) -> dict[str, list[Example]]:
    ragtruth = _ragtruth_examples(data_dir, config)
    rng = random.Random(int(config["seed"]))
    validation_fraction = float(config["validation"]["fraction"])
    train_groups = sorted({item.source_id for item in ragtruth if item.split == "train"})
    rng.shuffle(train_groups)
    validation_count = max(1, round(len(train_groups) * validation_fraction))
    validation_groups = set(train_groups[:validation_count])
    train = [
        item for item in ragtruth
        if item.split == "train" and item.source_id not in validation_groups
    ]
    validation = [
        item for item in ragtruth
        if item.split == "train" and item.source_id in validation_groups
    ]
    test = [item for item in ragtruth if item.split == "test"]

    debug_limit = config.get("debug_examples")
    if debug_limit:
        train = train[:debug_limit]
        validation = validation[:debug_limit]
        test = test[:debug_limit]

    return {
        "ragtruth_train": train,
        "ragtruth_validation": validation,
        "ragtruth_test": test,
        "halu_eval": _halu_eval_examples(data_dir, config)[:debug_limit or None],
        "llm_aggrefact": _aggrefact_examples(config)[:debug_limit or None],
    }
