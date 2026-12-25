import json
import random
import re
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


_RAGTRUTH_PASSAGE = re.compile(r"(?im)^\s*passage\s*\d+\s*:")


def _passages(source_info: Any) -> str:
    """Verifier context. QA keeps its question: a bare answer is uncheckable without it."""
    if isinstance(source_info, str):
        return source_info
    if isinstance(source_info, dict):
        for key in ("passages", "context", "document", "source"):
            if source_info.get(key):
                body = str(source_info[key])
                question = source_info.get("question")
                return f"Question: {question}\n\n{body}" if question else body
    return json.dumps(source_info, ensure_ascii=False, sort_keys=True)


def _passage_list(source_info: Any) -> tuple[str, ...]:
    """The retrieved passages as separate strings, so that later steps need no text markers.

    RAGTruth stores its QA passages in one string. Splitting it is this loader's job, because
    the format is this dataset's; summaries and data-to-text records are a single passage.
    """
    body = source_info.get("passages") if isinstance(source_info, dict) else None
    if isinstance(body, (list, tuple)):
        return tuple(str(passage) for passage in body)
    if body:
        return tuple(part.strip() for part in _RAGTRUTH_PASSAGE.split(str(body)) if part.strip())
    return (_passages(source_info),)


def _halu_eval_context(row: dict[str, Any]) -> str:
    """Knowledge/document, plus the question or dialogue history the answer responds to."""
    parts = []
    if row.get("question"):
        parts.append(f"Question: {row['question']}")
    if row.get("dialogue_history"):
        parts.append(f"Dialogue history: {row['dialogue_history']}")
    knowledge = str(row.get("knowledge", row.get("document", "")))
    if not knowledge:
        return ""
    parts.append(knowledge)
    return "\n\n".join(parts)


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
                    passages=_passage_list(source_info),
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
        rows = _read_jsonl(path)  # HaluEval files are JSON Lines despite the .json suffix
        for index, row in enumerate(rows):
            task = filename.removesuffix("_data.json")
            context = _halu_eval_context(row)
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
                            passages=(str(row.get("knowledge", row.get("document", ""))),),
                        )
                    )
    return output


def _faithbench_examples(data_dir: Path, config: dict[str, Any]) -> list[Example]:
    """FaithBench (Vectara): human span annotations of LLM news summaries, CC BY-NC-SA 4.0.

    Several annotators mark spans as Unwanted (Intrinsic/Extrinsic), Questionable or
    Benign; an unannotated summary was judged consistent. Following FaithBench's "worst"
    aggregation, a sentence is unsupported if any annotator marked an Unwanted span in it
    and supported if nobody marked anything in it. Sentences marked only Questionable or
    Benign are ambiguous and excluded.
    """
    dataset_config = config["datasets"]["faithbench"]
    output: list[Example] = []
    for batch in dataset_config["batches"]:
        path = _download(f"{dataset_config['base_url']}/batch_{batch}.json",
                         data_dir / "faithbench" / f"batch_{batch}.json")
        for sample in json.loads(path.read_text(encoding="utf-8"))["samples"]:
            spans = [(int(a["summary_start"]), int(a["summary_end"]), set(a["label"]))
                     for a in sample["annotations"]]
            for index, (sentence, start, end) in enumerate(split_sentences_with_offsets(sample["summary"])):
                overlapping = [found for s, e, found in spans if start < e and end > s]
                if any(label.startswith("Unwanted") for found in overlapping for label in found):
                    supported = False
                elif overlapping:
                    continue  # marked only Questionable/Benign (or unlabelled): ambiguous
                else:
                    supported = True
                output.append(Example(
                    example_id=f"faithbench:{batch}:{sample['sample_id']}:{index}",
                    dataset="faithbench",
                    split="test",
                    context=str(sample["source"]),
                    sentence=sentence,
                    supported=supported,
                    error_type="SUPPORTED" if supported else "OTHER",
                    source_id=f"{batch}:{sample['sample_id']}",
                    passages=(str(sample["source"]),),
                ))
    return output


def output_id(example: Example) -> str:
    """The generated output a sentence belongs to: its example ID without the sentence index."""
    return example.example_id.rsplit(":", 1)[0]


def single_sentence_outputs(examples: list[Example]) -> list[Example]:
    """Sentences from items whose outputs (correct and hallucinated) are one sentence each.

    HaluEval labels outputs, so every sentence of a hallucinated output is marked
    unsupported, including faithful ones. For one-sentence outputs that label is exact.
    Keeping only items where *every* output is one sentence gives both classes the same
    questions and evidence, so task mix and context cannot differ between them.
    """
    sizes: dict[str, int] = {}
    for item in examples:
        sizes[output_id(item)] = sizes.get(output_id(item), 0) + 1
    multi = {item.source_id for item in examples if sizes[output_id(item)] > 1}
    return [item for item in examples if item.source_id not in multi]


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


def per_class_for(setting: Any, name: str) -> int | None:
    """Per-class sample size for one set. `setting` is a number for every set, or a
    mapping {set name: number, "default": number}; "all" or null means no sampling."""
    if isinstance(setting, dict):
        setting = setting.get(name, setting.get("default"))
    if setting in (None, "all", 0):
        return None
    return int(setting)


def _limit(examples: list[Example], size: int | None, seed: int) -> list[Example]:
    """Seeded random subsample that keeps the original order; None keeps everything."""
    if not size or len(examples) <= size:
        return examples
    keep = set(random.Random(seed).sample(range(len(examples)), size))
    return [item for index, item in enumerate(examples) if index in keep]


BASE_PER_CLASS = 200  # size of the original screening draw; larger samples extend it


def _balanced(examples: list[Example], per_class: int, seed: int) -> list[Example]:
    """Seeded sample of up to `per_class` supported and `per_class` unsupported sentences, order kept.

    Samples are nested: up to BASE_PER_CLASS this is the original draw, and a larger sample
    adds sentences from one fixed shuffle of the rest, so a 400 sample contains the 200
    sample and a 1,500 sample contains the 400 one (cached scores are reused).
    """
    rng = random.Random(seed)
    keep: set[int] = set()
    for supported in (True, False):
        indices = [index for index, item in enumerate(examples) if item.supported is supported]
        if per_class <= BASE_PER_CLASS:
            keep.update(rng.sample(indices, min(per_class, len(indices))))
            continue
        base = rng.sample(indices, min(BASE_PER_CLASS, len(indices)))  # same draw as a 200 sample
        chosen = set(base)
        rest = [index for index in indices if index not in chosen]
        random.Random(f"{seed}:{supported}:extend").shuffle(rest)
        keep.update(base)
        keep.update(rest[:per_class - len(base)])
    return [item for index, item in enumerate(examples) if index in keep]


def load_all(
    config: dict[str, Any], data_dir: Path, full_sizes: dict[str, dict[str, int]] | None = None
) -> tuple[dict[str, list[Example]], dict[str, str]]:
    """Return evaluation sets and {dataset: reason} for sets that could not be loaded.

    `debug_examples` applies only when `config["debug"]` is true. `sample.per_class` (if
    set) draws a seeded class-balanced subsample of every evaluation set, otherwise
    `sample.max_sentences` (if set) a seeded random one. When `full_sizes` is given it
    receives each set's sentence and unsupported counts before sampling.
    """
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

    halu_eval = _halu_eval_examples(data_dir, config)
    sets: dict[str, list[Example]] = {
        "ragtruth_train": train,
        "ragtruth_validation": validation,
        "ragtruth_test": test,
        "halu_eval": halu_eval,
        # Label-exact subset: only outputs that are a single sentence (both classes).
        "halu_eval_single": single_sentence_outputs(halu_eval),
    }
    if "faithbench" in config["datasets"]:
        sets["faithbench"] = _faithbench_examples(data_dir, config)
    unavailable: dict[str, str] = {}
    try:
        sets["llm_aggrefact"] = _aggrefact_examples(config)
    except RuntimeError as error:
        unavailable["llm_aggrefact"] = str(error)

    seed = int(config["seed"])
    sample = config.get("sample") or {}
    sample_size = sample.get("max_sentences")
    debug_limit = config.get("debug_examples") if config.get("debug") else None
    for name in list(sets):
        if name == "ragtruth_train":
            continue  # Stage 1 does not train; keep the full split for later stages.
        if full_sizes is not None:
            full_sizes[name] = {
                "sentences": len(sets[name]),
                "unsupported": sum(not item.supported for item in sets[name]),
            }
        per_class = per_class_for(sample.get("per_class"), name)
        if per_class:
            sets[name] = _balanced(sets[name], per_class, seed)
        else:
            sets[name] = _limit(sets[name], sample_size, seed)
        if debug_limit:
            sets[name] = sets[name][:debug_limit]
    return sets, unavailable
