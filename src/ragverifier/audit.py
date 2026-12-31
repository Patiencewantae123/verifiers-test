"""Human audit of unsupported sentences: blind relabelling, label noise and agreement.

An annotator sees the evidence and the whole answer with one sentence marked, never the
tagger's label, and records: is the sentence really unsupported, its main error type, and
whether it can be judged without the answer's earlier sentences. Each annotator's answers
go to audit/annotations/<name>.csv (the audit sample's columns plus the human ones), which
`scripts/first_run/02_robustness.py --audit` also reads.
"""
import csv
import hashlib
import json
import os
import random
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .schema import ERROR_TYPES
from .sentences import split_sentences_with_offsets

SAMPLE_FIELDS = ("example_id", "dataset", "source_id", "sentence", "context", "assigned_error_type")
HUMAN_FIELDS = ("human_supported", "human_error_type", "needs_context", "human_notes", "annotator", "saved_at")
VERDICTS = {
    "unsupported": "Unsupported: the evidence does not back it (hallucinated)",
    "supported": "Supported: the evidence backs it (the dataset label is wrong)",
    "unsure": "Can't tell",
}
TYPE_HELP = {
    "NUMERIC": "A number, quantity, date, time, percentage or amount is wrong or absent from the evidence.",
    "ENTITY": "A named person, organization, place, product or title is wrong or absent from the evidence.",
    "NEGATION": "The sentence reverses what the evidence states (affirms what it denies, or the reverse).",
    "MULTI_PASSAGE": "It wrongly combines facts from different passages, none of which supports it alone.",
    "OTHER": "Any other reason: an added detail, a wrong relation or attribute, speculation.",
}
CONTEXT_CHOICES = {
    "no": "It can be judged on its own",
    "yes": "It needs the answer's earlier sentences (e.g. an unresolved pronoun)",
}
assert set(TYPE_HELP) == set(ERROR_TYPES)


def load_items(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as file:
        return [{field: row.get(field, "") for field in SAMPLE_FIELDS} for row in csv.DictReader(file)]


def annotator_slug(name: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", name.strip()).strip("_")
    if not slug:
        raise ValueError("Enter an annotator name.")
    return slug


def annotation_path(audit_dir: Path, annotator: str) -> Path:
    return audit_dir / f"{annotator_slug(annotator)}.csv"


def presentation_order(annotator: str, count: int) -> list[int]:
    """A fixed shuffle per annotator, so item order cannot bias the labels."""
    seed = int(hashlib.sha256(annotator_slug(annotator).encode("utf-8")).hexdigest()[:12], 16)
    order = list(range(count))
    random.Random(seed).shuffle(order)
    return order


def load_annotations(path: Path) -> dict[str, dict[str, str]]:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8", newline="") as file:
        return {row["example_id"]: row for row in csv.DictReader(file)}


def save_annotation(path: Path, item: dict[str, str], answer: dict[str, str], annotator: str) -> None:
    """Insert or replace one item's answer; the file is rewritten atomically."""
    if answer.get("human_supported") not in VERDICTS:
        raise ValueError("Choose whether the sentence is supported.")
    if answer["human_supported"] == "unsupported" and answer.get("human_error_type") not in ERROR_TYPES:
        raise ValueError("Choose the main error type.")
    rows = load_annotations(path)
    error_type = answer.get("human_error_type", "") if answer["human_supported"] == "unsupported" else (
        "SUPPORTED" if answer["human_supported"] == "supported" else "UNSURE")
    rows[item["example_id"]] = {
        **{field: item.get(field, "") for field in SAMPLE_FIELDS},
        "human_supported": answer["human_supported"],
        "human_error_type": error_type,
        "needs_context": answer.get("needs_context", ""),
        "human_notes": answer.get("human_notes", "").strip(),
        "annotator": annotator.strip(),
        "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=[*SAMPLE_FIELDS, *HUMAN_FIELDS])
        writer.writeheader()
        writer.writerows(rows.values())
    os.replace(temporary, path)


class AnswerLookup:
    """For a sentence's example ID: the whole generated answer (with the sentence's span)
    and the evidence, rebuilt exactly as the data loader builds it."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir
        self._ragtruth: dict[str, dict[str, Any]] | None = None
        self._sources: dict[str, Any] = {}
        self._halu: dict[str, list[dict[str, Any]]] = {}
        self._faithbench: dict[str, dict[str, Any]] | None = None

    def _ragtruth_row(self, response_id: str) -> dict[str, Any] | None:
        if self._ragtruth is None:
            self._ragtruth = {}
            folder = self.data_dir / "ragtruth"
            for name, target, key in (("response.jsonl", self._ragtruth, "id"),
                                      ("source_info.jsonl", self._sources, "source_id")):
                path = folder / name
                if path.exists():
                    with path.open(encoding="utf-8") as file:
                        for line in file:
                            if line.strip():
                                row = json.loads(line)
                                target[str(row[key])] = row
        return self._ragtruth.get(response_id)

    def _halu_row(self, task: str, row: int) -> dict[str, Any] | None:
        if task not in self._halu:
            path = self.data_dir / "halu_eval" / f"{task}_data.json"
            self._halu[task] = []
            if path.exists():
                with path.open(encoding="utf-8") as file:
                    self._halu[task] = [json.loads(line) for line in file if line.strip()]
        rows = self._halu[task]
        return rows[row] if 0 <= row < len(rows) else None

    def _faithbench_sample(self, key: str) -> dict[str, Any] | None:
        if self._faithbench is None:
            self._faithbench = {}
            for path in sorted((self.data_dir / "faithbench").glob("batch_*.json")):
                batch = path.stem.split("_", 1)[1]
                for sample in json.loads(path.read_text(encoding="utf-8"))["samples"]:
                    self._faithbench[f"{batch}:{sample['sample_id']}"] = sample
        return self._faithbench.get(key)

    def _locate(self, example_id: str) -> tuple[str, str, int] | None:
        """(answer text, evidence, sentence index) for an example ID."""
        from .data import _halu_eval_context, _passages

        parts = example_id.split(":")
        try:
            if parts[0] == "ragtruth":
                row = self._ragtruth_row(parts[1])
                if row is None:
                    return None
                source = self._sources.get(str(row["source_id"]), {})
                evidence = _passages(source.get("source_info", source.get("source", "")))
                return row["response"], evidence, int(parts[2])
            if parts[0] == "halu_eval":
                row = self._halu_row(parts[1], int(parts[2]))
                if row is None:
                    return None
                return str(row.get(parts[3], "")), _halu_eval_context(row), int(parts[4])
            if parts[0] == "faithbench":
                sample = self._faithbench_sample(f"{parts[1]}:{parts[2]}")
                if sample is None:
                    return None
                return sample["summary"], str(sample["source"]), int(parts[3])
        except (IndexError, ValueError):
            return None
        return None

    def answer(self, example_id: str) -> tuple[str, int, int, int] | None:
        """(answer text, sentence start, sentence end, number of sentences), or None."""
        found = self._locate(example_id)
        if found is None or not found[0]:
            return None
        text, _, index = found
        spans = split_sentences_with_offsets(text)
        if index >= len(spans):
            return None
        _, start, end = spans[index]
        return text, start, end, len(spans)

    def evidence(self, example_id: str) -> str | None:
        found = self._locate(example_id)
        return None if found is None else found[1]


def audit_group(item: dict[str, str], lookup: AnswerLookup | None = None) -> str:
    """Reporting group: HaluEval items split by whether their label is exact (one-sentence output)."""
    dataset = item.get("dataset", "")
    if dataset.startswith("halu_eval") and lookup is not None:
        found = lookup.answer(item["example_id"])
        if found is not None:
            return "HaluEval, one-sentence outputs" if found[3] == 1 else "HaluEval, multi-sentence outputs"
    return {"ragtruth": "RAGTruth", "faithbench": "FaithBench", "halu_eval": "HaluEval"}.get(dataset, dataset)


def summarize(items: list[dict[str, str]], annotations: dict[str, dict[str, str]],
              lookup: AnswerLookup | None = None) -> dict[str, Any]:
    """Label noise, error types, context dependence and agreement with the automatic tags."""
    from sklearn.metrics import cohen_kappa_score

    from .robustness import wilson
    from .taxonomy import rule_tag

    done = [(item, annotations[item["example_id"]]) for item in items if item["example_id"] in annotations]
    out: dict[str, Any] = {"labelled": len(done), "total": len(items), "groups": {}}
    by_group: dict[str, list[dict[str, str]]] = {}
    for item, answer in done:
        by_group.setdefault(audit_group(item, lookup), []).append(answer)
    for group, answers in sorted(by_group.items()):
        verdicts = Counter(answer["human_supported"] for answer in answers)
        decided = verdicts["supported"] + verdicts["unsupported"]
        out["groups"][group] = {
            "labelled": len(answers), "verdicts": dict(verdicts),
            "actually_supported": verdicts["supported"] / decided if decided else None,
            "actually_supported_ci": list(wilson(verdicts["supported"], decided)),
            "needs_context": sum(a.get("needs_context") == "yes" for a in answers) / len(answers),
            "types": dict(Counter(a["human_error_type"] for a in answers if a["human_supported"] == "unsupported")),
        }
    confirmed = [(item, answer) for item, answer in done if answer["human_supported"] == "unsupported"]
    out["human_types"] = dict(Counter(answer["human_error_type"] for _, answer in confirmed))
    if confirmed:
        human = [answer["human_error_type"] for _, answer in confirmed]
        tagged = [item["assigned_error_type"] for item, _ in confirmed]
        agree = sum(h == t for h, t in zip(human, tagged))
        out["tagger"] = {"n": len(confirmed), "agreement": agree / len(confirmed),
                         "agreement_ci": list(wilson(agree, len(confirmed))),
                         "cohen_kappa": float(cohen_kappa_score(human, tagged)) if len(set(human + tagged)) > 1 else None}
        rules = [(rule_tag(item["sentence"], item["context"]), answer["human_error_type"]) for item, answer in confirmed]
        fired = [(rule, human_type) for rule, human_type in rules if rule]
        correct = sum(rule == human_type for rule, human_type in fired)
        out["rules"] = {"fired": len(fired), "precision": correct / len(fired) if fired else None,
                        "precision_ci": list(wilson(correct, len(fired))),
                        "per_rule": {rule: {"fired": n, "correct": sum(r == rule and h == rule for r, h in fired)}
                                     for rule, n in Counter(r for r, _ in fired).items()}}
    return out


def inter_annotator(first: dict[str, dict[str, str]], second: dict[str, dict[str, str]]) -> dict[str, Any]:
    """Cohen's kappa between two annotators on the verdict and, where both say unsupported, the type."""
    from sklearn.metrics import cohen_kappa_score

    shared = sorted(set(first) & set(second))
    out: dict[str, Any] = {"shared": len(shared)}
    if len(shared) < 2:
        return out
    a = [first[k]["human_supported"] for k in shared]
    b = [second[k]["human_supported"] for k in shared]
    out["verdict_agreement"] = sum(x == y for x, y in zip(a, b)) / len(shared)
    out["verdict_kappa"] = float(cohen_kappa_score(a, b)) if len(set(a + b)) > 1 else None
    both = [k for k in shared if first[k]["human_supported"] == second[k]["human_supported"] == "unsupported"]
    if len(both) >= 2:
        a = [first[k]["human_error_type"] for k in both]
        b = [second[k]["human_error_type"] for k in both]
        out["type_n"] = len(both)
        out["type_agreement"] = sum(x == y for x, y in zip(a, b)) / len(both)
        out["type_kappa"] = float(cohen_kappa_score(a, b)) if len(set(a + b)) > 1 else None
    return out


CONFIRMATORY_SIZES = {"default": 400, "ragtruth_validation": 500, "ragtruth_test": 1500,
                      "halu_eval_single": 1000, "faithbench": 700}


def build_sample(config: dict[str, Any], data_dir: Path, per_group: int = 50, seed: int = 2026) -> list[dict[str, str]]:
    """A fixed audit sample stratified by group, drawn from the unsupported sentences of the
    confirmatory evaluation sets. HaluEval multi-sentence outputs are their own group so the
    audit measures their label noise directly. The automatic tag shown afterwards is the rule tag."""
    from .data import _halu_eval_examples, load_all, output_id
    from .taxonomy import rule_tag

    config = {**config, "debug": False, "sample": {**(config.get("sample") or {}), "per_class": CONFIRMATORY_SIZES}}
    sets, _ = load_all(config, data_dir)
    sizes = Counter(output_id(item) for item in _halu_eval_examples(data_dir, config))  # sentences per output
    groups = {
        "ragtruth_test": [i for i in sets["ragtruth_test"] if not i.supported],
        "halu_eval_single": [i for i in sets["halu_eval_single"] if not i.supported],
        "halu_eval_multi": [i for i in sets["halu_eval"] if not i.supported and sizes[output_id(i)] > 1],
        "faithbench": [i for i in sets.get("faithbench", []) if not i.supported],
    }
    rng = random.Random(seed)
    rows = []
    for candidates in groups.values():
        for item in rng.sample(candidates, min(per_group, len(candidates))):
            rows.append({"example_id": item.example_id, "dataset": item.dataset, "source_id": item.source_id,
                         "sentence": item.sentence, "context": item.context,
                         "assigned_error_type": rule_tag(item.sentence, item.context, item.passages or None) or "UNRESOLVED"})
    return rows


def write_sample(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(SAMPLE_FIELDS))
        writer.writeheader()
        writer.writerows(rows)
