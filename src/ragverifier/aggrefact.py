"""The frozen best system (configs/09_best.yaml) tested on LLM-AggreFact.

configs/10_aggrefact.yaml holds the protocol, written before this PC could read the dataset.
Nothing is fitted or chosen on LLM-AggreFact: its terms allow evaluation only, and the point is
to test the systems on new sources. The report contains aggregate numbers only, never a document
or a claim.
"""
import hashlib
import json
import random
import re
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .best import (
    Logistic,
    Part,
    _value,
    estimate,
    load,
    passage_weights,
    singles,
    system_scores,
    weighted_auroc,
    weighted_balanced_accuracy,
)
from .data import _faithbench_examples, _halu_eval_examples, _ragtruth_examples
from .metrics import choose_threshold
from .robustness import bootstrap_p, holm
from .schema import Example, display_label, trained_on_ragtruth
from .verifiers import ScoreCache

_WORD = re.compile(r"\w+")
_BASE = 1_000_003  # odd, so multiplying by it modulo 2**64 loses no information


# ---------------------------------------------------------------- protocol and data

def text_sha256(path: Path) -> str:
    """SHA-256 of a text file with LF line endings, so a Git checkout cannot change it."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def read_protocol(path: Path) -> dict[str, Any]:
    protocol = yaml.safe_load(path.read_text(encoding="utf-8"))
    found = text_sha256(Path(protocol["base"]))
    if found != protocol["base_sha256"]:
        raise RuntimeError(f"{protocol['base']} has changed since the protocol was written "
                           f"(SHA-256 {found[:16]}…, expected {protocol['base_sha256'][:16]}…)")
    return protocol


def download(dataset: dict[str, Any]) -> list[dict[str, Any]]:
    from datasets import load_dataset

    try:
        rows = load_dataset(dataset["repo_id"], split=dataset["split"], revision=dataset["revision"], token=True)
    except Exception as error:
        raise SystemExit(
            f"Could not load {dataset['repo_id']} ({type(error).__name__}). If this PC is not set up for it yet, "
            f"accept the terms at https://huggingface.co/datasets/{dataset['repo_id']}, then run `hf auth login`. "
            "Nothing was scored."
        ) from error
    return [dict(row) for row in rows]


def shingles(text: str, size: int) -> np.ndarray:
    """Distinct hashes of every run of `size` words, ignoring case, spacing and punctuation. A
    text shorter than `size` words is one run. The hashes are the same in every process."""
    words = _WORD.findall(text.lower())
    if not words:
        return np.empty(0, dtype=np.uint64)
    known: dict[str, int] = {}
    for word in words:
        if word not in known:
            known[word] = int.from_bytes(hashlib.blake2b(word.encode("utf-8"), digest_size=8).digest(), "little")
    codes = np.array([known[word] for word in words], dtype=np.uint64)
    size = min(size, len(codes))
    total = np.zeros(len(codes) - size + 1, dtype=np.uint64)
    for offset in range(size):  # a polynomial hash, modulo 2**64
        total = total * np.uint64(_BASE) + codes[offset:offset + len(total)]
    return np.unique(total)


def overlap_share(text: str, known: np.ndarray, size: int) -> float:
    """Share of the text's distinct word runs that are in `known` (sorted and distinct)."""
    runs = shingles(text, size)
    if not len(runs) or not len(known):
        return 0.0
    at = np.minimum(np.searchsorted(known, runs), len(known) - 1)
    return float((known[at] == runs).mean())


def known_shingles(contexts: Iterable[str], size: int) -> np.ndarray:
    parts = [shingles(context, size) for context in dict.fromkeys(contexts)]
    return np.unique(np.concatenate(parts)) if parts else np.empty(0, dtype=np.uint64)


def earlier_contexts(config: dict[str, Any]) -> list[str]:
    """Every passage of the three datasets used so far, complete rather than sampled."""
    data_dir = Path(config["data_dir"])
    loaders = (_ragtruth_examples, _halu_eval_examples, _faithbench_examples)
    return [example.context for loader in loaders for example in loader(data_dir, config)]


def select(rows: Sequence[dict[str, Any]], protocol: dict[str, Any],
           known: np.ndarray) -> tuple[dict[str, list[Example]], dict[str, dict[str, Any]]]:
    """Apply the protocol's rules in order. Returns the sampled claims and the counts per source."""
    excluded = set(protocol["dataset"]["exclude_sources"])
    absent = excluded - {str(row["dataset"]) for row in rows}
    if absent:
        raise RuntimeError(f"No source is named {sorted(absent)}; the sources are "
                           f"{sorted({str(row['dataset']) for row in rows})}")
    size, limit = int(protocol["shingle_words"]), float(protocol["max_overlap"])
    shares: dict[str, float] = {}

    def share(document: str) -> float:
        if document not in shares:
            shares[document] = overlap_share(document, known, size)
        return shares[document]

    labels: dict[tuple[str, str], set[int]] = {}
    for row in rows:
        if row["label"] not in (0, 1):
            raise ValueError(f"Unexpected LLM-AggreFact label: {row['label']!r}")
        if row["dataset"] not in excluded:
            labels.setdefault((str(row["doc"]), str(row["claim"])), set()).add(int(row["label"]))

    counts: dict[str, dict[str, Any]] = {}
    kept: dict[str, list[Example]] = {}
    used: set[tuple[str, str]] = set()
    for index, row in enumerate(rows):
        source, pair = str(row["dataset"]), (str(row["doc"]), str(row["claim"]))
        count = counts.setdefault(source, {"claims": 0, "repeated_or_conflicting": 0, "too_long": 0,
                                           "overlapping": 0, "excluded_source": source in excluded})
        count["claims"] += 1
        if source in excluded:
            count["overlapping"] += share(pair[0]) >= limit  # a check that the overlap rule works
        elif pair in used or len(labels[pair]) > 1:
            count["repeated_or_conflicting"] += 1
        elif len(pair[0].split()) > int(protocol["max_doc_words"]):
            count["too_long"] += 1
        elif share(pair[0]) >= limit:
            count["overlapping"] += 1
        else:
            supported = row["label"] == 1
            kept.setdefault(source, []).append(Example(
                f"llm_aggrefact:{index}", "llm_aggrefact", protocol["dataset"]["split"], *pair, supported,
                "SUPPORTED" if supported else "OTHER", source))
        used.add(pair)

    sample: dict[str, list[Example]] = {}
    for source, examples in sorted(kept.items()):
        chosen: set[str] = set()
        for supported in (True, False):
            group = [example.example_id for example in examples if example.supported is supported]
            rng = random.Random(f"{protocol['sample_seed']}:{source}:{supported}")
            chosen.update(rng.sample(group, min(len(group), int(protocol["per_class"]))))
            counts[source]["available_supported" if supported else "available_unsupported"] = len(group)
        sample[source] = [example for example in examples if example.example_id in chosen]
    return sample, counts


def load_test(protocol_path: Path, rows: Sequence[dict[str, Any]] | None = None) -> dict[str, Any]:
    """The frozen systems' data (best.load), with LLM-AggreFact's sources as the exam sets."""
    protocol = read_protocol(protocol_path)
    data = load(Path(protocol["base"]))
    config = data["configs"]["screening"]
    known = known_shingles(earlier_contexts(config), int(protocol["shingle_words"]))
    sample, counts = select(download(protocol["dataset"]) if rows is None else rows, protocol, known)
    keys = [f"{source}:{ScoreCache.item_key(example)}" for source in sample for example in sample[source]]
    return {**data, "exam": {source: Part(examples, 1) for source, examples in sample.items()},
            "test": protocol, "test_sha256": text_sha256(protocol_path), "counts": counts,
            "sample_sha256": hashlib.sha256("\n".join(keys).encode()).hexdigest()}


# ---------------------------------------------------------------- results

def averaged(parts: dict[str, Part], min_per_class: int) -> list[str]:
    """Sources with enough claims of both classes to count in the average."""
    return [source for source, part in parts.items()
            if min(int(part.unsupported.sum()), int((~part.unsupported).sum())) >= min_per_class]


def evaluate(data: dict[str, Any]) -> dict[str, Any]:
    protocol, test = data["protocol"], data["test"]
    draws, seed = int(test["draws"]), int(test["seed"])
    paper_c = float(protocol["paper_method"]["c"])
    systems = {"system": system_scores(data, "system"), "fair_system": system_scores(data, "fair_system"),
               "paper_method": system_scores(data, "fair_system", lambda: Logistic(paper_c))}
    labels = {**{name: protocol[name]["label"] for name in systems}, "length": "Claim length only (no model)"}
    thresholds = {name: found["threshold"] for name, found in systems.items()}
    train: Part = data["train"][protocol["system"]["train_set"]]
    names = singles(protocol)
    for name in names:
        labels[name] = display_label(data["info"].get(name, {}), name)
        thresholds[name] = choose_threshold(list(train.unsupported),
                                            list(data["scores"].raw(name, train.examples)), 101)

    auroc: dict[str, dict[str, np.ndarray]] = {name: {} for name in labels}
    accuracy: dict[str, dict[str, np.ndarray]] = {name: {} for name in thresholds}
    sources: dict[str, Any] = {}
    for offset, (source, part) in enumerate(data["exam"].items()):
        y, weights = part.unsupported, passage_weights(part.passages, draws, seed + offset)
        values = {**{name: found["exam"][source] for name, found in systems.items()},
                  **{name: data["scores"].raw(name, part.examples) for name in names},
                  "length": part.words.astype(float)}
        block: dict[str, Any] = {"unsupported": int(y.sum()), "supported": int((~y).sum()),
                                 "documents": len(set(part.passages)), "rows": {}}
        if y.any() and (~y).any():
            # A resample can miss a class, which gives 0/0; those draws are left out below.
            with np.errstate(invalid="ignore", divide="ignore"):
                for name, value in values.items():
                    auroc[name][source] = weighted_auroc(value, y, weights)
                    block["rows"][name] = {"auroc": estimate(auroc[name][source])}
                    if name in thresholds:
                        accuracy[name][source] = weighted_balanced_accuracy(value >= thresholds[name], y, weights)
                        block["rows"][name]["balanced_accuracy"] = estimate(accuracy[name][source])
        sources[source] = block

    counted = averaged(data["exam"], int(test["min_per_class"]))
    if not counted:
        raise RuntimeError("No source has enough claims of both classes")
    mean = {name: np.mean([auroc[name][source] for source in counted], axis=0) for name in labels}
    out: dict[str, Any] = {
        "protocol_sha256": data["test_sha256"], "base_sha256": test["base_sha256"],
        "sample_sha256": data["sample_sha256"], "draws": draws, "labels": labels, "counts": data["counts"],
        "sources": sources, "averaged_sources": counted,
        "average": {name: {"auroc": estimate(mean[name])} for name in labels},
        "primary": {}, "secondary": {},
    }
    for name in thresholds:
        out["average"][name]["balanced_accuracy"] = estimate(
            np.mean([accuracy[name][source] for source in counted], axis=0))

    chosen = test["comparators"]
    families = {"primary": {"validation_choice": ("system", chosen["validation_choice"]),
                            "strongest_single": ("system", chosen["strongest_single"]),
                            "paper_method": ("system", "paper_method")},
                "secondary": {"fair_vs_validation_choice": ("fair_system", chosen["validation_choice"])}}
    for family, pairs in families.items():
        p_values = {}
        for key, (first, second) in pairs.items():
            difference = mean[first] - mean[second]
            finite = difference[1:][np.isfinite(difference[1:])]
            p_values[key] = bootstrap_p(finite)
            by_source = {source: estimate(auroc[first][source] - auroc[second][source]) for source in counted}
            out[family][key] = {"first": first, "second": second, **estimate(difference),
                                "draws_used": int(len(finite)), "by_source": by_source}
        for key, p in holm(p_values).items():
            out[family][key]["p_holm"] = p
    # Descriptive: the single verifier that turned out best here (chosen after seeing the results).
    out["best_single_in_hindsight"] = max(names, key=lambda name: out["average"][name]["auroc"]["value"])
    return out


def _verdict(entry: dict[str, Any]) -> str:
    if entry["p_holm"] >= 0.05:
        return "no significant difference"
    return "significantly better" if entry["value"] > 0 else "significantly worse"


def write_report(out_dir: Path, data: dict[str, Any]) -> list[Path]:
    """aggrefact_test.json (every value) and aggrefact_test.md (the summary)."""
    result = evaluate(data)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path, md_path = out_dir / "aggrefact_test.json", out_dir / "aggrefact_test.md"
    json_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    labels, average, counted, test = result["labels"], result["average"], result["averaged_sources"], data["test"]
    hindsight = result["best_single_in_hindsight"]
    claims = sum(result["sources"][s]["unsupported"] + result["sources"][s]["supported"] for s in counted)
    lines = [
        "# New test: the frozen best system on LLM-AggreFact", "",
        f"Protocol: `configs/10_aggrefact.yaml` (SHA-256 `{result['protocol_sha256'][:16]}…`, LF line endings), "
        "written before this PC could read the dataset. The systems are the ones frozen in `configs/09_best.yaml`. "
        "Nothing was fitted, tuned or chosen on LLM-AggreFact. Written by `scripts/10_aggrefact.py`.", "",
        f"**Claims:** {claims:,} from {len(counted)} sources (sample SHA-256 `{result['sample_sha256'][:16]}…`). "
        f"The main measure is the AUROC in each source, averaged over the sources. Intervals resample documents "
        f"within each source ({result['draws']:,} draws).", "",
        "## Average over sources [95% CI]", "",
        "| System or verifier | AUROC | Balanced accuracy (RAGTruth threshold) |", "| --- | ---: | ---: |",
    ]
    order = ["system", "fair_system", "paper_method",
             *sorted((n for n in labels if n not in ("system", "fair_system", "paper_method", "length")),
                     key=lambda n: -average[n]["auroc"]["value"]), "length"]
    for name in order:
        shown = f"**{labels[name]}**" if name == "system" else labels[name]
        dagger = "†" if trained_on_ragtruth(data["info"].get(name, {})) else ""
        lines.append(f"| {shown}{dagger} | {_value(average[name]['auroc'])} | "
                     f"{_value(average[name].get('balanced_accuracy'))} |")
    lines += ["", "† Trained on RAGTruth, which is left out of this test. The single verifiers are ordered by "
              f"AUROC. {labels[hindsight]} turned out best here; it is not a planned comparison, so it has no test.",
              "", "## Planned comparisons (difference in average AUROC)", "",
              "| Comparison | Difference [95% CI] | Holm p | Result |", "| --- | ---: | ---: | --- |"]
    for family in ("primary", "secondary"):
        for entry in result[family].values():
            note = " (secondary)" if family == "secondary" else ""
            lines.append(f"| {labels[entry['first']]} − {labels[entry['second']]}{note} | "
                         f"{_value(entry, signed=True)} | {entry['p_holm']:.4f} | {_verdict(entry)} |")
    shown_names = list(dict.fromkeys(["system", "fair_system", test["comparators"]["validation_choice"],
                                      test["comparators"]["strongest_single"], hindsight, "length"]))
    lines += ["", "## AUROC by source", "", "Descriptive only: there are no tests for single sources.", "",
              "| Source (unsupported + supported, documents) | " + " | ".join(labels[n] for n in shown_names) + " |",
              "| --- " + "| ---: " * len(shown_names) + "|"]
    for source, block in result["sources"].items():
        rows = block["rows"]
        cells = [f"{rows[n]['auroc']['value']:.3f}" if rows else "—" for n in shown_names]
        mark = "" if source in counted else " ‡"
        lines.append(f"| {source}{mark} ({block['unsupported']} + {block['supported']}, {block['documents']}) | "
                     + " | ".join(cells) + " |")
    if len(counted) < len(result["sources"]):
        lines += ["", f"‡ Fewer than {test['min_per_class']} claims in one class, so not in the average."]
    lines += ["", "## How the claims were chosen", "",
              "The rules were applied in the order of the columns. The sample takes up to "
              f"{test['per_class']} supported and {test['per_class']} unsupported claims per source.", "",
              "| Source | Claims | Repeated or conflicting | Over "
              f"{test['max_doc_words']:,} words | Overlaps earlier data | Left: unsupported / supported |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for source, count in sorted(result["counts"].items()):
        if count["excluded_source"]:
            lines.append(f"| {source} (excluded) | {count['claims']:,} | — | — | {count['overlapping']:,} "
                         "(check only) | — |")
        else:
            lines.append(f"| {source} | {count['claims']:,} | {count['repeated_or_conflicting']:,} | "
                         f"{count['too_long']:,} | {count['overlapping']:,} | "
                         f"{count.get('available_unsupported', 0):,} / {count.get('available_supported', 0):,} |")
    lines += ["", "## Limits", "",
              "- MiniCheck, Bespoke-MiniCheck and FactCG were published with LLM-AggreFact results, so the benchmark "
              "may have influenced their development. It is new only for this project's systems.",
              "- The claims are a balanced sample without RAGTruth or long documents, so these numbers cannot be "
              "compared with the public leaderboard.",
              "- The overlap rule compares documents with RAGTruth, HaluEval and FaithBench. It cannot show whether a "
              "verifier's own training data included some of these sources.",
              "- After this report is written, these claims are used up for tuning.", ""]
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return [md_path, json_path]
