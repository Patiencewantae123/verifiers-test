"""The best system the Stage 1 verifiers allow, tested on sentences no ensemble was tested on.

configs/09_best.yaml holds the frozen protocol. In short:

- Design used RAGTruth validation and the screening samples. The exam is the confirmatory
  sentences outside the screening samples, minus exact copies of screening sentences.
- The system is a logistic regression with non-negative weights on the verifiers' scores. No
  exam label is used to fit it or to choose its threshold.
- Sentences are grouped by the text of their passage, not by source_id. FaithBench's
  source_id is one summary, and up to ten summaries share a passage, so splitting by
  source_id would put one passage on both sides. Intervals resample passages too.

The report also checks whether sentence length separates the classes of each evaluation set,
because a set where it does can reward a detector that only notices length.

Added after the exam, and labelled post hoc in the report: the length checks in
POSTHOC_MATCHING. The planned check also pairs a QA answer with a dialogue reply, which mixes
differences between tasks into the result; pairing within a task reverses the sign of the
HaluEval change. The exam's systems, thresholds, AUROCs and tests were not changed.
"""
import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .data import load_all
from .metrics import choose_threshold
from .robustness import LEXICAL, bootstrap_p, holm, interval, load_predictions, novelty, ragtruth_metadata
from .schema import Example, display_label, trained_on_ragtruth
from .verifiers import ScoreCache, cache_identity

SHORT = {"ragtruth_test": "RAGTruth test", "halu_eval_single": "HaluEval (exact labels)",
         "faithbench": "FaithBench"}
# Length matching added after the exam: {name: (largest difference in words, same task only)}.
POSTHOC_MATCHING = {"any_task_exact": (0, False), "same_task": (1, True), "same_task_exact": (0, True)}


# ---------------------------------------------------------------- data

def passage_key(example: Example) -> str:
    """Identifies the evidence text. A QA context starts with its question, which is dropped so
    that two questions about one passage fall in the same group."""
    head, separator, body = example.context.partition("\n\n")
    text = body if separator and head.startswith("Question:") else example.context
    return hashlib.sha1(" ".join(text.lower().split()).encode("utf-8")).hexdigest()


def fold_of(passage: str, folds: int) -> int:
    return int(hashlib.sha1(f"fold:{passage}".encode()).hexdigest()[:8], 16) % folds


def words_of(examples: list[Example]) -> np.ndarray:
    return np.array([len(example.sentence.split()) for example in examples])


def exam_sentences(screening: list[Example], confirm: list[Example]) -> list[Example]:
    """Confirmatory sentences that are neither in the screening sample nor exact copies of one there."""
    ids = {example.example_id for example in screening}
    pairs = {(example.context, example.sentence) for example in screening}
    return [example for example in confirm
            if example.example_id not in ids and (example.context, example.sentence) not in pairs]


class Part:
    """Some sentences with their labels, passages and folds; verifier scores come from the cache."""

    def __init__(self, examples: list[Example], folds: int) -> None:
        self.examples = examples
        self.unsupported = np.array([not example.supported for example in examples])
        self.passages = np.array([passage_key(example) for example in examples])
        self.folds = np.array([fold_of(passage, folds) for passage in self.passages])
        self.words = words_of(examples)


class Scores:
    def __init__(self, settings: dict[str, dict[str, Any]], cache: ScoreCache, clip: float) -> None:
        self.settings, self.cache, self.clip = settings, cache, clip

    def missing(self, name: str, examples: list[Example]) -> int:
        keys = [ScoreCache.item_key(example) for example in examples]
        found = self.cache.get(cache_identity(self.settings[name]), keys)
        return sum(key not in found for key in set(keys))

    def raw(self, name: str, examples: list[Example]) -> np.ndarray:
        keys = [ScoreCache.item_key(example) for example in examples]
        found = self.cache.get(cache_identity(self.settings[name]), keys)
        absent = sum(key not in found for key in keys)
        if absent:
            raise RuntimeError(f"{name}: {absent:,} of {len(keys):,} sentences have no score; "
                               "run `py scripts/09_best.py --score` first")
        return np.array([found[key] for key in keys])

    def features(self, names: list[str], examples: list[Example]) -> np.ndarray:
        values = np.clip(np.column_stack([self.raw(name, examples) for name in names]), self.clip, 1 - self.clip)
        return np.log(values / (1 - values))


# ---------------------------------------------------------------- combiners

class NonNegativeLogistic:
    """L2-regularised logistic regression on standardised features, with weights that cannot be
    negative: a higher unsupported score from one verifier never makes a sentence look better."""

    def __init__(self, c: float) -> None:
        self.c = c

    def fit(self, x: np.ndarray, unsupported: np.ndarray) -> "NonNegativeLogistic":
        from scipy.optimize import minimize
        from scipy.special import expit

        self.mean, self.std = x.mean(axis=0), x.std(axis=0) + 1e-9
        z, sign = (x - self.mean) / self.std, np.where(unsupported, 1.0, -1.0)

        def loss(beta: np.ndarray) -> tuple[float, np.ndarray]:
            margin = sign * (z @ beta[:-1] + beta[-1])
            pull = sign * expit(-margin)  # d(loss)/d(score) is minus this
            return (self.c * np.logaddexp(0, -margin).sum() + 0.5 * beta[:-1] @ beta[:-1],
                    np.r_[beta[:-1] - self.c * (z.T @ pull), -self.c * pull.sum()])

        found = minimize(loss, np.zeros(z.shape[1] + 1), jac=True, method="L-BFGS-B",
                         bounds=[(0, None)] * z.shape[1] + [(None, None)])
        self.weights, self.bias = found.x[:-1], found.x[-1]
        return self

    def score(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / self.std @ self.weights + self.bias


class Logistic:
    """The paper's stacking method (ensemble.fit_ensembles): unconstrained weights."""

    def __init__(self, c: float) -> None:
        self.c = c

    def fit(self, x: np.ndarray, unsupported: np.ndarray) -> "Logistic":
        from sklearn.linear_model import LogisticRegression

        self.mean, self.std = x.mean(axis=0), x.std(axis=0) + 1e-9
        self.model = LogisticRegression(C=self.c, max_iter=5000).fit((x - self.mean) / self.std, unsupported)
        return self

    def score(self, x: np.ndarray) -> np.ndarray:
        return self.model.decision_function((x - self.mean) / self.std)


def crossfit(make: Callable[[], Any], train_x: np.ndarray, train_y: np.ndarray, train_folds: np.ndarray,
             x: np.ndarray, folds: np.ndarray) -> np.ndarray:
    """Score each row of x with a model fitted only on training rows from the other folds."""
    out = np.empty(len(x))
    for fold in np.unique(folds):
        fit = train_folds != fold
        out[folds == fold] = make().fit(train_x[fit], train_y[fit]).score(x[folds == fold])
    return out


# ---------------------------------------------------------------- measures

def passage_weights(passages: np.ndarray, draws: int, seed: int) -> np.ndarray:
    """(1 + draws) x sentences: row 0 is the sample itself; the others count how often each
    sentence's passage was drawn when passages are resampled with replacement."""
    unique, inverse = np.unique(passages, return_inverse=True)
    counts = np.random.default_rng(seed).multinomial(len(unique), np.full(len(unique), 1 / len(unique)), size=draws)
    return np.vstack([np.ones(len(passages)), counts[:, inverse]]).astype(float)


def weighted_auroc(scores: np.ndarray, unsupported: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """AUROC for every row of weights; tied scores count one half."""
    order = np.argsort(scores, kind="stable")
    starts = np.flatnonzero(np.r_[True, np.diff(scores[order]) != 0])
    positive = np.add.reduceat(weights[:, order] * unsupported[order], starts, axis=1)
    negative = np.add.reduceat(weights[:, order] * ~unsupported[order], starts, axis=1)
    below = np.cumsum(negative, axis=1) - negative
    return (positive * (below + negative / 2)).sum(axis=1) / (positive.sum(axis=1) * negative.sum(axis=1))


def weighted_balanced_accuracy(predicted: np.ndarray, unsupported: np.ndarray, weights: np.ndarray) -> np.ndarray:
    recall = weights @ (unsupported & predicted) / (weights @ unsupported)
    specificity = weights @ (~unsupported & ~predicted) / (weights @ ~unsupported)
    return (recall + specificity) / 2


def matched_auroc(scores: np.ndarray, unsupported: np.ndarray, words: np.ndarray, weights: np.ndarray,
                  tolerance: int, groups: np.ndarray | None = None) -> tuple[np.ndarray, int]:
    """AUROC over only the (unsupported, supported) pairs whose word counts differ by at most
    `tolerance` (and that share a group, if given), for every row of weights, and the number of
    such pairs. Only tolerance 0 removes length completely: one word still separates 1 from 2."""
    first, second = scores[unsupported], scores[~unsupported]
    kept = np.abs(words[unsupported][:, None] - words[~unsupported][None, :]) <= tolerance
    if groups is not None:
        kept &= groups[unsupported][:, None] == groups[~unsupported][None, :]
    pairs = kept.astype(float)
    wins = pairs * ((first[:, None] > second[None, :]) + 0.5 * (first[:, None] == second[None, :]))
    left, right = weights[:, unsupported], weights[:, ~unsupported]
    total = ((left @ pairs) * right).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return ((left @ wins) * right).sum(axis=1) / total, int(pairs.sum())


def estimate(values: np.ndarray) -> dict[str, Any]:
    """Row 0 is the sample's value; the other rows are the resamples."""
    finite = values[1:][np.isfinite(values[1:])]
    return {"value": float(values[0]), "ci": interval(finite) if len(finite) else [None, None]}


# ---------------------------------------------------------------- protocol

def load(protocol_path: Path) -> dict[str, Any]:
    protocol = yaml.safe_load(protocol_path.read_text(encoding="utf-8"))
    runs = {key: Path(protocol[key]) for key in ("screening", "confirm")}
    configs = {key: yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8")) for key, run in runs.items()}
    samples = {key: load_all(config, Path(config["data_dir"]))[0] for key, config in configs.items()}
    info = json.loads((runs["screening"] / "metrics.json").read_text(encoding="utf-8"))["verifiers"]
    folds = int(protocol["system"]["folds"])
    scores = Scores(configs["screening"]["verifiers"],
                    ScoreCache(Path(configs["screening"].get("score_cache", "results/score_cache.sqlite3"))),
                    float(protocol["clip"]))
    return {
        "protocol": protocol, "runs": runs, "configs": configs, "samples": samples, "info": info, "scores": scores,
        "sha256": hashlib.sha256(protocol_path.read_bytes()).hexdigest(),
        "exam": {name: Part(exam_sentences(samples["screening"][name], samples["confirm"][name]), folds)
                 for name in protocol["exam_sets"]},
        # The system learns from screening sentences only; the fair system from validation.
        "train": {"ragtruth_test": Part(samples["screening"]["ragtruth_test"], folds),
                  "ragtruth_validation": Part(samples["confirm"]["ragtruth_validation"], folds)},
    }


def tasks_of(data: dict[str, Any], dataset: str, examples: list[Example]) -> np.ndarray:
    """Each sentence's task in RAGTruth and HaluEval; FaithBench has only one."""
    if dataset == "halu_eval_single":
        return np.array([example.source_id.split(":")[0] for example in examples])
    if dataset == "ragtruth_test":
        if "ragtruth_meta" not in data:
            data["ragtruth_meta"] = ragtruth_metadata(Path(data["configs"]["screening"]["data_dir"]))
        return np.array([data["ragtruth_meta"][example.example_id]["task"] for example in examples])
    return np.array([dataset] * len(examples))


def singles(protocol: dict[str, Any]) -> list[str]:
    """Every verifier the exam needs, each also reported on its own."""
    chosen = protocol["comparators"]
    return list(dict.fromkeys([*protocol["system"]["verifiers"], *protocol["fair_system"]["verifiers"],
                               chosen["validation_choice"], *chosen["strongest_single"].values()]))


def score_missing(data: dict[str, Any]) -> dict[str, int]:
    """Compute the scores the exam needs and the cache lacks. Labels are not read."""
    from .baselines import score_examples
    from .verifiers import release

    scores: Scores = data["scores"]
    computed: dict[str, int] = {}
    parts = {**data["exam"], **{f"train:{name}": part for name, part in data["train"].items()}}
    for name in singles(data["protocol"]):
        for label, part in parts.items():
            if label == "train:ragtruth_validation" and name not in data["protocol"]["fair_system"]["verifiers"]:
                continue
            if scores.missing(name, part.examples):
                # A label of its own keeps these speeds out of the published run-time table.
                _, timing = score_examples(name, scores.settings[name], part.examples, None, scores.cache,
                                           f"exam:{label}")
                computed[name] = computed.get(name, 0) + timing["computed_sentences"]
        release(name)
    return computed


def system_scores(data: dict[str, Any], key: str, make: Callable[[], Any] | None = None) -> dict[str, Any]:
    """Fit one combiner as the protocol says and score every exam set."""
    settings = data["protocol"][key]
    names = settings["verifiers"]
    make = make or (lambda: NonNegativeLogistic(float(settings["c"])))
    train: Part = data["train"][settings["train_set"]]
    features = data["scores"].features
    x = features(names, train.examples)
    out_of_fold = crossfit(make, x, train.unsupported, train.folds, x, train.folds)
    model = make().fit(x, train.unsupported)
    exam = {}
    for dataset, part in data["exam"].items():
        exam_x = features(names, part.examples)
        exam[dataset] = (crossfit(make, x, train.unsupported, train.folds, exam_x, part.folds)
                         if dataset == settings["train_set"] else model.score(exam_x))
    return {"exam": exam, "model": model,
            "threshold": choose_threshold(list(train.unsupported), list(out_of_fold), 101)}


def evaluate(data: dict[str, Any]) -> dict[str, Any]:
    protocol = data["protocol"]
    draws, seed = int(protocol["draws"]), int(protocol["seed"])
    tolerance = int(protocol["length_tolerance"])
    best, fair = system_scores(data, "system"), system_scores(data, "fair_system")
    paper_c = float(protocol["paper_method"]["c"])
    paper = system_scores(data, "fair_system", lambda: Logistic(paper_c))
    labels = {"system": protocol["system"]["label"], "fair_system": protocol["fair_system"]["label"],
              "paper_method": protocol["paper_method"]["label"], "length": "Sentence length only (no model)"}
    train: Part = data["train"][protocol["system"]["train_set"]]
    single_thresholds = {}
    for name in singles(protocol):
        labels[name] = display_label(data["info"].get(name, {}), name)
        single_thresholds[name] = choose_threshold(list(train.unsupported),
                                                   list(data["scores"].raw(name, train.examples)), 101)

    out: dict[str, Any] = {
        "protocol_sha256": data["sha256"], "draws": draws, "labels": labels,
        "weights": dict(zip(protocol["system"]["verifiers"], best["model"].weights.round(4).tolist())),
        "sets": {}, "primary": {}, "secondary": {},
    }
    differences: dict[str, dict[str, np.ndarray]] = {"primary": {}, "secondary": {}}
    for offset, (dataset, part) in enumerate(data["exam"].items()):
        y, weights = part.unsupported, passage_weights(part.passages, draws, seed + offset)
        values = {"system": best["exam"][dataset], "fair_system": fair["exam"][dataset],
                  "paper_method": paper["exam"][dataset],
                  **{name: data["scores"].raw(name, part.examples) for name in singles(protocol)},
                  "length": part.words.astype(float)}
        thresholds = {"system": best["threshold"], "fair_system": fair["threshold"],
                      "paper_method": paper["threshold"], **single_thresholds}
        auroc = {name: weighted_auroc(value, y, weights) for name, value in values.items()}
        block: dict[str, Any] = {
            "unsupported": int(y.sum()), "supported": int((~y).sum()),
            "passages": int(len(set(part.passages))),
            "median_words": {"unsupported": float(np.median(part.words[y])),
                             "supported": float(np.median(part.words[~y]))},
            "rows": {},
        }
        task = tasks_of(data, dataset, part.examples)
        for name, value in values.items():
            matched, pairs = matched_auroc(value, y, part.words, weights, tolerance)
            same_task, block["same_task_exact_pairs"] = matched_auroc(value, y, part.words, weights, 0, task)
            row = {"auroc": estimate(auroc[name]), "length_matched_auroc": estimate(matched),
                   "posthoc_same_task_exact_length_auroc": estimate(same_task)}
            if name in thresholds:
                row["balanced_accuracy"] = estimate(
                    weighted_balanced_accuracy(value >= thresholds[name], y, weights))
            block["rows"][name] = row
            block["length_matched_pairs"] = pairs
        # Passages that no design sentence came from (none for FaithBench).
        seen = set(Part(data["samples"]["screening"][dataset], 1).passages)
        new = np.array([passage not in seen for passage in part.passages])
        block["new_passage_sentences"] = int(new.sum())
        if y[new].any() and (~y[new]).any():
            block["new_passages_auroc"] = {
                name: float(weighted_auroc(values[name][new], y[new], np.ones((1, int(new.sum()))))[0])
                for name in ("system", protocol["comparators"]["validation_choice"],
                             protocol["comparators"]["strongest_single"][dataset])}
        out["sets"][dataset] = block

        chosen = protocol["comparators"]
        tests = {"primary": {"validation_choice": ("system", chosen["validation_choice"]),
                             "strongest_single": ("system", chosen["strongest_single"][dataset]),
                             "paper_method": ("system", "paper_method")},
                 "secondary": {"fair_vs_validation_choice": ("fair_system", chosen["validation_choice"])}}
        for family, pairs_of in tests.items():
            for test, (first, second) in pairs_of.items():
                difference = auroc[first] - auroc[second]
                differences[family][f"{test}|{dataset}"] = difference
                out[family].setdefault(test, {})[dataset] = {"first": first, "second": second, **estimate(difference)}
    for family, found in differences.items():
        adjusted = holm({key: bootstrap_p(value[1:]) for key, value in found.items()})
        for key, p in adjusted.items():
            test, dataset = key.split("|")
            out[family][test][dataset]["p_holm"] = p
        out[f"{family}_tests"] = len(found)
    return out


def length_check(data: dict[str, Any]) -> dict[str, Any]:
    """Does sentence length separate the classes, and does the fair verifiers' mean AUROC change
    from RAGTruth survive when only same-length sentences are compared? Screening run."""
    protocol = data["protocol"]
    draws, seed, tolerance = int(protocol["draws"]), int(protocol["seed"]), int(protocol["length_tolerance"])
    predictions = load_predictions(data["runs"]["screening"])
    fair = [name for name in predictions["ragtruth_test"]
            if name != LEXICAL and not trained_on_ragtruth(data["info"].get(name, {}))]
    out: dict[str, Any] = {"fair_verifiers": len(fair), "sets": {}, "change_from_ragtruth": {}}
    mean: dict[str, dict[str, np.ndarray]] = {}
    posthoc: dict[str, dict[str, np.ndarray]] = {variant: {} for variant in POSTHOC_MATCHING}
    out["posthoc"] = {variant: {"sets": {}, "change_from_ragtruth": {}} for variant in POSTHOC_MATCHING}
    for offset, dataset in enumerate(protocol["exam_sets"]):
        by_id = {example.example_id: example for example in data["samples"]["screening"][dataset]}
        entries = predictions[dataset]
        reference = next(iter(entries.values()))
        part = Part([by_id[example_id] for example_id in reference["ids"]], 1)
        y, weights = part.unsupported, passage_weights(part.passages, draws, seed + 50 + offset)
        matched = [matched_auroc(entries[name]["score"], y, part.words, weights, tolerance) for name in fair]
        mean[dataset] = {
            "plain": np.mean([weighted_auroc(entries[name]["score"], y, weights) for name in fair], axis=0),
            "length_matched": np.mean([value for value, _ in matched], axis=0),
        }
        block = {"length_only_auroc": estimate(weighted_auroc(part.words.astype(float), y, weights)),
                 "pairs": matched[0][1], "all_pairs": int(y.sum() * (~y).sum()),
                 "mean_fair_auroc": {kind: estimate(value) for kind, value in mean[dataset].items()}}
        task = tasks_of(data, dataset, part.examples)
        by_length, _ = matched_auroc(part.words.astype(float), y, part.words, weights, tolerance)
        block["length_only_auroc_matched"] = estimate(by_length)
        for variant, (words_apart, same_task) in POSTHOC_MATCHING.items():
            groups = task if same_task else None
            found = [matched_auroc(entries[name]["score"], y, part.words, weights, words_apart, groups)
                     for name in fair]
            posthoc[variant][dataset] = np.mean([value for value, _ in found], axis=0)
            by_length, _ = matched_auroc(part.words.astype(float), y, part.words, weights, words_apart, groups)
            out["posthoc"][variant]["sets"][dataset] = {
                "pairs": found[0][1], "length_only_auroc": estimate(by_length),
                "mean_fair_auroc": estimate(posthoc[variant][dataset])}
        if dataset == "halu_eval_single":
            block["by_task"] = {}
            for name in sorted(set(task)):
                rows = task == name
                if min(y[rows].sum(), (~y[rows]).sum()) < 20:
                    continue
                one = np.ones((1, int(rows.sum())))
                block["by_task"][name] = {
                    "sentences": int(rows.sum()),
                    "median_words": {"unsupported": float(np.median(part.words[rows & y])),
                                     "supported": float(np.median(part.words[rows & ~y]))},
                    "length_only_auroc": float(weighted_auroc(part.words[rows].astype(float), y[rows], one)[0]),
                    "mean_fair_auroc": float(np.mean([weighted_auroc(entries[v]["score"][rows], y[rows], one)[0]
                                                      for v in fair])),
                }
        out["sets"][dataset] = block
    for dataset in protocol["exam_sets"][1:]:
        out["change_from_ragtruth"][dataset] = {
            kind: estimate(mean[dataset][kind] - mean["ragtruth_test"][kind]) for kind in ("plain", "length_matched")}
        for variant, values in posthoc.items():
            out["posthoc"][variant]["change_from_ragtruth"][dataset] = estimate(
                values[dataset] - values["ragtruth_test"])
    return out


def faithbench_by_passage(data: dict[str, Any]) -> dict[str, Any]:
    """FactCG minus the word-overlap baseline on the confirmatory FaithBench sample, a comparison
    the paper tests by resampling sentences, with whole passages resampled instead."""
    protocol = data["protocol"]
    examples = data["samples"]["confirm"]["faithbench"]
    part = Part(examples, 1)
    weights = passage_weights(part.passages, int(protocol["draws"]), int(protocol["seed"]) + 90)
    overlap = np.array([novelty(example.sentence, example.context) for example in examples])
    difference = (weighted_auroc(data["scores"].raw("factcg", examples), part.unsupported, weights)
                  - weighted_auroc(overlap, part.unsupported, weights))
    return {"sentences": len(examples), "passages": int(len(set(part.passages))),
            **estimate(difference), "p": bootstrap_p(difference[1:])}


# ---------------------------------------------------------------- report

def _value(entry: dict[str, Any] | None, signed: bool = False) -> str:
    if not entry or entry["ci"][0] is None:
        return "—"
    f = (lambda v: f"{v:+.3f}") if signed else (lambda v: f"{v:.3f}")
    return f"{f(entry['value'])} [{f(entry['ci'][0])}, {f(entry['ci'][1])}]"


def _test(entry: dict[str, Any]) -> str:
    return _value(entry, signed=True) + ("" if entry["p_holm"] < 0.05 else " (n.s.)")


def write_report(out_dir: Path, data: dict[str, Any]) -> list[Path]:
    """best_system.json (every value) and best_system.md (the summary)."""
    result = {"exam": evaluate(data), "length": length_check(data), "faithbench": faithbench_by_passage(data)}
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path, md_path = out_dir / "best_system.json", out_dir / "best_system.md"
    json_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    exam, length, protocol = result["exam"], result["length"], data["protocol"]
    sets, labels = list(exam["sets"]), exam["labels"]
    header = "| " + " | ".join(SHORT[d] for d in sets) + " |"
    rule = "| ---: " * len(sets) + "|"
    lines = [
        "# Best system: one exam on sentences no ensemble had been tested on",
        "",
        f"Protocol: `configs/09_best.yaml` (SHA-256 `{exam['protocol_sha256'][:16]}…`), written before any ensemble "
        "was scored on these sentences. Written by `scripts/09_best.py`.",
        "",
        "**System.** " + ", ".join(labels[name] for name in protocol["system"]["verifiers"]) + ", combined by a "
        "logistic regression with non-negative weights on their logit scores. It uses no text features. It is "
        f"fitted on {len(data['train'][protocol['system']['train_set']].examples)} RAGTruth test sentences from the "
        "screening sample: for the RAGTruth exam it is cross-fitted by passage, and the other two exams use no "
        "labels from their domain.",
        "",
        "**Not a \"fair\" system in the paper's sense.** LettuceDetect was trained on RAGTruth's train split, so "
        "the RAGTruth result is in-domain. Their model cards list no HaluEval or FaithBench training data. The "
        "fair system leaves both out.",
        "",
        "**Exam sentences:** " + "; ".join(
            f"{SHORT[d]} {exam['sets'][d]['unsupported']:,} unsupported + {exam['sets'][d]['supported']:,} supported "
            f"from {exam['sets'][d]['passages']:,} passages" for d in sets)
        + ". None is in the screening samples or copies a sentence there. Intervals resample passages "
        f"({exam['draws']:,} draws).",
        "",
        "## AUROC [95% CI]",
        "", "| System or verifier " + header, "| --- " + rule,
    ]
    order = ["system", "fair_system", "paper_method",
             *sorted((n for n in labels if n not in ("system", "fair_system", "paper_method", "length")),
                     key=lambda n: -np.mean([exam["sets"][d]["rows"][n]["auroc"]["value"] for d in sets])), "length"]
    for name in order:
        shown = f"**{labels[name]}**" if name == "system" else labels[name]
        dagger = "†" if name in data["info"] and trained_on_ragtruth(data["info"][name]) else ""
        lines.append(f"| {shown}{dagger} | "
                     + " | ".join(_value(exam["sets"][d]["rows"][name]["auroc"]) for d in sets) + " |")
    lines += ["", "† Trained on RAGTruth. Single verifiers are ordered by their mean AUROC over the three exams.",
              "", "## Planned comparisons (AUROC difference)", "",
              f"{exam['primary_tests']} primary tests and {exam['secondary_tests']} secondary ones, Holm-corrected "
              "within each family. n.s. = not significant (p ≥ 0.05 after correction).",
              "", "| Comparison " + header, "| --- " + rule]
    strongest = protocol["comparators"]["strongest_single"]
    names = {"validation_choice": f"System − {labels[protocol['comparators']['validation_choice']]} (validation choice)",
             "strongest_single": "System − strongest single verifier on the design data ("
                                 + ", ".join(f"{labels[strongest[d]]}" for d in sets) + ", in column order)",
             "paper_method": f"System − {labels['paper_method']}",
             "fair_vs_validation_choice": f"Secondary: fair system − {labels[protocol['comparators']['validation_choice']]}"}
    for family in ("primary", "secondary"):
        for test, per_set in exam[family].items():
            lines.append(f"| {names[test]} | " + " | ".join(_test(per_set[d]) for d in sets) + " |")
    lines += ["", "## Balanced accuracy [95% CI]", "",
              "Thresholds come from each system's own out-of-fold training scores and, for single verifiers, from "
              "the system's training sentences. No exam label is used.",
              "", "| System or verifier " + header, "| --- " + rule]
    for name in order:
        if name != "length":
            lines.append(f"| {labels[name]} | " + " | ".join(
                _value(exam["sets"][d]["rows"][name].get("balanced_accuracy")) for d in sets) + " |")
    lines += ["", "**Sensitivity: passages that no design sentence came from** (AUROC; FaithBench has none, because "
              "all its exam passages also appear in the screening sample):", ""]
    for d in sets:
        block = exam["sets"][d]
        if "new_passages_auroc" in block:
            lines.append(f"- {SHORT[d]}, {block['new_passage_sentences']:,} sentences: " + "; ".join(
                f"{labels[name]} {value:.3f}" for name, value in block["new_passages_auroc"].items()) + ".")
    lines += ["", "**System weights** (per standard deviation of each verifier's logit score): " + "; ".join(
        f"{labels[name]} {value:.2f}" for name, value in sorted(exam["weights"].items(), key=lambda item: -item[1])) + ".",
        "", "## Length check", "",
        "Can sentence length alone separate the classes? The first table uses the exam sentences.",
        "", "| Exam sentences " + header, "| --- " + rule,
        "| Median words, unsupported / supported | " + " | ".join(
            "{unsupported:.0f} / {supported:.0f}".format(**exam["sets"][d]["median_words"]) for d in sets) + " |",
        "| Sentence length only (AUROC) | " + " | ".join(
            _value(exam["sets"][d]["rows"]["length"]["auroc"]) for d in sets) + " |"]
    halu = length["sets"]["halu_eval_single"]
    if halu["by_task"]:
        lines += ["", "Exact-label HaluEval by task (screening sample):", "",
                  "| Task | Sentences | Median words, unsupported / supported | Length only (AUROC) | "
                  f"Mean AUROC of the {length['fair_verifiers']} fair verifiers |",
                  "| --- | ---: | ---: | ---: | ---: |"]
        for task, row in halu["by_task"].items():
            lines.append(f"| {task} | {row['sentences']} | {row['median_words']['unsupported']:.0f} / "
                         f"{row['median_words']['supported']:.0f} | {row['length_only_auroc']:.3f} | "
                         f"{row['mean_fair_auroc']:.3f} |")
    mixed = 1 - length["posthoc"]["same_task"]["sets"]["halu_eval_single"]["pairs"] / halu["pairs"]
    lines += ["", "### Does length change the comparison with RAGTruth?", "",
              f"The table shows the mean AUROC of the {length['fair_verifiers']} fair verifiers on the screening "
              "sample, minus the same mean on RAGTruth. Length-matched AUROC compares only unsupported and "
              "supported sentences of similar length. The planned version allowed a difference of "
              f"{protocol['length_tolerance']} word and paired sentences from any task. Two problems with it were "
              "found after the exam, both on exact-label HaluEval:", "",
              f"- It mixes tasks: {mixed:.0%} of its screening pairs join sentences from different tasks, such as "
              "a QA answer with a dialogue reply.",
              "- It leaves some length signal. Length alone still scores "
              f"{halu['length_only_auroc_matched']['value']:.3f} on its screening pairs, because many answers are "
              "so short that one word still matters.",
              "", "The last three rows were therefore added **after the exam (post hoc)**.", "",
              "| Pairs compared | HaluEval (exact labels) | FaithBench |", "| --- | ---: | ---: |"]
    change = length["change_from_ragtruth"]
    table = [("All pairs (the paper's comparison)", {d: change[d]["plain"] for d in sets[1:]}),
             ("Within 1 word, any task (planned)", {d: change[d]["length_matched"] for d in sets[1:]}),
             *((shown, length["posthoc"][variant]["change_from_ragtruth"]) for variant, shown in (
                 ("any_task_exact", "Same length, any task (post hoc)"),
                 ("same_task", "Within 1 word, same task (post hoc)"),
                 ("same_task_exact", "Same length, same task (post hoc)")))]
    for shown, values in table:
        lines.append(f"| {shown} | " + " | ".join(_value(values[d], signed=True) for d in sets[1:]) + " |")
    lines += ["", "- **HaluEval:** the sign depends on whether pairs may mix tasks. This check therefore does not "
              "show that length hides a drop, and it does not contradict the paper's all-pairs result.",
              "- **FaithBench:** the drop stays under every way of pairing.",
              "- **Length is still a problem for exact-label HaluEval.** On the exam sentences, length alone beats "
              "every verifier and system in this report. Results on this set should be shown beside a length-only "
              "baseline, and its labels should not be used to train or tune a detector.",
              "", "### Length-matched AUROC on the exam sentences", "",
              "\"Planned\" allows a difference of 1 word and pairs any tasks. \"Same task\" is post hoc: it needs "
              "the same task and the same length. Point values only; the intervals are in `best_system.json`. Pairs: "
              + "; ".join(f"{SHORT[d]} {exam['sets'][d]['length_matched_pairs']:,} planned and "
                          f"{exam['sets'][d]['same_task_exact_pairs']:,} same task" for d in sets) + ".",
              "", "| System or verifier | " + " | ".join(
                  f"{SHORT[d]}: {kind}" for d in sets for kind in ("planned", "same task")) + " |",
              "| --- " + "| ---: " * (2 * len(sets)) + "|"]
    for name in order:
        rows = [exam["sets"][d]["rows"][name] for d in sets]
        lines.append(f"| {labels[name]} | " + " | ".join(
            f"{row[key]['value']:.3f}" for row in rows
            for key in ("length_matched_auroc", "posthoc_same_task_exact_length_auroc")) + " |")
    check = result["faithbench"]
    lines += ["", "## FaithBench intervals by passage", "",
              f"The confirmatory FaithBench sample has {check['sentences']:,} sentences but only {check['passages']} "
              "passages, so its sentences are not independent. FactCG − word-overlap baseline, the paper's "
              f"comparison, is {_value(check, signed=True)} (p = {check['p']:.3f}, not corrected) when whole passages "
              "are resampled.",
              ""]
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return [json_path, md_path]
