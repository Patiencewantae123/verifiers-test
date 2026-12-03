"""Ensembles of verifiers, fitted on RAGTruth validation only and tested like any verifier.

Two pre-specified ensembles of the verifiers not trained on RAGTruth:

- top3: the three verifiers with the best validation AUROC; each score is mapped to its
  percentile among that verifier's validation scores, and the three percentiles are averaged.
- stacked: L2-regularised logistic regression on every fair verifier's logit score,
  fitted on the validation sample.
- family: the best verifier (by validation AUROC) from each model family of the paper's
  Table 2, percentile-averaged, so that the ensemble mixes kinds of model instead of five
  RAGTruth-style checkers. Added after the first two were tested on RAGTruth and HaluEval,
  so FaithBench, which none of the three was designed on, is its independent test.

Both thresholds are tuned on validation like every verifier's. Scores come from the score
cache, so nothing is recomputed. They are compared with the single verifier that has the best
validation AUROC (the one a practitioner would pick) by a paired bootstrap on each test set.
"""
import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .data import load_all
from .metrics import choose_threshold
from .robustness import (
    auroc_draws,
    balanced_accuracy_draws,
    bootstrap_p,
    interval,
    stratified_draws,
)
from .schema import display_label, trained_on_ragtruth
from .verifiers import ScoreCache, cache_identity

TEST_SETS = ("ragtruth_test", "halu_eval", "halu_eval_single", "faithbench")
SCORED_KINDS = {"hhem", "nli", "alignscore", "minicheck_encoder", "minicheck_t5", "factcg", "lettucedetect",
                "causal_judge", "ollama_minicheck"}


def _auroc(scores: np.ndarray, unsupported: np.ndarray) -> float:
    index = np.r_[np.flatnonzero(unsupported), np.flatnonzero(~unsupported)][None, :]
    return float(auroc_draws(scores, index, int(unsupported.sum()))[0])


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def load_scores(run_dir: Path) -> tuple[dict[str, Any], dict[str, dict[str, np.ndarray]], dict[str, np.ndarray]]:
    """Per set: {verifier: scores}, and the unsupported labels, for every fair local verifier."""
    config = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    result = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    sets, _ = load_all(config, Path(config["data_dir"]))
    cache = ScoreCache(Path(config.get("score_cache", "results/score_cache.sqlite3")))
    names = [name for name, settings in config["verifiers"].items()
             if result.get("status", {}).get(name, {}).get("status") == "OK"
             and settings.get("kind") in SCORED_KINDS and not trained_on_ragtruth(settings)]
    scores: dict[str, dict[str, np.ndarray]] = {}
    labels: dict[str, np.ndarray] = {}
    for dataset in ("ragtruth_validation", *TEST_SETS):
        if dataset not in sets:
            continue
        examples = sets[dataset]
        keys = [ScoreCache.item_key(example) for example in examples]
        labels[dataset] = np.array([not example.supported for example in examples])
        scores[dataset] = {}
        for name in names:
            found = cache.get(cache_identity(config["verifiers"][name]), keys)
            if len(found) == len(set(keys)):
                scores[dataset][name] = np.array([found[key] for key in keys])
    complete = [n for n in names if all(n in scores[d] for d in scores)]
    for dataset in scores:
        scores[dataset] = {n: scores[dataset][n] for n in complete}
    return {"config": config, "result": result, "verifiers": complete}, scores, labels


def fit_ensembles(scores: dict[str, dict[str, np.ndarray]], labels: dict[str, np.ndarray]) -> dict[str, Any]:
    from sklearn.linear_model import LogisticRegression

    val, y = scores["ragtruth_validation"], labels["ragtruth_validation"]
    names = sorted(val)
    val_auroc = {n: _auroc(val[n], y) for n in names}
    top3 = sorted(names, key=lambda n: -val_auroc[n])[:3]
    best_single = top3[0]

    def percentile(name: str, values: np.ndarray) -> np.ndarray:
        reference = np.sort(val[name])
        return np.searchsorted(reference, values, side="right") / len(reference)

    def top3_score(dataset: str) -> np.ndarray:
        return np.mean([percentile(n, scores[dataset][n]) for n in top3], axis=0)

    from .paper_layout import KINDS

    family = [max(members, key=lambda n: val_auroc[n])
              for _, ids in KINDS if (members := [n for n in ids if n in val_auroc])]

    def family_score(dataset: str) -> np.ndarray:
        return np.mean([percentile(n, scores[dataset][n]) for n in family], axis=0)

    features = lambda dataset: np.column_stack([_logit(scores[dataset][n]) for n in names])
    mean, std = features("ragtruth_validation").mean(axis=0), features("ragtruth_validation").std(axis=0) + 1e-9
    model = LogisticRegression(C=0.1, max_iter=2000).fit((features("ragtruth_validation") - mean) / std, y)

    def stacked_score(dataset: str) -> np.ndarray:
        return model.predict_proba((features(dataset) - mean) / std)[:, 1]

    methods = {"top3": top3_score, "stacked": stacked_score, "family": family_score,
               "best_single": lambda d: scores[d][best_single]}
    thresholds = {m: choose_threshold(list(y), list(f("ragtruth_validation")), 101) for m, f in methods.items()}
    return {"names": names, "validation_auroc": val_auroc, "top3": top3, "family": family, "best_single": best_single,
            "methods": methods, "thresholds": thresholds,
            "stacked_weights": dict(zip(names, (model.coef_[0] / std).round(4).tolist()))}


def evaluate(run_dir: Path, draws: int = 2000) -> dict[str, Any]:
    info, scores, labels = load_scores(run_dir)
    fitted = fit_ensembles(scores, labels)
    seed = int(info["config"]["seed"])
    verifier_info = info["result"].get("verifiers", {})
    out: dict[str, Any] = {
        "run": str(run_dir), "verifiers": len(fitted["names"]),
        "top3": [display_label(verifier_info.get(n, {}), n) for n in fitted["top3"]],
        "family": [display_label(verifier_info.get(n, {}), n) for n in fitted["family"]],
        "best_single": display_label(verifier_info.get(fitted["best_single"], {}), fitted["best_single"]),
        "validation_auroc": {display_label(verifier_info.get(n, {}), n): round(v, 4)
                             for n, v in fitted["validation_auroc"].items()},
        "stacked_weights": {display_label(verifier_info.get(n, {}), n): w for n, w in fitted["stacked_weights"].items()},
        "sets": {},
    }
    for offset, dataset in enumerate(d for d in TEST_SETS if d in scores):
        y = labels[dataset]
        index, positives = stratified_draws(y, draws, seed + 100 + offset)
        ordered = np.r_[np.flatnonzero(y), np.flatnonzero(~y)][None, :]
        block: dict[str, Any] = {"unsupported": int(y.sum()), "supported": int((~y).sum()), "methods": {}}
        samples = {}
        for method, score_fn in fitted["methods"].items():
            values = score_fn(dataset)
            predicted = values >= fitted["thresholds"][method]
            auc_draws = auroc_draws(values, index, positives)
            ba_draws = balanced_accuracy_draws(predicted, index, positives)
            samples[method] = (auc_draws, ba_draws)
            block["methods"][method] = {
                "auroc": float(auroc_draws(values, ordered, positives)[0]), "auroc_ci": interval(auc_draws),
                "balanced_accuracy": float(balanced_accuracy_draws(predicted, ordered, positives)[0]),
                "balanced_accuracy_ci": interval(ba_draws)}
        # The best single verifier on this test set (an oracle choice, for reference).
        oracle = max(fitted["names"], key=lambda n: _auroc(scores[dataset][n], y))
        oracle_draws = auroc_draws(scores[dataset][oracle], index, positives)
        block["oracle_single"] = {"verifier": display_label(verifier_info.get(oracle, {}), oracle),
                                  "auroc": _auroc(scores[dataset][oracle], y)}
        for method in ("top3", "stacked", "family"):
            for versus, reference in (("best_single", samples["best_single"][0]), ("oracle_single", oracle_draws)):
                difference = samples[method][0] - reference
                block["methods"][method][f"auroc_gain_vs_{versus}"] = {
                    "difference": float(np.mean(difference)), "ci": interval(difference), "p": bootstrap_p(difference)}
            difference = samples[method][1] - samples["best_single"][1]
            block["methods"][method]["ba_gain_vs_best_single"] = {
                "difference": float(np.mean(difference)), "ci": interval(difference), "p": bootstrap_p(difference)}
        out["sets"][dataset] = block
    return out
