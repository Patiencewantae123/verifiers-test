from dataclasses import asdict, dataclass
from typing import Any


# Types an LLM tagger may assign.
ERROR_TYPES = ("NUMERIC", "ENTITY", "NEGATION", "MULTI_PASSAGE", "OTHER")
# Rule-unresolved unsupported sentences when no LLM tagger is configured.
UNRESOLVED = "UNRESOLVED"
# Columns reported in Stage 1 metrics and tables.
REPORT_TYPES = (*ERROR_TYPES, UNRESOLVED)


@dataclass(frozen=True)
class Example:
    example_id: str
    dataset: str
    split: str
    context: str
    sentence: str
    supported: bool
    error_type: str
    source_id: str = ""
    # The retrieved passages as separate strings, without the question; empty when unknown.
    passages: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def trained_on_ragtruth(info: dict[str, Any]) -> bool:
    """Verifiers whose training data includes RAGTruth, so their RAGTruth scores are not a fair
    comparison. Runs from before the explicit flag only have a note that names RAGTruth."""
    if "trained_on_ragtruth" in info:
        return bool(info["trained_on_ragtruth"])
    return "RAGTruth" in str(info.get("note") or "")


# Readable names for models whose label carries a local server tag.
_DISPLAY = (("(llama3.1:8b-ctx8k)", "(Llama-3.1-8B, local)"), (" Q4 (Ollama)", " (4-bit)"))


def display_label(info: dict[str, Any], name: str) -> str:
    label = str(info.get("label", name))
    for raw, nice in _DISPLAY:
        label = label.replace(raw, nice)
    return label
