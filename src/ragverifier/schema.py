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

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
