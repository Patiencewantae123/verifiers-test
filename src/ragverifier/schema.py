from dataclasses import asdict, dataclass
from typing import Any


ERROR_TYPES = ("NUMERIC", "ENTITY", "NEGATION", "MULTI_PASSAGE", "OTHER")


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
