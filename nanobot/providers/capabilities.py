
from dataclasses import dataclass
from enum import Enum
from typing import Any


class CapabilityStatus(str, Enum):
    """Status of a model capability."""
    SUPPORTED = "supported"
    UNSUPPORTED = "unsupported"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class PlannerOutputCapabilities:
    """Output capabilities available to the Planner."""
    json_mode: CapabilityStatus = CapabilityStatus.UNKNOWN
    json_schema: CapabilityStatus = CapabilityStatus.UNKNOWN
    strict_json_schema: CapabilityStatus = CapabilityStatus.UNKNOWN

@dataclass(frozen=True)
class PlannerOutputRequest:
    format: str = "json"
    json_schema: dict[str, Any] | None = None