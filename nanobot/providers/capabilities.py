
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

# Shared capability profiles.
_JSON_SCHEMA_CAPABILITIES = PlannerOutputCapabilities(
    json_mode=CapabilityStatus.UNSUPPORTED,
    json_schema=CapabilityStatus.SUPPORTED,
    strict_json_schema=CapabilityStatus.SUPPORTED,
)

_GEMINI_SCHEMA_CAPABILITIES = PlannerOutputCapabilities(
    json_mode=CapabilityStatus.UNKNOWN,
    json_schema=CapabilityStatus.SUPPORTED,
    strict_json_schema=CapabilityStatus.SUPPORTED,
)

_JSON_MODE_ONLY_CAPABILITIES = PlannerOutputCapabilities(
    json_mode=CapabilityStatus.SUPPORTED,
    json_schema=CapabilityStatus.UNSUPPORTED,
    strict_json_schema=CapabilityStatus.UNSUPPORTED,
)

_STRICT_JSON_SCHEMA_CAPABILITIES = PlannerOutputCapabilities(
    json_mode=CapabilityStatus.SUPPORTED,
    json_schema=CapabilityStatus.SUPPORTED,
    strict_json_schema=CapabilityStatus.SUPPORTED,
)

# Provider-level capability declarations.
_PLANNER_OUTPUT_PROVIDER_CAPABILITIES = {
    "anthropic": _JSON_SCHEMA_CAPABILITIES,
}
_PLANNER_OUTPUT_MODEL_RULES = {
    "gemini": (
        ("gemini-", _GEMINI_SCHEMA_CAPABILITIES),
    ),
    "openai": (
        ("gpt-4.1", _STRICT_JSON_SCHEMA_CAPABILITIES),
        ("gpt-4o", _STRICT_JSON_SCHEMA_CAPABILITIES),
        ("gpt-5", _STRICT_JSON_SCHEMA_CAPABILITIES),
        ("gpt-6", _STRICT_JSON_SCHEMA_CAPABILITIES),
        ("gpt-4", _JSON_MODE_ONLY_CAPABILITIES),
        ("gpt-3.5-turbo", _JSON_MODE_ONLY_CAPABILITIES),
    ),
}


def resolve_planner_output_capabilities(
    provider_name: str,
    model: str,
) -> PlannerOutputCapabilities | None:
    """Resolve Planner output capabilities by provider and model."""
    provider_name = provider_name.lower()
    model_name = model.lower()

    for prefix, capabilities in _PLANNER_OUTPUT_MODEL_RULES.get(
        provider_name, ()
    ):
        if model_name.startswith(prefix):
            return capabilities

    return _PLANNER_OUTPUT_PROVIDER_CAPABILITIES.get(provider_name)