from copy import deepcopy
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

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
class PlannerOutputAPICapabilities:
    """Planner output capabilities grouped by request API."""

    chat_completions: PlannerOutputCapabilities = field(
        default_factory=PlannerOutputCapabilities
    )
    responses: PlannerOutputCapabilities = field(
        default_factory=PlannerOutputCapabilities
    )
    anthropic_messages: PlannerOutputCapabilities = field(
        default_factory=PlannerOutputCapabilities
    )

    def for_api(self, request_api: str) -> PlannerOutputCapabilities:
        """Return capabilities for one request API."""
        if request_api not in {
            "chat_completions",
            "responses",
            "anthropic_messages",
        }:
            raise ValueError(f"Unsupported request API: {request_api}")
        return getattr(self, request_api)

@dataclass(frozen=True)
class PlannerOutputRequest:
    format: str = "json"
    json_schema: dict[str, Any] | None = None

def adapt_planner_output_schema(
    provider_name: str,
    schema: dict[str, Any],
    unsupported_keywords: tuple[str, ...] | set[str] | None = None,
) -> dict[str, Any]:
    """Remove only schema keywords declared unsupported by this provider.

    The optional provider-name defaults preserve backwards compatibility for
    callers outside the registry. ProviderSpec declarations take precedence.
    """
    provider_name = provider_name.lower()
    if unsupported_keywords is None:
        if provider_name in {"openai", "anthropic"}:
            unsupported_keywords = ("minLength", "maxLength")
        elif provider_name == "gemini":
            unsupported_keywords = ("minLength", "maxLength", "pattern")
        else:
            unsupported_keywords = ()

    unsupported = set(unsupported_keywords)
    adapted_schema = deepcopy(schema)

    def remove_unsupported(node: Any) -> None:
        if isinstance(node, dict):
            for keyword in unsupported:
                node.pop(keyword, None)

            for value in node.values():
                remove_unsupported(value)

        elif isinstance(node, list):
            for item in node:
                remove_unsupported(item)

    remove_unsupported(adapted_schema)
    return adapted_schema
