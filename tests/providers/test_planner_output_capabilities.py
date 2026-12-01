
from dataclasses import replace

from nanobot.providers.capabilities import (
    CapabilityStatus,
    PlannerOutputCapabilities,
)
from nanobot.providers.registry import PROVIDERS


def _provider(name: str):
    return next(spec for spec in PROVIDERS if spec.name == name)


def test_anthropic_default_capabilities_are_resolved() -> None:
    capabilities = _provider("anthropic").planner_output_capabilities_for(
        "claude-sonnet-4-6"
    )

    assert capabilities.json_mode == CapabilityStatus.UNSUPPORTED
    assert capabilities.json_schema == CapabilityStatus.SUPPORTED
    assert capabilities.strict_json_schema == CapabilityStatus.SUPPORTED


def test_gemini_and_gemma_capabilities_are_distinguished() -> None:
    spec = _provider("gemini")

    gemini = spec.planner_output_capabilities_for("gemini-2.5-pro")
    gemma = spec.planner_output_capabilities_for("gemma-3-27b")

    assert gemini.json_schema == CapabilityStatus.SUPPORTED
    assert gemini.strict_json_schema == CapabilityStatus.SUPPORTED

    assert gemma == PlannerOutputCapabilities()


def test_openai_model_prefix_priority_is_correct() -> None:
    spec = _provider("openai")

    gpt_41 = spec.planner_output_capabilities_for("gpt-4.1")
    gpt_4o = spec.planner_output_capabilities_for("gpt-4o")
    gpt_4 = spec.planner_output_capabilities_for("gpt-4")

    assert gpt_41.strict_json_schema == CapabilityStatus.SUPPORTED
    assert gpt_4o.strict_json_schema == CapabilityStatus.SUPPORTED

    assert gpt_4.json_mode == CapabilityStatus.SUPPORTED
    assert gpt_4.json_schema == CapabilityStatus.UNSUPPORTED
    assert gpt_4.strict_json_schema == CapabilityStatus.UNSUPPORTED


def test_provider_without_declarations_returns_unknown_capabilities() -> None:
    spec = replace(_provider("custom"), name="unknown-provider")

    capabilities = spec.planner_output_capabilities_for("some-model")

    assert capabilities == PlannerOutputCapabilities()


def test_provider_spec_model_rule_overrides_provider_default() -> None:
    openai_spec = _provider("openai")

    default_capabilities = PlannerOutputCapabilities(
        json_mode=CapabilityStatus.SUPPORTED,
        json_schema=CapabilityStatus.SUPPORTED,
        strict_json_schema=CapabilityStatus.SUPPORTED,
    )
    custom_capabilities = PlannerOutputCapabilities(
        json_mode=CapabilityStatus.UNSUPPORTED,
        json_schema=CapabilityStatus.UNSUPPORTED,
        strict_json_schema=CapabilityStatus.UNSUPPORTED,
    )

    custom_spec = replace(
        openai_spec,
        planner_output_capabilities=default_capabilities,
        planner_output_model_rules=(
            ("gpt-4.1-custom", custom_capabilities),
        ),
    )

    result = custom_spec.planner_output_capabilities_for("gpt-4.1-custom")

    assert result == custom_capabilities


def test_provider_default_is_used_when_no_model_rule_matches() -> None:
    default_capabilities = PlannerOutputCapabilities(
        json_mode=CapabilityStatus.SUPPORTED,
        json_schema=CapabilityStatus.UNSUPPORTED,
        strict_json_schema=CapabilityStatus.UNSUPPORTED,
    )

    spec = replace(
        _provider("custom"),
        planner_output_capabilities=default_capabilities,
    )

    result = spec.planner_output_capabilities_for("some-model")

    assert result == default_capabilities
