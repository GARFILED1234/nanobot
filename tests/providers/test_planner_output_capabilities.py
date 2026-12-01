
from dataclasses import replace

from nanobot.providers.capabilities import (
    CapabilityStatus,
    PlannerOutputCapabilities,
    resolve_planner_output_capabilities,
)
from nanobot.providers.registry import PROVIDERS


def _provider(name: str):
    return next(spec for spec in PROVIDERS if spec.name == name)


def test_anthropic_capabilities_are_resolved_centrally() -> None:
    capabilities = resolve_planner_output_capabilities(
        "anthropic",
        "claude-sonnet-4-6",
    )

    assert capabilities is not None
    assert capabilities.json_mode == CapabilityStatus.UNSUPPORTED
    assert capabilities.json_schema == CapabilityStatus.SUPPORTED
    assert capabilities.strict_json_schema == CapabilityStatus.SUPPORTED


def test_gemini_and_gemma_capabilities_are_distinguished() -> None:
    gemini = resolve_planner_output_capabilities(
        "gemini",
        "gemini-2.5-pro",
    )
    gemma = resolve_planner_output_capabilities(
        "gemini",
        "gemma-3-27b",
    )

    assert gemini is not None
    assert gemini.json_schema == CapabilityStatus.SUPPORTED
    assert gemini.strict_json_schema == CapabilityStatus.SUPPORTED

    assert gemma is None


def test_openai_model_prefix_priority_is_correct() -> None:
    gpt_41 = resolve_planner_output_capabilities(
        "openai",
        "gpt-4.1",
    )
    gpt_4o = resolve_planner_output_capabilities(
        "openai",
        "gpt-4o",
    )
    gpt_4 = resolve_planner_output_capabilities(
        "openai",
        "gpt-4",
    )

    assert gpt_41 is not None
    assert gpt_41.strict_json_schema == CapabilityStatus.SUPPORTED

    assert gpt_4o is not None
    assert gpt_4o.strict_json_schema == CapabilityStatus.SUPPORTED

    assert gpt_4 is not None
    assert gpt_4.json_mode == CapabilityStatus.SUPPORTED
    assert gpt_4.json_schema == CapabilityStatus.UNSUPPORTED
    assert gpt_4.strict_json_schema == CapabilityStatus.UNSUPPORTED


def test_unknown_provider_has_no_central_declaration() -> None:
    capabilities = resolve_planner_output_capabilities(
        "unknown-provider",
        "some-model",
    )

    assert capabilities is None


def test_provider_spec_model_rule_overrides_central_declaration() -> None:
    openai_spec = _provider("openai")

    custom_capabilities = PlannerOutputCapabilities(
        json_mode=CapabilityStatus.UNSUPPORTED,
        json_schema=CapabilityStatus.UNSUPPORTED,
        strict_json_schema=CapabilityStatus.UNSUPPORTED,
    )

    custom_spec = replace(
        openai_spec,
        planner_output_model_rules=(
            ("gpt-4.1-custom", custom_capabilities),
        ),
    )

    result = custom_spec.planner_output_capabilities_for(
        "gpt-4.1-custom"
    )

    assert result == custom_capabilities


def test_provider_spec_uses_central_declaration_before_default() -> None:
    openai_spec = _provider("openai")

    result = openai_spec.planner_output_capabilities_for("gpt-4.1")

    assert result.strict_json_schema == CapabilityStatus.SUPPORTED
