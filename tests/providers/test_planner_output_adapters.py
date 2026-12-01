
from nanobot.providers.capabilities import (
    CapabilityStatus,
    PlannerOutputRequest,
)
from nanobot.providers.openai_compat_provider import OpenAICompatProvider
from nanobot.providers.registry import PROVIDERS


def _openai_provider() -> OpenAICompatProvider:
    spec = next(item for item in PROVIDERS if item.name == "openai")
    return OpenAICompatProvider(
        default_model="gpt-4.1",
        spec=spec,
    )


def _schema() -> dict:
    return {
        "type": "object",
        "properties": {
            "tasks": {"type": "array"},
        },
        "required": ["tasks"],
        "additionalProperties": False,
    }


def test_chat_completions_builds_strict_json_schema() -> None:
    provider = _openai_provider()
    request = PlannerOutputRequest(
        format="json",
        json_schema=_schema(),
    )

    result = provider._build_chat_completions_output_format(
        request,
        "gpt-4.1",
    )

    assert result == {
        "type": "json_schema",
        "json_schema": {
            "name": "planner_output",
            "schema": _schema(),
            "strict": True,
        },
    }


def test_responses_builds_strict_json_schema() -> None:
    provider = _openai_provider()
    request = PlannerOutputRequest(
        format="json",
        json_schema=_schema(),
    )

    result = provider._build_responses_output_format(
        request,
        "gpt-4.1",
    )

    assert result == {
        "type": "json_schema",
        "name": "planner_output",
        "schema": _schema(),
        "strict": True,
    }


def test_chat_completions_uses_json_mode_when_schema_is_unsupported() -> None:
    provider = _openai_provider()
    request = PlannerOutputRequest(format="json")

    result = provider._build_chat_completions_output_format(
        request,
        "gpt-4",
    )

    assert result == {"type": "json_object"}


def test_responses_uses_json_mode_when_schema_is_unsupported() -> None:
    provider = _openai_provider()
    request = PlannerOutputRequest(format="json")

    result = provider._build_responses_output_format(
        request,
        "gpt-4",
    )

    assert result == {"type": "json_object"}


def test_unknown_capabilities_fall_back_to_plain_text() -> None:
    provider = _openai_provider()
    request = PlannerOutputRequest(
        format="json",
        json_schema=_schema(),
    )

    result = provider._build_chat_completions_output_format(
        request,
        "unregistered-model",
    )

    assert result is None


def test_non_json_request_uses_plain_text() -> None:
    provider = _openai_provider()
    request = PlannerOutputRequest(format="text")

    assert provider._build_chat_completions_output_format(request) is None
    assert provider._build_responses_output_format(request) is None


from nanobot.providers.anthropic_provider import AnthropicProvider


def _anthropic_provider() -> AnthropicProvider:
    # 只测试参数构建，不初始化 SDK 客户端，也不发起网络请求。
    provider = object.__new__(AnthropicProvider)
    provider.default_model = "claude-sonnet-4-6"
    provider._spec = None
    provider.extra_headers = {}
    provider._extra_body = {}
    return provider


def test_anthropic_builds_json_schema_and_preserves_reasoning_effort() -> None:
    provider = _anthropic_provider()
    schema = _schema()

    request = PlannerOutputRequest(
        format="json",
        json_schema=schema,
    )

    result = provider._build_kwargs(
        messages=[
            {"role": "user", "content": "Create a task graph"},
        ],
        tools=None,
        model="claude-opus-4-7",
        max_tokens=4096,
        temperature=1.0,
        reasoning_effort="high",
        tool_choice=None,
        planner_output_request=request,
    )

    assert result["output_config"]["format"] == {
        "type": "json_schema",
        "schema": schema,
    }
    assert result["output_config"]["effort"] == "high"


def test_anthropic_does_not_add_schema_without_schema_request() -> None:
    provider = _anthropic_provider()

    result = provider._build_kwargs(
        messages=[
            {"role": "user", "content": "Create a task graph"},
        ],
        tools=None,
        model="claude-opus-4-7",
        max_tokens=4096,
        temperature=1.0,
        reasoning_effort="high",
        tool_choice=None,
        planner_output_request=PlannerOutputRequest(format="json"),
    )

    assert "format" not in result.get("output_config", {})
    assert result["output_config"]["effort"] == "high"
