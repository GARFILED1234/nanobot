
from dataclasses import replace

import pytest

from nanobot.providers.anthropic_provider import AnthropicProvider
from nanobot.providers.capabilities import (
    CapabilityStatus,
    PlannerOutputAPICapabilities,
    PlannerOutputCapabilities,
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
    provider._spec = next(
    item for item in PROVIDERS if item.name == "anthropic"
)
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

def test_api_model_rule_does_not_leak_to_other_api() -> None:
    spec = next(item for item in PROVIDERS if item.name == "openai")

    capabilities = PlannerOutputCapabilities(
        json_mode=CapabilityStatus.SUPPORTED,
        json_schema=CapabilityStatus.SUPPORTED,
        strict_json_schema=CapabilityStatus.SUPPORTED,
    )

    isolated_spec = replace(
        spec,
        planner_output_api_model_rules=(
            ("chat_completions", "test-model-", capabilities),
        ),
        planner_output_api_capabilities=None,
    )

    assert (
        isolated_spec.planner_output_capabilities_for(
            "test-model-x",
            "chat_completions",
        )
        == capabilities
    )

    assert (
        isolated_spec.planner_output_capabilities_for(
            "test-model-x",
            "responses",
        )
        == PlannerOutputCapabilities()
    )


def test_api_capabilities_fall_back_to_legacy_model_capabilities() -> None:
    spec = next(item for item in PROVIDERS if item.name == "openai")

    isolated_spec = replace(
        spec,
        planner_output_api_model_rules=(),
        planner_output_api_capabilities=None,
    )

    capabilities = isolated_spec.planner_output_capabilities_for(
        "gpt-4.1",
        "chat_completions",
    )

    assert capabilities.json_mode == CapabilityStatus.SUPPORTED
    assert capabilities.json_schema == CapabilityStatus.SUPPORTED
    assert capabilities.strict_json_schema == CapabilityStatus.SUPPORTED

def test_api_model_rule_overrides_api_default_without_changing_legacy_lookup() -> None:
    spec = next(item for item in PROVIDERS if item.name == "openai")

    api_default = PlannerOutputCapabilities(
        json_mode=CapabilityStatus.SUPPORTED,
        json_schema=CapabilityStatus.UNSUPPORTED,
        strict_json_schema=CapabilityStatus.UNSUPPORTED,
    )
    model_override = PlannerOutputCapabilities(
        json_mode=CapabilityStatus.SUPPORTED,
        json_schema=CapabilityStatus.SUPPORTED,
        strict_json_schema=CapabilityStatus.SUPPORTED,
    )

    isolated_spec = replace(
        spec,
        planner_output_api_capabilities=PlannerOutputAPICapabilities(
            chat_completions=api_default,
            responses=api_default,
        ),
        planner_output_api_model_rules=(
            ("chat_completions", "special-model-", model_override),
        ),
    )

    # API + model 规则优先于 API 级默认值。
    assert (
        isolated_spec.planner_output_capabilities_for(
            "special-model-x",
            "chat_completions",
        )
        == model_override
    )

    # 没有匹配模型规则时，使用 API 级默认值。
    assert (
        isolated_spec.planner_output_capabilities_for(
            "ordinary-model",
            "chat_completions",
        )
        == api_default
    )

    # 不传 request_api 时，继续使用旧的模型级查询逻辑。
    assert (
        isolated_spec.planner_output_capabilities_for("gpt-4.1")
        == spec.planner_output_capabilities_for("gpt-4.1")
    )


def test_invalid_request_api_is_rejected() -> None:
    spec = next(item for item in PROVIDERS if item.name == "openai")

    with pytest.raises(ValueError, match="Unsupported request API"):
        spec.planner_output_capabilities_for(
            "gpt-4.1",
            "invalid_api",
        )


def test_provider_unsupported_request_api_is_rejected() -> None:
    spec = next(item for item in PROVIDERS if item.name == "openai")

    with pytest.raises(ValueError, match="does not support request API"):
        spec.planner_output_capabilities_for(
            "gpt-4.1",
            "anthropic_messages",
        )

def test_anthropic_does_not_add_schema_when_capability_is_unknown(
    monkeypatch,
) -> None:
    from nanobot.providers.capabilities import PlannerOutputCapabilities

    provider = _anthropic_provider()

    # 模拟 Provider 无法确认当前模型是否支持 JSON Schema。
    unknown = PlannerOutputCapabilities()
    monkeypatch.setattr(
        provider,
        "get_planner_output_capabilities",
        lambda model=None: unknown,
    )

    request = PlannerOutputRequest(
        format="json",
        json_schema=_schema(),
    )

    result = provider._build_kwargs(
        messages=[
            {"role": "user", "content": "Create a task graph"},
        ],
        tools=None,
        model="claude-opus-4-7",
        max_tokens=4096,
        temperature=0.7,
        reasoning_effort="high",
        tool_choice=None,
        planner_output_request=request,
    )

    assert "format" not in result.get("output_config", {})
    assert result["output_config"]["effort"] == "high"


def test_gemini_chat_completions_adapts_planner_schema(monkeypatch) -> None:
    from copy import deepcopy

    from nanobot.planner.output_schema import PLANNER_OUTPUT_JSON_SCHEMA

    spec = next(item for item in PROVIDERS if item.name == "gemini")
    provider = OpenAICompatProvider(
        default_model="gemini-2.5-pro",
        spec=spec,
        provider_name="gemini",
    )

    monkeypatch.setattr(
        provider,
        "get_planner_output_capabilities",
        lambda model=None, request_api=None: PlannerOutputCapabilities(
            json_mode=CapabilityStatus.SUPPORTED,
            json_schema=CapabilityStatus.SUPPORTED,
            strict_json_schema=CapabilityStatus.SUPPORTED,
        ),
    )

    schema = deepcopy(PLANNER_OUTPUT_JSON_SCHEMA)

    request = PlannerOutputRequest(
        format="json",
        json_schema=schema,
    )

    result = provider._build_chat_completions_output_format(
        request,
        "gemini-2.5-pro",
    )

    assert result is not None
    adapted = result["json_schema"]["schema"]

    # 递归检查所有层级，不允许残留 Gemini 不支持的关键字。
    def check_schema(node):
        if isinstance(node, dict):
            assert "minLength" not in node
            assert "maxLength" not in node
            assert "pattern" not in node

            for value in node.values():
                check_schema(value)

        elif isinstance(node, list):
            for item in node:
                check_schema(item)

    check_schema(adapted)

    # 五种 Criterion 分支必须完整保留。
    criterion_schema = (
        adapted["properties"]["tasks"]["items"]
        ["properties"]["acceptance_criteria"]["items"]
    )

    assert len(criterion_schema["anyOf"]) == 5

    # 数组约束、对象约束和必填字段必须保留。
    assert adapted["properties"]["tasks"]["minItems"] == 1
    assert adapted["additionalProperties"] is False

    for branch in criterion_schema["anyOf"]:
        assert branch["additionalProperties"] is False
        assert "criterion_id" in branch["required"]
        assert "type" in branch["required"]
        assert "description" in branch["required"]
        assert "parameters" in branch["required"]

    # 适配不得修改 Planner 的原始 Schema。
    assert schema == PLANNER_OUTPUT_JSON_SCHEMA

    schema = {
        "type": "object",
        "properties": {
            "name": {
                "type": "string",
                "minLength": 1,
                "maxLength": 20,
                "pattern": ".*\\S.*",
            },
            "items": {
                "type": "array",
                "minItems": 1,
                "items": {"type": "string"},
            },
        },
        "required": ["name", "items"],
        "additionalProperties": False,
    }

    request = PlannerOutputRequest(
        format="json",
        json_schema=schema,
    )

    result = provider._build_chat_completions_output_format(
        request,
        "gemini-2.5-pro",
    )

    assert result is not None
    adapted = result["json_schema"]["schema"]

    name_schema = adapted["properties"]["name"]
    assert "minLength" not in name_schema
    assert "maxLength" not in name_schema
    assert "pattern" not in name_schema

    assert adapted["properties"]["items"]["minItems"] == 1
    assert adapted["additionalProperties"] is False

    # 适配不能修改 Planner 的原始 Schema。
    assert schema["properties"]["name"]["minLength"] == 1
    assert schema["properties"]["name"]["pattern"] == ".*\\S.*"

@pytest.mark.parametrize(
    ("provider_name", "model", "request_api", "expected"),
    [
        ("deepseek", "deepseek-v4-flash", "chat_completions", CapabilityStatus.SUPPORTED),
        ("deepseek", "deepseek-v4-flash", "responses", CapabilityStatus.UNKNOWN),
        ("dashscope", "qwen4-max", "chat_completions", CapabilityStatus.SUPPORTED),
        ("dashscope", "qwen4-max", "responses", CapabilityStatus.UNKNOWN),
        ("mistral", "mistral-large-latest", "chat_completions", CapabilityStatus.SUPPORTED),
        ("mistral", "mistral-large-latest", "responses", CapabilityStatus.UNKNOWN),
        ("groq", "llama-3.3-70b-versatile", "chat_completions", CapabilityStatus.SUPPORTED),
        ("groq", "llama-3.3-70b-versatile", "responses", CapabilityStatus.UNKNOWN),
    ],
)
def test_provider_json_mode_capabilities_are_api_scoped(
    provider_name: str,
    model: str,
    request_api: str,
    expected: CapabilityStatus,
) -> None:
    spec = next(item for item in PROVIDERS if item.name == provider_name)
    capabilities = spec.planner_output_capabilities_for(model, request_api)
    assert capabilities.json_mode == expected


def test_qwen_unlisted_model_remains_unknown() -> None:
    spec = next(item for item in PROVIDERS if item.name == "dashscope")
    capabilities = spec.planner_output_capabilities_for(
        "qwen3.5-plus",
        "chat_completions",
    )
    assert capabilities == PlannerOutputCapabilities()


def test_configured_schema_adapter_removes_only_declared_keywords() -> None:
    from nanobot.providers.capabilities import adapt_planner_output_schema

    schema = {
        "type": "object",
        "properties": {
            "name": {
                "type": "string",
                "minLength": 1,
                "maxLength": 20,
                "pattern": "^[a-z]+$",
            },
            "items": {
                "type": "array",
                "minItems": 1,
                "items": {"type": "string"},
            },
        },
        "required": ["name", "items"],
        "additionalProperties": False,
    }

    adapted = adapt_planner_output_schema(
        "custom",
        schema,
        unsupported_keywords=("pattern",),
    )

    assert "pattern" not in adapted["properties"]["name"]
    assert adapted["properties"]["name"]["minLength"] == 1
    assert adapted["properties"]["name"]["maxLength"] == 20
    assert adapted["properties"]["items"]["minItems"] == 1
    assert adapted["additionalProperties"] is False
    # Adaptation must never mutate the shared source schema.
    assert schema["properties"]["name"]["pattern"] == "^[a-z]+$"


def test_mistral_unsupported_model_exception_overrides_json_mode() -> None:
    spec = next(item for item in PROVIDERS if item.name == "mistral")
    capabilities = spec.planner_output_capabilities_for(
        "codestral-mamba-latest",
        "chat_completions",
    )
    assert capabilities.json_mode == CapabilityStatus.UNSUPPORTED


@pytest.mark.parametrize(
    ("provider_name", "model", "request_api"),
    [
        ("zhipu", "glm-4-flash", "chat_completions"),
        ("zhipu", "glm-5", "chat_completions"),
        ("modelscope", "Qwen/Qwen3-32B", "chat_completions"),
        ("ollama", "llama3.3", "chat_completions"),
        ("vllm", "Qwen3-32B", "chat_completions"),
        ("openrouter", "deepseek/deepseek-chat", "chat_completions"),
    ],
)
def test_unverified_provider_models_remain_unknown(
    provider_name: str,
    model: str,
    request_api: str,
) -> None:
    spec = next(item for item in PROVIDERS if item.name == provider_name)
    assert spec.planner_output_capabilities_for(
        model,
        request_api,
    ) == PlannerOutputCapabilities()
