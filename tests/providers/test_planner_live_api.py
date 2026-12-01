
import os
from types import SimpleNamespace

import pytest

from nanobot.config.schema import Config
from nanobot.planner.planner import Planner
from nanobot.providers.factory import build_provider_snapshot


LIVE_PROVIDERS = [
    ("openai", "OPENAI_API_KEY", "NANOBOT_LIVE_OPENAI_MODEL", "gpt-4.1"),
    (
        "anthropic",
        "ANTHROPIC_API_KEY",
        "NANOBOT_LIVE_ANTHROPIC_MODEL",
        "claude-sonnet-4-6",
    ),
    ("gemini", "GEMINI_API_KEY", "NANOBOT_LIVE_GEMINI_MODEL", "gemini-2.5-pro"),
]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider_name", "key_env", "model_env", "default_model"),
    LIVE_PROVIDERS,
    ids=["openai", "anthropic", "gemini"],
)
async def test_live_planner_structured_output(
    provider_name,
    key_env,
    model_env,
    default_model,
):
    if os.getenv("NANOBOT_RUN_LIVE_PLANNER_TESTS") != "1":
        pytest.skip("Set NANOBOT_RUN_LIVE_PLANNER_TESTS=1 to run live API tests")

    api_key = os.getenv(key_env)
    if not api_key:
        pytest.skip(f"{key_env} is not configured")

    model = os.getenv(model_env, default_model)

    config = Config.model_validate({
        "agents": {
            "defaults": {
                "model": model,
                "provider": provider_name,
            }
        },
        "providers": {
            provider_name: {
                "api_key": api_key,
            }
        },
    })

    snapshot = build_provider_snapshot(config)

    runtime = SimpleNamespace(
        provider=snapshot.provider,
        model=snapshot.model,
        generation=snapshot.generation,
    )

    planner = Planner(runtime)

    graph = await planner.plan({
        "goal": (
            "创建一个 Python 文件 live_api_smoke_test.py，"
            "实现 add(a, b) 函数，并添加 python_syntax 验收标准。"
        ),
        "parameters": {},
    })

    assert graph.tasks
    assert all(task.acceptance_criteria for task in graph.tasks.values())
