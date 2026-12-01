import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from nanobot.planner.planner import Planner
from nanobot.planner.executor import DAGExecutor
from nanobot.planner.models import TaskStatus, ValidationStatus
from nanobot.planner.validation import (
    TaskResultValidator,
    create_default_registry,
)


class TestPlannerExecutorIntegration(unittest.IsolatedAsyncioTestCase):

    async def _build_graph(self):
        response = {
            "tasks": [
                {
                    "task_id": "T1",
                    "description": "创建应用文件",
                    "dependencies": [],
                    "acceptance_criteria": [
                        {
                            "criterion_id": "C1",
                            "type": "file_exists",
                            "description": "应用文件必须存在",
                            "parameters": {
                                "path": "src/app.py"
                            },
                        }
                    ],
                }
            ]
        }

        runtime = MagicMock()
        runtime.provider.chat_with_retry = AsyncMock(
            return_value=SimpleNamespace(
                content=json.dumps(response, ensure_ascii=False)
            )
        )
        runtime.model = "test-model"
        runtime.generation.max_tokens = 1000
        runtime.generation.temperature = 0
        runtime.generation.reasoning_effort = None

        planner = Planner(runtime)

        return await planner.plan({
            "goal": "创建应用文件"
        })

    def _build_executor(self, graph, execute_task, workspace):
        return DAGExecutor(
            graph=graph,
            execute_task=execute_task,
            validator=TaskResultValidator(
                create_default_registry()
            ),
            workspace_root=workspace,
            max_concurrency=1,
        )

    async def test_validation_failure_then_retry_success(self):
        """第一次验收失败，重试生成文件后通过真实验收。"""

        with tempfile.TemporaryDirectory() as temp:
            workspace = Path(temp)
            graph = await self._build_graph()
            task = graph.get_task("T1")

            self.assertEqual(
                task.acceptance_criteria[0].criterion_id,
                "C1",
            )
            self.assertEqual(
                task.acceptance_criteria[0].type,
                "file_exists",
            )

            execution_count = 0

            async def execute_task(current_task):
                nonlocal execution_count
                execution_count += 1

                target = workspace / "src" / "app.py"

                if execution_count == 2:
                    target.parent.mkdir(parents=True)
                    target.write_text(
                        "print('hello')",
                        encoding="utf-8",
                    )

                return "应用文件生成完成"

            executor = self._build_executor(
                graph,
                execute_task,
                workspace,
            )

            await executor.execute()

            self.assertEqual(execution_count, 2)
            self.assertEqual(task.retry_count, 1)
            self.assertEqual(task.status, TaskStatus.COMPLETED)
            self.assertEqual(
                task.validation_status,
                ValidationStatus.PASSED,
            )
            self.assertTrue(task.validation_result.passed)
            self.assertTrue(
                (workspace / "src" / "app.py").is_file()
            )

    async def test_validation_failure_after_retries(self):
        """持续验收失败，耗尽重试次数后任务不能完成。"""

        with tempfile.TemporaryDirectory() as temp:
            workspace = Path(temp)
            graph = await self._build_graph()
            task = graph.get_task("T1")
            task.max_retries = 1

            execution_count = 0

            async def execute_task(current_task):
                nonlocal execution_count
                execution_count += 1
                return "模拟执行结果，但没有生成文件"

            executor = self._build_executor(
                graph,
                execute_task,
                workspace,
            )

            await executor.execute()

            self.assertEqual(execution_count, 2)
            self.assertEqual(task.retry_count, 1)
            self.assertEqual(task.status, TaskStatus.FAILED)
            self.assertEqual(
                task.validation_status,
                ValidationStatus.FAILED,
            )
            self.assertFalse(task.validation_result.passed)
            self.assertEqual(task.error, "任务验收失败")
            self.assertTrue(task.validation_result.feedback)


if __name__ == "__main__":
    unittest.main()
