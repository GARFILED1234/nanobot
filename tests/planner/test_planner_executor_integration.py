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

    async def _build_multi_task_graph(self):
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
                            "parameters": {"path": "src/app.py"},
                        }
                    ],
                },
                {
                    "task_id": "T2",
                    "description": "生成测试文件",
                    "dependencies": ["T1"],
                    "acceptance_criteria": [
                        {
                            "criterion_id": "C1",
                            "type": "file_exists",
                            "description": "测试文件必须存在",
                            "parameters": {"path": "tests/test_app.py"},
                        }
                    ],
                },
                {
                    "task_id": "T3",
                    "description": "生成项目报告",
                    "dependencies": ["T1", "T2"],
                    "acceptance_criteria": [
                        {
                            "criterion_id": "C1",
                            "type": "file_exists",
                            "description": "项目报告必须存在",
                            "parameters": {"path": "report.md"},
                        }
                    ],
                },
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
            "goal": "创建应用、测试文件和项目报告"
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


    async def test_multi_task_dependency_execution_and_result_passing(self):
        """验证 Planner 生成的多任务 DAG 能按依赖顺序执行并传递结果。"""

        with tempfile.TemporaryDirectory() as temp:
            workspace = Path(temp)
            graph = await self._build_multi_task_graph()

            t1 = graph.get_task("T1")
            t2 = graph.get_task("T2")
            t3 = graph.get_task("T3")

            # 首先验证 Planner 生成的依赖关系
            self.assertEqual(t1.dependencies, [])
            self.assertEqual(t1.dependents, ["T2", "T3"])

            self.assertEqual(t2.dependencies, ["T1"])
            self.assertEqual(t2.dependents, ["T3"])

            self.assertEqual(t3.dependencies, ["T1", "T2"])

            execution_order = []

            async def execute_task(task):
                execution_order.append(task.task_id)

                if task.task_id == "T1":
                    target = workspace / "src" / "app.py"
                    target.parent.mkdir(parents=True)
                    target.write_text(
                        "def hello():\n    return 'hello'\n",
                        encoding="utf-8",
                    )
                    return "src/app.py"

                if task.task_id == "T2":
                    # T2 必须能够读取 T1 的执行结果
                    app_path = graph.get_task("T1").result
                    self.assertEqual(app_path, "src/app.py")

                    source = workspace / app_path
                    self.assertTrue(source.is_file())
                    self.assertIn(
                        "def hello()",
                        source.read_text(encoding="utf-8"),
                    )

                    target = workspace / "tests" / "test_app.py"
                    target.parent.mkdir(parents=True)
                    target.write_text(
                        "def test_hello():\n    assert True\n",
                        encoding="utf-8",
                    )
                    return "tests/test_app.py"

                if task.task_id == "T3":
                    # T3 必须能够读取 T1 和 T2 的执行结果
                    app_path = graph.get_task("T1").result
                    test_path = graph.get_task("T2").result

                    self.assertEqual(app_path, "src/app.py")
                    self.assertEqual(test_path, "tests/test_app.py")

                    self.assertTrue((workspace / app_path).is_file())
                    self.assertTrue((workspace / test_path).is_file())

                    target = workspace / "report.md"
                    target.write_text(
                        f"# 项目报告\n\n应用文件：{app_path}\n测试文件：{test_path}\n",
                        encoding="utf-8",
                    )
                    return "report.md"

                self.fail(f"未知任务：{task.task_id}")

            executor = self._build_executor(
                graph,
                execute_task,
                workspace,
            )

            await executor.execute()

            # 验证实际执行顺序
            self.assertEqual(execution_order, ["T1", "T2", "T3"])

            # 验证任务结果传递
            self.assertEqual(t1.result, "src/app.py")
            self.assertEqual(t2.result, "tests/test_app.py")
            self.assertEqual(t3.result, "report.md")

            # 验证三个任务全部完成
            for task in (t1, t2, t3):
                self.assertEqual(task.status, TaskStatus.COMPLETED)
                self.assertEqual(
                    task.validation_status,
                    ValidationStatus.PASSED,
                )
                self.assertTrue(task.validation_result.passed)

            # 验证验收文件确实存在
            self.assertTrue((workspace / "src" / "app.py").is_file())
            self.assertTrue((workspace / "tests" / "test_app.py").is_file())
            self.assertTrue((workspace / "report.md").is_file())

if __name__ == "__main__":
    unittest.main()
