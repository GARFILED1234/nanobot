
import re
from typing import Any
from copy import deepcopy

_NON_WHITESPACE_PATTERN = r".*\S.*"
SUPPORTED_PARAMETER_SCHEMA_KEYWORDS = {
    "type",
    "minLength",
    "pattern",
}

# 每种验收类型的参数定义是唯一的数据来源。
# 新增参数类型时，在这里声明 JSON Schema 类型和约束即可。
CRITERION_PARAMETER_SCHEMAS: dict[str, dict[str, dict[str, Any]]] = {
    "file_exists": {
        "path": {
            "type": "string",
            "minLength": 1,
            "pattern": _NON_WHITESPACE_PATTERN,
        },
    },
    "directory_exists": {
        "path": {
            "type": "string",
            "minLength": 1,
            "pattern": _NON_WHITESPACE_PATTERN,
        },
    },
    "file_contains": {
        "path": {
            "type": "string",
            "minLength": 1,
            "pattern": _NON_WHITESPACE_PATTERN,
        },
        "text": {
            "type": "string",
            "minLength": 1,
            "pattern": _NON_WHITESPACE_PATTERN,
        },
    },
    "python_syntax": {
        "path": {
            "type": "string",
            "minLength": 1,
            "pattern": _NON_WHITESPACE_PATTERN,
        },
    },
    "json_valid": {
        "path": {
            "type": "string",
            "minLength": 1,
            "pattern": _NON_WHITESPACE_PATTERN,
        },
    },
}



def _matches_json_type(value: Any, expected_type: str) -> bool:
    """Check a JSON value against a basic JSON Schema type."""
    if expected_type == "string":
        return isinstance(value, str)
    if expected_type == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected_type == "number":
        return (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
        )
    if expected_type == "boolean":
        return isinstance(value, bool)
    if expected_type == "object":
        return isinstance(value, dict)
    if expected_type == "array":
        return isinstance(value, list)
    if expected_type == "null":
        return value is None
    return False


def validate_criterion_parameters(
    criterion_type: str,
    parameters: dict[str, Any],
) -> None:
    """Validate parameter names and values against the criterion definition."""
    parameter_schemas = CRITERION_PARAMETER_SCHEMAS[criterion_type]

    expected = set(parameter_schemas)
    actual = set(parameters)

    if actual != expected:
        missing = expected - actual
        extra = actual - expected
        details = []
        if missing:
            details.append(f"缺少参数：{', '.join(sorted(missing))}")
        if extra:
            details.append(f"不允许的参数：{', '.join(sorted(extra))}")
        raise ValueError(
            f"parameters不符合{criterion_type}要求；" + "；".join(details)
        )

    for name, schema in parameter_schemas.items():
        unsupported = set(schema) - SUPPORTED_PARAMETER_SCHEMA_KEYWORDS
        if unsupported:
            raise ValueError(
                f"参数{name}包含尚未支持的Schema约束："
                f"{', '.join(sorted(unsupported))}"
            )

        value = parameters[name]
        expected_type = schema["type"]

        if not _matches_json_type(value, expected_type):
            raise ValueError(
                f"参数{name}类型错误，要求类型为{expected_type}"
            )

        if expected_type == "string":
            if len(value) < schema.get("minLength", 0):
                raise ValueError(f"参数{name}长度不符合要求")
            pattern = schema.get("pattern")
            if pattern and re.search(pattern, value) is None:
                raise ValueError(f"参数{name}内容不符合要求")


def _criterion_variant(criterion_type: str) -> dict[str, Any]:
    """Build one exact acceptance-criterion schema variant."""
    parameter_schemas = CRITERION_PARAMETER_SCHEMAS[criterion_type]

    return {
        "type": "object",
        "properties": {
            "criterion_id": {
                "type": "string",
                "minLength": 1,
                "pattern": _NON_WHITESPACE_PATTERN,
            },
            "type": {
                "type": "string",
                "enum": [criterion_type],
            },
            "description": {
                "type": "string",
                "minLength": 1,
                "pattern": _NON_WHITESPACE_PATTERN,
            },
            "parameters": {
                "type": "object",
                "properties": deepcopy(parameter_schemas),
                "required": list(parameter_schemas),
                "additionalProperties": False,
            },
        },
        "required": [
            "criterion_id",
            "type",
            "description",
            "parameters",
        ],
        "additionalProperties": False,
    }


PLANNER_OUTPUT_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "tasks": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "properties": {
                    "task_id": {
                        "type": "string",
                        "minLength": 1,
                        "pattern": _NON_WHITESPACE_PATTERN,
                    },
                    "description": {
                        "type": "string",
                        "minLength": 1,
                        "pattern": _NON_WHITESPACE_PATTERN,
                    },
                    "dependencies": {
                        "type": "array",
                        "items": {
                            "type": "string",
                            "minLength": 1,
                            "pattern": _NON_WHITESPACE_PATTERN,
                        },
                    },
                    "acceptance_criteria": {
                        "type": "array",
                        "minItems": 1,
                        "items": {
                            "anyOf": [
                                _criterion_variant(criterion_type)
                                for criterion_type in CRITERION_PARAMETER_SCHEMAS
                            ]
                        },
                    },
                },
                "required": [
                    "task_id",
                    "description",
                    "dependencies",
                    "acceptance_criteria",
                ],
                "additionalProperties": False,
            },
        }
    },
    "required": ["tasks"],
    "additionalProperties": False,
}
