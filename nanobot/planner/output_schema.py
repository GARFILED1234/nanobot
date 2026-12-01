
from typing import Any


_NON_WHITESPACE_PATTERN = r".*\S.*"


def _criterion_variant(
    criterion_type: str,
    parameter_names: tuple[str, ...],
) -> dict[str, Any]:
    """Build one exact acceptance-criterion schema variant."""
    parameter_properties = {
        name: {
            "type": "string",
            "minLength": 1,
            "pattern": _NON_WHITESPACE_PATTERN,
        }
        for name in parameter_names
    }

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
                "properties": parameter_properties,
                "required": list(parameter_names),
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
                                _criterion_variant(
                                    "file_exists",
                                    ("path",),
                                ),
                                _criterion_variant(
                                    "directory_exists",
                                    ("path",),
                                ),
                                _criterion_variant(
                                    "file_contains",
                                    ("path", "text"),
                                ),
                                _criterion_variant(
                                    "python_syntax",
                                    ("path",),
                                ),
                                _criterion_variant(
                                    "json_valid",
                                    ("path",),
                                ),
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
