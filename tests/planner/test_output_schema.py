
import unittest

from nanobot.planner.output_schema import PLANNER_OUTPUT_JSON_SCHEMA


class TestPlannerOutputSchema(unittest.TestCase):

    def test_root_schema(self):
        schema = PLANNER_OUTPUT_JSON_SCHEMA

        self.assertEqual(schema["type"], "object")
        self.assertEqual(schema["required"], ["tasks"])
        self.assertFalse(schema["additionalProperties"])

    def test_task_schema(self):
        task_schema = (
            PLANNER_OUTPUT_JSON_SCHEMA["properties"]["tasks"]["items"]
        )

        self.assertEqual(task_schema["type"], "object")

        self.assertEqual(
            set(task_schema["required"]),
            {
                "task_id",
                "description",
                "dependencies",
                "acceptance_criteria",
            },
        )

        self.assertFalse(task_schema["additionalProperties"])

        properties = task_schema["properties"]

        self.assertEqual(properties["task_id"]["type"], "string")
        self.assertEqual(properties["description"]["type"], "string")
        self.assertEqual(properties["dependencies"]["type"], "array")
        self.assertEqual(
            properties["acceptance_criteria"]["type"],
            "array",
        )

    def test_all_criterion_variants(self):
        task_schema = (
            PLANNER_OUTPUT_JSON_SCHEMA["properties"]["tasks"]["items"]
        )

        criterion_schema = (
            task_schema["properties"]["acceptance_criteria"]["items"]
        )

        variants = criterion_schema["anyOf"]

        expected = {
            "file_exists": {"path"},
            "directory_exists": {"path"},
            "file_contains": {"path", "text"},
            "python_syntax": {"path"},
            "json_valid": {"path"},
        }

        self.assertEqual(len(variants), len(expected))

        actual_types = set()

        for variant in variants:
            criterion_type = variant["properties"]["type"]["enum"][0]
            actual_types.add(criterion_type)

            self.assertEqual(variant["type"], "object")
            self.assertFalse(variant["additionalProperties"])

            self.assertEqual(
                set(variant["required"]),
                {
                    "criterion_id",
                    "type",
                    "description",
                    "parameters",
                },
            )

            parameters = variant["properties"]["parameters"]

            self.assertEqual(parameters["type"], "object")
            self.assertFalse(parameters["additionalProperties"])

            self.assertEqual(
                set(parameters["required"]),
                expected[criterion_type],
            )

            self.assertEqual(
                set(parameters["properties"]),
                expected[criterion_type],
            )

            for parameter in parameters["properties"].values():
                self.assertEqual(parameter["type"], "string")

        self.assertEqual(actual_types, set(expected))

    def test_non_whitespace_string_constraints(self):
        schema = PLANNER_OUTPUT_JSON_SCHEMA

        task = schema["properties"]["tasks"]["items"]
        properties = task["properties"]

        pattern = r".*\S.*"

        self.assertEqual(
            properties["task_id"]["pattern"],
            pattern,
        )
        self.assertEqual(
            properties["description"]["pattern"],
            pattern,
        )
        self.assertEqual(
            properties["dependencies"]["items"]["pattern"],
            pattern,
        )

        criterion = (
            properties["acceptance_criteria"]["items"]["anyOf"][0]
        )

        self.assertEqual(
            criterion["properties"]["criterion_id"]["pattern"],
            pattern,
        )
        self.assertEqual(
            criterion["properties"]["description"]["pattern"],
            pattern,
        )

    def test_criterion_variant_supports_integer_and_boolean_parameters(self):
        from nanobot.planner.output_schema import (
            CRITERION_PARAMETER_SCHEMAS,
            _criterion_variant,
        )

        CRITERION_PARAMETER_SCHEMAS["_test_extension"] = {
            "count": {"type": "integer"},
            "enabled": {"type": "boolean"},
        }

        try:
            schema = _criterion_variant("_test_extension")
            parameter_properties = schema["properties"]["parameters"]["properties"]

            self.assertEqual(parameter_properties["count"]["type"], "integer")
            self.assertEqual(parameter_properties["enabled"]["type"], "boolean")
        finally:
            CRITERION_PARAMETER_SCHEMAS.pop("_test_extension", None)

    def test_validate_criterion_parameters_accepts_integer_and_boolean(self):
        from nanobot.planner.output_schema import (
            CRITERION_PARAMETER_SCHEMAS,
            validate_criterion_parameters,
        )

        CRITERION_PARAMETER_SCHEMAS["_test_extension"] = {
            "count": {"type": "integer"},
            "enabled": {"type": "boolean"},
        }

        try:
            validate_criterion_parameters(
                "_test_extension",
                {
                    "count": 3,
                    "enabled": True,
                },
            )
        finally:
            CRITERION_PARAMETER_SCHEMAS.pop("_test_extension", None)

    def test_validate_criterion_parameters_rejects_wrong_types(self):
        from nanobot.planner.output_schema import (
            CRITERION_PARAMETER_SCHEMAS,
            validate_criterion_parameters,
        )

        CRITERION_PARAMETER_SCHEMAS["_test_extension"] = {
            "count": {"type": "integer"},
            "enabled": {"type": "boolean"},
        }

        try:
            invalid_parameters = [
                {"count": "3", "enabled": True},
                {"count": True, "enabled": True},
                {"count": 3, "enabled": 1},
            ]

            for parameters in invalid_parameters:
                with self.subTest(parameters=parameters):
                    with self.assertRaises(ValueError):
                        validate_criterion_parameters(
                            "_test_extension",
                            parameters,
                        )
        finally:
            CRITERION_PARAMETER_SCHEMAS.pop("_test_extension", None)

    def test_validate_criterion_parameters_rejects_unsupported_constraints(self):
        from nanobot.planner.output_schema import (
            CRITERION_PARAMETER_SCHEMAS,
            validate_criterion_parameters,
        )

        CRITERION_PARAMETER_SCHEMAS["_test_extension"] = {
            "count": {
                "type": "integer",
                "minimum": 1,
            },
        }

        try:
            with self.assertRaisesRegex(ValueError, "minimum"):
                validate_criterion_parameters(
                    "_test_extension",
                    {"count": 3},
                )
        finally:
            CRITERION_PARAMETER_SCHEMAS.pop("_test_extension", None)

if __name__ == "__main__":
    unittest.main()
