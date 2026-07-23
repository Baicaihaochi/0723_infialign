from __future__ import annotations

import unittest

from infialign.validation import (
    LLMJudgeValidator,
    ReferenceAnswerValidator,
    ValidationResult,
    extract_last_boxed,
    validate_and_repair,
)


class _AlwaysTwoRegenerator:
    def regenerate(self, record: object, failure_reason: str) -> str:
        return "The corrected result is \\boxed{2}."


class ValidationTest(unittest.TestCase):
    def test_last_boxed_supports_nested_braces(self) -> None:
        text = r"First \boxed{1}; finally \boxed{\frac{3}{8}}."
        self.assertEqual(extract_last_boxed(text), r"\frac{3}{8}")

    def test_reference_validator_accepts_equivalent_fraction(self) -> None:
        validator = ReferenceAnswerValidator({"require_boxed": True})
        result = validator.validate(
            {"response": r"Thus \boxed{0.5}.", "reference_answer": r"\frac{1}{2}"}
        )
        self.assertEqual(result, ValidationResult(True, "answer_match", result.details))
        self.assertEqual(result.details["match_type"], "numeric")

    def test_failed_answer_is_regenerated_and_rechecked(self) -> None:
        record = {
            "id": "math-1",
            "problem": "What is one plus one?",
            "response": r"\boxed{3}",
            "reference_answer": "2",
            "validator_route": "math",
        }
        valid, audit = validate_and_repair(
            [record],
            {
                "enabled": True,
                "fallback_route": "math",
                "max_regenerations": 8,
            },
            validators={"math": ReferenceAnswerValidator({"require_boxed": True})},
            regenerator=_AlwaysTwoRegenerator(),
        )

        self.assertEqual(len(valid), 1)
        self.assertEqual(audit[0]["regenerations"], 1)
        self.assertEqual(len(audit[0]["attempts"]), 2)

    def test_llm_judge_does_not_treat_string_false_as_boolean_false(self) -> None:
        validator = object.__new__(LLMJudgeValidator)
        validator.temperature = 0.0
        validator.max_tokens = 32

        class _Client:
            def complete(self, *args: object, **kwargs: object) -> str:
                return '{"valid": "false", "reason": "wrong type"}'

        validator.client = _Client()
        result = validator.validate({"problem": "p", "response": "r"})
        self.assertFalse(result.valid)
        self.assertEqual(result.reason, "invalid_llm_judge_output")


if __name__ == "__main__":
    unittest.main()
