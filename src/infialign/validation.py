from __future__ import annotations

import json
import re
import subprocess
from copy import deepcopy
from dataclasses import asdict, dataclass
from fractions import Fraction
from typing import Any, Mapping, Protocol, Sequence

from .errors import ConfigurationError, OptionalDependencyError
from .llm import OpenAICompatibleClient


@dataclass(frozen=True)
class ValidationResult:
    valid: bool
    reason: str
    details: dict[str, Any] | None = None


class Validator(Protocol):
    def validate(self, record: Mapping[str, Any]) -> ValidationResult: ...


class Regenerator(Protocol):
    def regenerate(self, record: Mapping[str, Any], failure_reason: str) -> str: ...


def _strict_validation_payload(value: Any) -> tuple[bool, str, dict[str, Any] | None]:
    if not isinstance(value, dict) or not isinstance(value.get("valid"), bool):
        raise ValueError("validator output must contain a boolean 'valid' field")
    details = value.get("details")
    if details is not None and not isinstance(details, dict):
        raise ValueError("validator 'details' must be an object or null")
    return value["valid"], str(value.get("reason", "validator_result")), details


def _first_json_object(text: str) -> Any:
    decoder = json.JSONDecoder()
    for index, character in enumerate(text):
        if character != "{":
            continue
        try:
            value, _ = decoder.raw_decode(text[index:])
            return value
        except json.JSONDecodeError:
            continue
    raise ValueError("no JSON object found")


def extract_last_boxed(text: str) -> str | None:
    marker = r"\boxed{"
    starts: list[int] = []
    offset = 0
    while True:
        position = text.find(marker, offset)
        if position < 0:
            break
        starts.append(position)
        offset = position + len(marker)
    for position in reversed(starts):
        depth = 1
        cursor = position + len(marker)
        start = cursor
        while cursor < len(text):
            if text[cursor] == "{":
                depth += 1
            elif text[cursor] == "}":
                depth -= 1
                if depth == 0:
                    return text[start:cursor].strip()
            cursor += 1
    return None


def _normalized_answer(value: str) -> str:
    value = value.strip().strip("$")
    value = value.replace(r"\left", "").replace(r"\right", "")
    value = value.replace("−", "-").replace("，", ",")
    value = re.sub(r"\s+", "", value)
    return value.rstrip(".").lower()


def _fraction(value: str) -> Fraction | None:
    normalized = _normalized_answer(value).replace(",", "")
    latex_fraction = re.fullmatch(r"\\frac\{(-?\d+)\}\{(-?\d+)\}", normalized)
    if latex_fraction:
        denominator = int(latex_fraction.group(2))
        return None if denominator == 0 else Fraction(int(latex_fraction.group(1)), denominator)
    if normalized.endswith("\\%"):
        normalized = normalized[:-2]
        try:
            return Fraction(normalized) / 100
        except (ValueError, ZeroDivisionError):
            return None
    try:
        return Fraction(normalized)
    except (ValueError, ZeroDivisionError):
        return None


class FormatValidator:
    def __init__(self, config: Mapping[str, Any]) -> None:
        self.min_chars = int(config.get("min_response_chars", 1))
        self.require_boxed = bool(config.get("require_boxed", False))
        self.require_think_tags = bool(config.get("require_think_tags", False))

    def validate(self, record: Mapping[str, Any]) -> ValidationResult:
        response = str(record.get("response", ""))
        if len(response.strip()) < self.min_chars:
            return ValidationResult(False, "empty_or_short_response")
        if self.require_think_tags and not (
            "<think>" in response and "</think>" in response
        ):
            return ValidationResult(False, "missing_think_tags")
        if self.require_boxed and extract_last_boxed(response) is None:
            return ValidationResult(False, "missing_boxed_answer")
        return ValidationResult(True, "format_valid")


class ReferenceAnswerValidator:
    def __init__(self, config: Mapping[str, Any]) -> None:
        self.require_boxed = bool(config.get("require_boxed", True))

    def validate(self, record: Mapping[str, Any]) -> ValidationResult:
        reference = record.get("reference_answer")
        if reference in (None, ""):
            return ValidationResult(False, "missing_reference_answer")
        response = str(record.get("response", ""))
        prediction = extract_last_boxed(response)
        if prediction is None:
            if self.require_boxed:
                return ValidationResult(False, "missing_boxed_answer")
            prediction = response

        normalized_prediction = _normalized_answer(prediction)
        normalized_reference = _normalized_answer(str(reference))
        exact = normalized_prediction == normalized_reference
        numeric_prediction = _fraction(prediction)
        numeric_reference = _fraction(str(reference))
        numeric = (
            numeric_prediction is not None
            and numeric_reference is not None
            and numeric_prediction == numeric_reference
        )
        return ValidationResult(
            exact or numeric,
            "answer_match" if exact or numeric else "answer_mismatch",
            {
                "prediction": prediction,
                "reference": str(reference),
                "match_type": "exact" if exact else "numeric" if numeric else "none",
            },
        )


class MathVerifyValidator:
    """Symbolic answer verification through the pinned Math-Verify package."""

    def __init__(self, config: Mapping[str, Any]) -> None:
        self.require_boxed = bool(config.get("require_boxed", True))
        self.parsing_timeout = int(config.get("parsing_timeout_seconds", 5))
        try:
            from math_verify import (  # type: ignore[import-not-found]
                ExprExtractionConfig,
                LatexExtractionConfig,
                parse,
                verify,
            )
        except ImportError as error:
            raise OptionalDependencyError(
                "Math-Verify validation is enabled but its dependency is absent. "
                "Install the project with the 'verification' extra."
            ) from error

        self._parse = parse
        self._verify = verify
        self._prediction_extraction = [
            LatexExtractionConfig(boxed_match_priority=0),
            ExprExtractionConfig(),
        ]

    def validate(self, record: Mapping[str, Any]) -> ValidationResult:
        reference = record.get("reference_answer")
        if reference in (None, ""):
            return ValidationResult(False, "missing_reference_answer")
        response = str(record.get("response", ""))
        if self.require_boxed and extract_last_boxed(response) is None:
            return ValidationResult(False, "missing_boxed_answer")
        try:
            gold = self._parse(
                str(reference),
                parsing_timeout=self.parsing_timeout,
            )
            prediction = self._parse(
                response,
                extraction_config=self._prediction_extraction,
                parsing_timeout=self.parsing_timeout,
            )
            valid = bool(gold and prediction and self._verify(gold, prediction))
        except Exception as error:  # Math-Verify deliberately treats parse failures as invalid.
            return ValidationResult(
                False,
                "math_verify_error",
                {"error_type": type(error).__name__, "message": str(error)[:500]},
            )
        return ValidationResult(
            valid,
            "math_equivalent" if valid else "math_answer_mismatch",
            {
                "gold_candidates": len(gold),
                "prediction_candidates": len(prediction),
            },
        )


class ExternalCommandValidator:
    """Calls a separately deployed validator without executing model code locally."""

    def __init__(self, config: Mapping[str, Any]) -> None:
        command = config.get("command")
        if not isinstance(command, list) or not command or not all(
            isinstance(part, str) and part for part in command
        ):
            raise ConfigurationError("External validator command must be a non-empty string array")
        self.command: Sequence[str] = command
        self.timeout = float(config.get("timeout_seconds", 60))

    def validate(self, record: Mapping[str, Any]) -> ValidationResult:
        try:
            completed = subprocess.run(
                self.command,
                input=json.dumps(record, ensure_ascii=False),
                text=True,
                capture_output=True,
                timeout=self.timeout,
                check=False,
                shell=False,
            )
        except subprocess.TimeoutExpired:
            return ValidationResult(False, "external_validator_timeout")
        if completed.returncode != 0:
            return ValidationResult(
                False,
                "external_validator_error",
                {"returncode": completed.returncode, "stderr": completed.stderr[-1000:]},
            )
        try:
            value = json.loads(completed.stdout)
            valid, reason, details = _strict_validation_payload(value)
            return ValidationResult(
                valid,
                reason,
                details,
            )
        except (json.JSONDecodeError, TypeError, ValueError):
            return ValidationResult(False, "invalid_external_validator_output")


class LLMJudgeValidator:
    def __init__(self, config: Mapping[str, Any]) -> None:
        self.client = OpenAICompatibleClient(config)
        self.temperature = float(config.get("temperature", 0.0))
        self.max_tokens = int(config.get("max_tokens", 128))

    def validate(self, record: Mapping[str, Any]) -> ValidationResult:
        prompt = (
            "Assess whether the response correctly and directly answers the question. "
            "Return one JSON object with keys valid (boolean) and reason (short string).\n\n"
            f"Question:\n{record['problem']}\n\nResponse:\n{record.get('response', '')}"
        )
        raw = self.client.complete(
            [{"role": "user", "content": prompt}],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        try:
            value = _first_json_object(raw)
            valid, reason, details = _strict_validation_payload(value)
            return ValidationResult(
                valid,
                reason,
                {"raw": raw, **(details or {})},
            )
        except (TypeError, ValueError):
            return ValidationResult(False, "invalid_llm_judge_output", {"raw": raw})


class LLMRegenerator:
    def __init__(self, config: Mapping[str, Any]) -> None:
        self.client = OpenAICompatibleClient(config)
        self.temperature = float(config.get("temperature", 0.6))
        self.max_tokens = int(config.get("max_tokens", 32_768))

    def regenerate(self, record: Mapping[str, Any], failure_reason: str) -> str:
        prompt = (
            "Revise the response so that it solves the question and passes the stated check. "
            "Return only the revised response.\n\n"
            f"Question:\n{record['problem']}\n\n"
            f"Previous response:\n{record.get('response', '')}\n\n"
            f"Failed check:\n{failure_reason}"
        )
        return self.client.complete(
            [{"role": "user", "content": prompt}],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )


def build_validator(config: Mapping[str, Any]) -> Validator:
    validator_type = str(config.get("type", "format"))
    if validator_type == "format":
        return FormatValidator(config)
    if validator_type == "reference_answer":
        return ReferenceAnswerValidator(config)
    if validator_type == "math_verify":
        return MathVerifyValidator(config)
    if validator_type == "external_command":
        return ExternalCommandValidator(config)
    if validator_type == "llm_judge":
        return LLMJudgeValidator(config)
    raise ConfigurationError(f"Unknown validator type: {validator_type}")


def validate_and_repair(
    records: list[dict[str, Any]],
    config: Mapping[str, Any],
    *,
    validators: Mapping[str, Validator] | None = None,
    regenerator: Regenerator | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not bool(config.get("enabled", True)):
        return records, []

    if validators is None:
        route_configs = config.get("routes", {})
        if not isinstance(route_configs, Mapping):
            raise ConfigurationError("validation.routes must be an object")
        validators = {
            str(route): build_validator(route_config)
            for route, route_config in route_configs.items()
        }
    if regenerator is None and bool(config.get("regeneration", {}).get("enabled", False)):
        regenerator = LLMRegenerator(config["regeneration"])

    fallback_route = str(config.get("fallback_route", "format"))
    max_regenerations = int(config.get("max_regenerations", 8))
    if max_regenerations < 0:
        raise ConfigurationError("max_regenerations must be non-negative")

    valid_records: list[dict[str, Any]] = []
    audit: list[dict[str, Any]] = []
    for original in records:
        record = deepcopy(original)
        route = str(record.get("validator_route", fallback_route))
        validator = validators.get(route) or validators.get(fallback_route)
        if validator is None:
            raise ConfigurationError(
                f"No validator configured for route {route!r} or fallback {fallback_route!r}"
            )

        attempts: list[dict[str, Any]] = []
        result = validator.validate(record)
        attempts.append({"regeneration": 0, **asdict(result)})
        regeneration_count = 0
        while not result.valid and regeneration_count < max_regenerations and regenerator:
            regeneration_count += 1
            record["response"] = regenerator.regenerate(record, result.reason)
            result = validator.validate(record)
            attempts.append({"regeneration": regeneration_count, **asdict(result)})

        entry = {
            "id": record["id"],
            "route": route,
            "valid": result.valid,
            "regenerations": regeneration_count,
            "attempts": attempts,
        }
        audit.append(entry)
        if result.valid:
            record.setdefault("metadata", {})["validation"] = {
                "route": route,
                "regenerations": regeneration_count,
                "final_reason": result.reason,
            }
            valid_records.append(record)
    return valid_records, audit
