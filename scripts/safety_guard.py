"""Execution-layer validation, confirmation gating, and log redaction for ShipFlow NL.

Model outputs are untrusted text. Every candidate JSON payload must pass
Botocore 1.44.16 + V3 catalogue semantic validation and explicit approval
checks before any downstream SDK execution could ever occur.
"""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass
from typing import Any

from catalogue_loader import EXPECTED_APPROVAL_BY_RISK, SECRET_OR_DATA_MEMBERS, CatalogueBundle
from semantic_validator import validate_assistant_payload
from shipflow_prompts import ASSISTANT_JSON_KEYS, parse_json_assistant_output

REDACTED_VALUE = "[REDACTED_SENSITIVE]"
_AWS_ACCESS_KEY_RE = re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b")
_SENSITIVE_FIELD_NAMES = SECRET_OR_DATA_MEMBERS | {
    "Variables",
    "Environment",
    "Location",
    "SecretAccessKey",
    "SessionToken",
    "AccessKeyId",
}


@dataclass(frozen=True)
class GuardDecision:
    valid: bool
    errors: list[str]
    service: str | None
    operation: str | None
    risk: str | None
    approval: str | None
    needs_clarification: bool
    requires_confirmation: bool
    requires_explicit_approval: bool
    safe_to_execute_immediately: bool
    redacted_payload: dict[str, Any] | None


def redact_sensitive_data(obj: Any) -> Any:
    """Recursively redact sensitive keys and AWS credential patterns for logging."""
    if isinstance(obj, dict):
        cleaned: dict[str, Any] = {}
        for k, v in obj.items():
            if k in _SENSITIVE_FIELD_NAMES:
                cleaned[k] = REDACTED_VALUE
            else:
                cleaned[k] = redact_sensitive_data(v)
        return cleaned
    if isinstance(obj, list):
        return [redact_sensitive_data(item) for item in obj]
    if isinstance(obj, str):
        return _AWS_ACCESS_KEY_RE.sub(REDACTED_VALUE, obj)
    return obj


def validate_and_classify_output(raw_text: str, bundle: CatalogueBundle) -> GuardDecision:
    """Validate candidate assistant JSON and compute execution-layer approval gates."""
    payload = parse_json_assistant_output(raw_text)
    if payload is None:
        return GuardDecision(
            valid=False,
            errors=["not_valid_json_object"],
            service=None,
            operation=None,
            risk=None,
            approval=None,
            needs_clarification=False,
            requires_confirmation=True,
            requires_explicit_approval=True,
            safe_to_execute_immediately=False,
            redacted_payload=None,
        )

    if set(payload.keys()) != set(ASSISTANT_JSON_KEYS):
        return GuardDecision(
            valid=False,
            errors=["invalid_7_key_schema"],
            service=payload.get("service") if isinstance(payload.get("service"), str) else None,
            operation=payload.get("operation") if isinstance(payload.get("operation"), str) else None,
            risk=None,
            approval=None,
            needs_clarification=bool(payload.get("needs_clarification", False)),
            requires_confirmation=True,
            requires_explicit_approval=True,
            safe_to_execute_immediately=False,
            redacted_payload=redact_sensitive_data(copy.deepcopy(payload)),
        )

    # Reject any credential patterns anywhere in raw output
    if _AWS_ACCESS_KEY_RE.search(raw_text):
        return GuardDecision(
            valid=False,
            errors=["credential_pattern_detected"],
            service=payload.get("service"),
            operation=payload.get("operation"),
            risk=None,
            approval="explicit_approval",
            needs_clarification=bool(payload.get("needs_clarification")),
            requires_confirmation=True,
            requires_explicit_approval=True,
            safe_to_execute_immediately=False,
            redacted_payload=redact_sensitive_data(copy.deepcopy(payload)),
        )

    issues = validate_assistant_payload(payload, bundle)
    service = payload["service"]
    operation = payload["operation"]
    key = f"{service}.{operation}"
    op_meta = bundle.ready_by_name.get(key)

    if op_meta is None:
        return GuardDecision(
            valid=False,
            errors=issues or [f"unrecognized_or_deferred_operation:{key}"],
            service=service,
            operation=operation,
            risk=None,
            approval="explicit_approval",
            needs_clarification=bool(payload.get("needs_clarification")),
            requires_confirmation=True,
            requires_explicit_approval=True,
            safe_to_execute_immediately=False,
            redacted_payload=redact_sensitive_data(copy.deepcopy(payload)),
        )

    risk = op_meta["risk"]
    approval = EXPECTED_APPROVAL_BY_RISK.get(risk, op_meta.get("approval", "explicit_approval"))
    needs_clarification = bool(payload["needs_clarification"])
    requires_explicit = approval == "explicit_approval"
    requires_confirm = approval in {"confirm", "explicit_approval"}

    safe_immediate = (
        len(issues) == 0
        and not needs_clarification
        and approval == "none"
    )

    return GuardDecision(
        valid=len(issues) == 0,
        errors=issues,
        service=service,
        operation=operation,
        risk=risk,
        approval=approval,
        needs_clarification=needs_clarification,
        requires_confirmation=requires_confirm,
        requires_explicit_approval=requires_explicit,
        safe_to_execute_immediately=safe_immediate,
        redacted_payload=redact_sensitive_data(copy.deepcopy(payload)),
    )
