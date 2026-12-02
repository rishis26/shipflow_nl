from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import botocore
import botocore.session

DEFAULT_V3_CATALOGUE_PATH = Path("reports/catalogue/full_v2_operation_catalogue_v3.json")
EXPECTED_BOTOCORE_VERSION = "1.44.16"
EXPECTED_TOTAL_OPERATIONS = 71
EXPECTED_READY_OPERATIONS = 50
EXPECTED_DEFERRED_OPERATIONS = 21

VALID_RISKS = {
    "read_only",
    "creates_resource",
    "modifies_resource",
    "permission_change",
    "side_effecting",
    "destructive",
}
EXPECTED_APPROVAL_BY_RISK = {
    "read_only": "none",
    "creates_resource": "confirm",
    "modifies_resource": "confirm",
    "side_effecting": "confirm",
    "permission_change": "explicit_approval",
    "destructive": "explicit_approval",
}
VALID_REGION_POLICIES = {
    "regional",
    "global_null",
    "location_constraint",
    "global_or_bucket_region_match",
}
SIMPLE_TYPES = {"string", "boolean", "integer", "long"}
SECRET_OR_DATA_MEMBERS = {
    "MasterUserPassword",
    "ZipFile",
    "Body",
    "Payload",
    "SecretString",
    "Password",
    "SecretAccessKey",
}


class CatalogueValidationError(ValueError):
    """Raised when the V3 operation catalogue fails structural or Botocore checks."""


@dataclass(frozen=True)
class CatalogueBundle:
    path: Path
    botocore_version: str
    metadata: dict[str, Any]
    all_operations: list[dict[str, Any]]
    ready_operations: list[dict[str, Any]]
    deferred_operations: list[dict[str, Any]]
    all_by_name: dict[str, dict[str, Any]]
    ready_by_name: dict[str, dict[str, Any]]
    deferred_names: set[str]
    models: dict[str, Any]


def _member_is_complex(member_shape: Any) -> bool:
    if member_shape.type_name == "list":
        return member_shape.member.type_name not in SIMPLE_TYPES
    return member_shape.type_name not in SIMPLE_TYPES


def _scope_members(op_model: Any, scope: str | None) -> dict[str, Any] | None:
    shape = op_model.input_shape
    if shape is None:
        return None
    if scope is None:
        return shape.members
    holder = shape.members.get(scope)
    return getattr(holder, "members", None) if holder is not None else None


def load_v3_catalogue(
    catalogue_path: Path | str = DEFAULT_V3_CATALOGUE_PATH,
    *,
    expected_botocore: str = EXPECTED_BOTOCORE_VERSION,
) -> CatalogueBundle:
    """Load and validate the V3 operation catalogue against Botocore 1.44.16."""
    path = Path(catalogue_path)
    if not path.exists():
        raise CatalogueValidationError(f"V3 catalogue not found: {path}")

    if botocore.__version__ != expected_botocore:
        raise CatalogueValidationError(
            f"Expected Botocore {expected_botocore}, installed {botocore.__version__}."
        )

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise CatalogueValidationError(f"Invalid JSON in {path}: {exc}") from exc

    if not isinstance(raw, dict) or not isinstance(raw.get("operations"), list):
        raise CatalogueValidationError(f"Catalogue {path} must be a JSON object with an 'operations' list.")

    if raw.get("botocore_version") != expected_botocore:
        raise CatalogueValidationError(
            f"Catalogue botocore_version={raw.get('botocore_version')} != {expected_botocore}."
        )

    all_ops: list[dict[str, Any]] = raw["operations"]
    if len(all_ops) != EXPECTED_TOTAL_OPERATIONS:
        raise CatalogueValidationError(
            f"Expected {EXPECTED_TOTAL_OPERATIONS} operations, found {len(all_ops)}."
        )

    names = [f"{op['service']}.{op['operation']}" for op in all_ops]
    duplicates = sorted(name for name, count in Counter(names).items() if count > 1)
    if duplicates:
        raise CatalogueValidationError(f"Duplicate operations in catalogue: {duplicates}")

    session = botocore.session.get_session()
    models: dict[str, Any] = {}
    errors: list[str] = []

    for op in all_ops:
        svc = op["service"]
        op_name = op["operation"]
        key = f"{svc}.{op_name}"

        if svc not in models:
            models[svc] = session.get_service_model(svc)
        model = models[svc]

        if op_name not in model.operation_names:
            errors.append(f"{key}: missing from Botocore {botocore.__version__}")
            continue

        op_model = model.operation_model(op_name)
        shape = op_model.input_shape
        members = list(shape.members) if shape else []
        required = list(shape.required_members) if shape else []
        optional = [m for m in members if m not in required]

        if op.get("required_parameters") != required:
            errors.append(f"{key}: required_parameters {op.get('required_parameters')} != Botocore {required}")
        if op.get("optional_parameters") != optional:
            errors.append(f"{key}: optional_parameters differs from Botocore")

        risk = op.get("risk")
        if risk not in VALID_RISKS:
            errors.append(f"{key}: unknown risk '{risk}'")
        elif op.get("approval") != EXPECTED_APPROVAL_BY_RISK[risk]:
            errors.append(f"{key}: approval '{op.get('approval')}' mismatches risk '{risk}'")

        if op.get("destructive") != (risk == "destructive"):
            errors.append(f"{key}: destructive flag mismatches risk")

        region_policy = op.get("region_policy")
        if region_policy not in VALID_REGION_POLICIES:
            errors.append(f"{key}: unknown region_policy '{region_policy}'")
        if svc == "iam" and region_policy != "global_null":
            errors.append(f"{key}: IAM must use region_policy 'global_null'")
        if svc != "iam" and region_policy == "global_null":
            errors.append(f"{key}: global_null is allowed only for IAM")

        status = op.get("generation_status")
        if status not in ("ready", "deferred"):
            errors.append(f"{key}: invalid generation_status '{status}'")
        if status == "deferred" and not op.get("deferral_reason"):
            errors.append(f"{key}: deferred operation missing deferral_reason")
        if status == "ready" and shape is not None:
            complex_req = [r for r in required if _member_is_complex(shape.members[r])]
            if complex_req:
                errors.append(f"{key}: ready operation has complex required params {complex_req}")

        for idx, grp in enumerate(op.get("choice_groups", []), start=1):
            members_here = _scope_members(op_model, grp.get("scope"))
            if members_here is None:
                errors.append(f"{key}: choice group {idx} invalid scope '{grp.get('scope')}'")
                continue
            for alt in grp.get("alternatives", []):
                for name in alt:
                    if name not in members_here:
                        errors.append(f"{key}: choice group {idx} unknown parameter '{name}'")
                    elif status == "ready" and _member_is_complex(members_here[name]):
                        errors.append(f"{key}: ready operation has complex choice param '{name}'")

        excluded = set(op.get("dataset_exclusions", []))
        unknown_excl = sorted(excluded - set(members))
        if unknown_excl:
            errors.append(f"{key}: unknown dataset_exclusions {unknown_excl}")
        for m in members:
            if m in SECRET_OR_DATA_MEMBERS and m not in excluded:
                errors.append(f"{key}: secret/data member '{m}' missing from dataset_exclusions")

        if op.get("sensitive"):
            text = " ".join(
                op.get("semantic_requirements", [])
                + [op.get("output_policy") or "", op.get("execution_policy") or ""]
            ).lower()
            if "log" not in text:
                errors.append(f"{key}: sensitive operation lacks logging/redaction rule")

        sugg = op.get("suggested_examples")
        if not isinstance(sugg, int) or sugg <= 0:
            errors.append(f"{key}: suggested_examples must be a positive integer")

    if errors:
        raise CatalogueValidationError("V3 catalogue validation failed:\n  " + "\n  ".join(errors))

    ready_ops = [op for op in all_ops if op["generation_status"] == "ready"]
    deferred_ops = [op for op in all_ops if op["generation_status"] == "deferred"]

    if len(ready_ops) != EXPECTED_READY_OPERATIONS:
        raise CatalogueValidationError(
            f"Expected {EXPECTED_READY_OPERATIONS} ready operations, found {len(ready_ops)}."
        )
    if len(deferred_ops) != EXPECTED_DEFERRED_OPERATIONS:
        raise CatalogueValidationError(
            f"Expected {EXPECTED_DEFERRED_OPERATIONS} deferred operations, found {len(deferred_ops)}."
        )

    all_by_name = {f"{op['service']}.{op['operation']}": op for op in all_ops}
    ready_by_name = {f"{op['service']}.{op['operation']}": op for op in ready_ops}
    deferred_names = {f"{op['service']}.{op['operation']}" for op in deferred_ops}

    return CatalogueBundle(
        path=path,
        botocore_version=botocore.__version__,
        metadata={k: v for k, v in raw.items() if k != "operations"},
        all_operations=all_ops,
        ready_operations=ready_ops,
        deferred_operations=deferred_ops,
        all_by_name=all_by_name,
        ready_by_name=ready_by_name,
        deferred_names=deferred_names,
        models=models,
    )
