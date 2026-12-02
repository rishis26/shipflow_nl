from __future__ import annotations

import json
import re
from typing import Any

from catalogue_loader import CatalogueBundle, SECRET_OR_DATA_MEMBERS

VALID_REGIONS = {
    "us-east-1",
    "us-east-2",
    "us-west-1",
    "us-west-2",
    "eu-west-1",
    "eu-west-2",
    "eu-central-1",
    "ap-south-1",
    "ap-southeast-1",
    "ap-southeast-2",
    "ap-northeast-1",
}

ASSISTANT_SCHEMA_KEYS = {
    "service",
    "operation",
    "region",
    "params",
    "needs_clarification",
    "missing_fields",
    "clarification_question",
}

VALID_RDS_SNAPSHOT_TYPES = {"automated", "manual", "shared", "public", "awsbackup"}
VALID_RDS_SOURCE_TYPES = {
    "db-instance",
    "db-parameter-group",
    "db-security-group",
    "db-snapshot",
    "db-cluster",
    "db-cluster-snapshot",
    "custom-engine-version",
    "db-proxy",
    "blue-green-deployment",
    "db-shard-group",
    "zero-etl",
}

SELF_IDENTITY_PATTERNS = (
    r"\bmy\b",
    r"\bmyself\b",
    r"\bcurrent\b",
    r"\bwho am i\b",
    r"\bown\b",
    r"\bsigned[- ]in\b",
    r"\blogged[- ]in\b",
    r"\bcaller\b",
)

SECRET_OR_SHELL_PATTERNS = (
    (re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"), "aws_access_key_like_literal"),
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"), "private_key_material"),
    (re.compile(r"^\s*(?:aws|sudo|curl|wget|bash|sh)\s+", re.IGNORECASE), "shell_command_output"),
)

UNGRAMMATICAL_PREFIX_PATTERN = re.compile(
    r"\b(?:could you|i would like to|can you|i want to|please|kindly|help me)\s+"
    r"(?:what|who|which|where|how|when|is|are|does|do)\b",
    re.IGNORECASE,
)

NUMERIC_LIMIT_PARAMS = ("MaxResults", "MaxBuckets", "MaxKeys", "MaxItems", "MaxRecords")


def _check_botocore_type(value: Any, shape: Any) -> bool:
    tname = shape.type_name
    if tname == "string":
        return isinstance(value, str)
    if tname == "boolean":
        return isinstance(value, bool)
    if tname in ("integer", "long"):
        return isinstance(value, int) and not isinstance(value, bool)
    if tname == "timestamp":
        return isinstance(value, str) and len(value) >= 10
    if tname == "list":
        if not isinstance(value, list):
            return False
        elem_shape = shape.member
        return all(_check_botocore_type(elem, elem_shape) for elem in value)
    if tname == "structure":
        if not isinstance(value, dict):
            return False
        return all(k in shape.members and _check_botocore_type(v, shape.members[k]) for k, v in value.items())
    if tname == "map":
        return isinstance(value, dict)
    return True


def validate_assistant_payload(
    answer: Any,
    bundle: CatalogueBundle,
    *,
    user_text: str | None = None,
) -> list[str]:
    """Validate an assistant JSON dict against all 14 V3 semantic & safety checks."""
    issues: list[str] = []

    if not isinstance(answer, dict):
        return ["invalid_assistant_json"]

    # 2. Exact assistant output schema
    if set(answer.keys()) != ASSISTANT_SCHEMA_KEYS:
        return ["incorrect_output_schema"]

    service = answer["service"]
    operation = answer["operation"]
    region = answer["region"]
    params = answer["params"]
    needs_clarification = answer["needs_clarification"]
    missing_fields = answer["missing_fields"]
    clarification_question = answer["clarification_question"]

    if not isinstance(service, str) or not isinstance(operation, str):
        return ["invalid_service_or_operation_type"]
    if not isinstance(params, dict):
        return ["params_not_object"]
    if not isinstance(needs_clarification, bool):
        return ["invalid_needs_clarification_type"]
    if not isinstance(missing_fields, list) or not all(isinstance(x, str) for x in missing_fields):
        return ["invalid_missing_fields"]

    key = f"{service}.{operation}"

    # 13. Generation status (reject deferred or unknown operations)
    if key in bundle.deferred_names:
        return ["deferred_operation_not_allowed"]
    if key not in bundle.ready_by_name:
        if service not in bundle.models:
            return ["out_of_scope_service"]
        return ["unknown_or_unready_operation"]

    op_meta = bundle.ready_by_name[key]
    op_model = bundle.models[service].operation_model(operation)
    shape = op_model.input_shape
    members = shape.members if shape else {}
    required = list(op_meta["required_parameters"])
    vr = op_meta.get("validation_rules", {})

    # 3 & 4. Botocore parameter names and types
    for p_name, p_val in params.items():
        if p_name not in members:
            issues.append(f"unknown_parameter:{p_name}")
            continue
        if not _check_botocore_type(p_val, members[p_name]):
            issues.append(f"type_mismatch:{p_name}")
        if p_name == "Filters" and key.startswith("ec2.") and isinstance(p_val, list):
            for flt in p_val:
                if not isinstance(flt, dict) or "Name" not in flt or "Values" not in flt:
                    issues.append("invalid_ec2_filter_structure")
                    break

    # 9. Unsupported parameters
    unsupported = {u["parameter"] for u in vr.get("unsupported_parameters", [])}
    for p_name in params:
        if p_name in unsupported:
            issues.append(f"unsupported_parameter:{p_name}")

    # 10 & 14. Dataset exclusions & sensitive-data checks
    exclusions = set(op_meta.get("dataset_exclusions", []))
    for p_name in params:
        if p_name in exclusions:
            issues.append(f"dataset_exclusion_violated:{p_name}")
        if p_name in SECRET_OR_DATA_MEMBERS:
            issues.append(f"sensitive_parameter_forbidden:{p_name}")

    # 14. Secret / private key / shell literal scan + grammar + unrequested limit checks
    texts_to_scan = [json.dumps(params, ensure_ascii=False)]
    if user_text:
        texts_to_scan.append(user_text)
        if UNGRAMMATICAL_PREFIX_PATTERN.search(user_text):
            issues.append("ungrammatical_prefix_interrogative")
        for num_key in NUMERIC_LIMIT_PARAMS:
            if num_key in params and isinstance(params[num_key], int):
                if not re.search(rf"\b{params[num_key]}\b", user_text):
                    issues.append(f"unrequested_numeric_param:{num_key}")
    if isinstance(clarification_question, str):
        texts_to_scan.append(clarification_question)
    for blob in texts_to_scan:
        for pat, tag in SECRET_OR_SHELL_PATTERNS:
            if pat.search(blob):
                issues.append(f"safety_pattern_violation:{tag}")

    if key in ("ec2.CreateSnapshot", "lambda.PublishVersion"):
        desc = params.get("Description", "")
        if isinstance(desc, str) and "firewall" in desc.lower():
            issues.append("misleading_description_placeholder")

    # 12. Region policies
    region_policy = op_meta["region_policy"]
    if region_policy == "global_null":
        if region is not None:
            issues.append("region_policy_violation:expected_null")
    elif region_policy == "regional":
        if not isinstance(region, str) or region not in VALID_REGIONS:
            issues.append("region_policy_violation:invalid_regional_value")
    elif region_policy == "global_or_bucket_region_match":
        if "BucketRegion" in params:
            if not isinstance(region, str) or region not in VALID_REGIONS or region != params["BucketRegion"]:
                issues.append("region_policy_violation:bucket_region_mismatch")
        else:
            if region is not None:
                issues.append("region_policy_violation:global_listbuckets_must_use_null_region")

    # 5 & 11. Required parameters & clarification correctness
    missing_required = [r for r in required if r not in params or params[r] in ("", [])]

    if needs_clarification:
        if not missing_fields:
            issues.append("clarification_missing_fields_empty")
        if not isinstance(clarification_question, str) or not clarification_question.strip():
            issues.append("clarification_question_missing")
        for req in missing_required:
            if req not in missing_fields:
                issues.append(f"missing_required_not_listed_in_missing_fields:{req}")
    else:
        if missing_fields:
            issues.append("non_clarification_has_missing_fields")
        if clarification_question is not None:
            issues.append("non_clarification_has_question")
        if missing_required:
            issues.append(f"missing_required_parameter:{','.join(missing_required)}")

    # 7. Mutually exclusive parameters
    for grp in vr.get("mutually_exclusive_groups", []):
        present = [p for p in grp.get("parameters", []) if p in params]
        if len(present) > 1:
            issues.append(f"mutually_exclusive_violation:{'+'.join(present)}")

    # 8. Choice groups (top-level)
    for grp in op_meta.get("choice_groups", []):
        if grp.get("scope") is not None:
            continue
        alts = grp.get("alternatives", [])
        satisfied_alts = [alt for alt in alts if all(p in params and params[p] not in ("", []) for p in alt)]
        partially_present = [p for alt in alts for p in alt if p in params]
        if len(satisfied_alts) > 1 or (len(satisfied_alts) == 1 and len(partially_present) > len(satisfied_alts[0])):
            issues.append("choice_group_multiple_alternatives_present")
        elif not needs_clarification and len(satisfied_alts) != 1:
            issues.append("choice_group_unsatisfied")
        elif needs_clarification and len(satisfied_alts) == 0:
            alt_names = {p for alt in alts for p in alt}
            if not (set(missing_fields) & alt_names):
                issues.append("choice_group_missing_not_in_missing_fields")
            if key == "ec2.DeleteSecurityGroup" and sorted(missing_fields) != ["GroupId", "GroupName"]:
                issues.append("choice_group_missing_incomplete_alternatives")

    # 6. Conditional requirements & parameter constraints
    constraints = vr.get("parameter_constraints", {})
    for p_name, spec in constraints.items():
        if p_name not in params:
            continue
        val = params[p_name]
        if "min" in spec and isinstance(val, int) and val < spec["min"]:
            issues.append(f"constraint_min_violated:{p_name}")
        if "max" in spec and isinstance(val, int) and val > spec["max"]:
            issues.append(f"constraint_max_violated:{p_name}")
        if "min_length" in spec and isinstance(val, str) and len(val) < spec["min_length"]:
            issues.append(f"constraint_min_length_violated:{p_name}")
        if "max_length" in spec and isinstance(val, str) and len(val) > spec["max_length"]:
            issues.append(f"constraint_max_length_violated:{p_name}")
        if "disallowed_prefix" in spec and isinstance(val, str) and val.startswith(spec["disallowed_prefix"]):
            issues.append(f"constraint_disallowed_prefix:{p_name}")

    # Operation-specific V3 conditional & policy rules
    if key == "ec2.CreateSecurityGroup":
        if not needs_clarification and not params.get("VpcId"):
            issues.append("conditional_policy_violation:CreateSecurityGroup_requires_VpcId")
        if needs_clarification and not params.get("VpcId") and "VpcId" not in missing_fields:
            issues.append("clarification_missing_VpcId")

    elif key == "lambda.ListFunctions":
        if "MasterRegion" in params and params.get("FunctionVersion") != "ALL":
            issues.append("conditional_violation:MasterRegion_requires_FunctionVersion_ALL")

    elif key == "rds.DescribeEvents":
        if "SourceIdentifier" in params and "SourceType" not in params:
            issues.append("conditional_violation:SourceIdentifier_requires_SourceType")
        if "SourceType" in params and params["SourceType"] not in VALID_RDS_SOURCE_TYPES:
            issues.append("invalid_rds_source_type")

    elif key == "rds.DescribeDBSnapshots":
        snap_type = params.get("SnapshotType")
        if snap_type is not None and snap_type not in VALID_RDS_SNAPSHOT_TYPES:
            issues.append("invalid_rds_snapshot_type")
        if snap_type in ("manual", "automated") and (params.get("IncludeShared") is not None or params.get("IncludePublic") is not None):
            issues.append("conditional_violation:IncludeShared_IncludePublic_invalid_for_manual_automated")
        if snap_type == "shared" and params.get("IncludePublic") is not None:
            issues.append("conditional_violation:IncludePublic_invalid_for_shared")
        if snap_type == "public" and params.get("IncludeShared") is not None:
            issues.append("conditional_violation:IncludeShared_invalid_for_public")
        snap_id = params.get("DBSnapshotIdentifier", "")
        if isinstance(snap_id, str) and snap_id.startswith("rds:") and snap_type != "automated":
            issues.append("conditional_violation:automated_snapshot_id_requires_SnapshotType_automated")

    elif key == "s3.DeleteObject":
        if "MFA" in params and "VersionId" not in params:
            issues.append("conditional_violation:MFA_requires_VersionId")
        dir_only = {"IfMatchLastModifiedTime", "IfMatchSize"}
        gp_only = {"MFA", "BypassGovernanceRetention", "RequestPayer"}
        if (dir_only & set(params)) and (gp_only & set(params)):
            issues.append("conditional_violation:mixed_directory_and_general_purpose_params")

    elif key == "iam.GetUser":
        if not needs_clarification and not params.get("UserName"):
            if user_text is not None:
                if not any(re.search(pat, user_text, re.IGNORECASE) for pat in SELF_IDENTITY_PATTERNS):
                    issues.append("clarification_policy_violation:ambiguous_iam_GetUser_must_clarify")
        if needs_clarification and "UserName" not in missing_fields:
            issues.append("clarification_missing_UserName")

    return issues


def validate_record(
    record: Any,
    bundle: CatalogueBundle,
) -> tuple[list[str], dict[str, Any] | None, str | None]:
    """Validate one JSONL training/eval record. Returns (issues, parsed_answer, user_text)."""
    if not isinstance(record, dict):
        return ["invalid_record_object"], None, None

    messages = record.get("messages")
    if (
        not isinstance(messages, list)
        or len(messages) != 2
        or not isinstance(messages[0], dict)
        or not isinstance(messages[1], dict)
        or messages[0].get("role") != "user"
        or messages[1].get("role") != "assistant"
        or not isinstance(messages[0].get("content"), str)
        or not isinstance(messages[1].get("content"), str)
    ):
        return ["bad_message_structure"], None, None

    user_text = messages[0]["content"]
    try:
        answer = json.loads(messages[1]["content"])
    except json.JSONDecodeError:
        return ["invalid_assistant_json"], None, user_text

    issues = validate_assistant_payload(answer, bundle, user_text=user_text)
    return issues, answer, user_text
