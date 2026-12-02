import json
import os
import sys
from collections import Counter

import botocore
import botocore.session

INPUT_PATH = "reports/catalogue/full_v2_operation_catalogue_reviewed.json"
PROPOSAL_PATH = "reports/catalogue/full_v2_operation_catalogue_reviewed_v2.json"
REPORT_PATH = "reports/catalogue/full_v2_operation_catalogue_review_v2.json"
EXPECTED_BOTOCORE = "1.44.16"
EXPECTED_OPERATIONS = 71

SIMPLE_TYPES = {"string", "boolean", "integer", "long"}
RISKS = ["read_only", "creates_resource", "modifies_resource",
         "permission_change", "side_effecting", "destructive"]
EXPECTED_APPROVAL = {
    "read_only": "none",
    "creates_resource": "confirm",
    "modifies_resource": "confirm",
    "side_effecting": "confirm",
    "permission_change": "explicit_approval",
    "destructive": "explicit_approval",
}
REGION_POLICIES = {"regional", "global_null", "location_constraint"}

# Members that hold secrets or user data. They must never appear in training data.
DATASET_EXCLUDED_MEMBERS = {"MasterUserPassword", "ZipFile", "Body", "Payload",
                            "SecretString", "Password", "SecretAccessKey"}

# Corrections. "choice_groups" = each group has alternatives; exactly one alternative
# applies, and members inside one alternative must be supplied together.
PATCHES = {
    "lambda.UpdateFunctionCode": {
        "choice_groups": [{"scope": None, "alternatives": [["ZipFile"], ["S3Bucket", "S3Key"], ["ImageUri"]]}],
        "user_inputs_required": ["function name",
                                 "code source: zip file, S3 location, or container image URI (all from user)"],
        "clarify_when_missing": ["function name",
                                 "code source (zip file, S3 location, or container image URI)"],
        "semantic_requirements": [
            "Exactly one code source: ZipFile (zip content from the user), S3Bucket with S3Key (object named by the user), or ImageUri (container image named by the user).",
            "Never invent a code artifact, S3 location or image URI.",
            "Replacing code changes what runs. Requires confirmation.",
        ],
        "dataset_exclusions": ["ZipFile"],
        "reason": "ZipFileBytes is not a Botocore parameter; the zip input is ZipFile. S3Bucket and S3Key are one alternative, ImageUri is the container-image alternative, and they are mutually exclusive.",
    },
    "lambda.CreateFunction": {
        "must_require": ["FunctionName", "Role", "Code"],
        "choice_groups": [{"scope": "Code", "alternatives": [["ZipFile"], ["S3Bucket", "S3Key"], ["ImageUri"]]}],
        "user_inputs_required": ["function name", "execution role ARN (existing, from user)",
                                 "code source (zip file, S3 location, or container image URI)"],
        "clarify_when_missing": ["function name", "execution role ARN", "code source"],
        "semantic_requirements": [
            "Role must be an existing IAM role ARN supplied by the user. Never invent one.",
            "Code must use exactly one source (ZipFile, S3Bucket with S3Key, or ImageUri), all supplied by the user.",
            "Creating a function is a resource creation. Confirm before running.",
        ],
        "dataset_exclusions": ["Code"],
        "reason": "Code is a nested structure with three alternative sources. Role is required and must be a real ARN from the user.",
    },
    "ec2.RunInstances": {
        "must_require": ["MinCount", "MaxCount"],
        "reason": "Botocore requires MinCount and MaxCount. The image-or-launch-template rule is an exactly-one choice group (converted from v1).",
    },
    "ec2.AuthorizeSecurityGroupIngress": {
        "choice_groups": [
            {"scope": None, "alternatives": [["GroupId"], ["GroupName"]]},
            {"scope": None, "alternatives": [["IpPermissions"], ["IpProtocol", "FromPort", "ToPort", "CidrIp"]]},
        ],
        "reason": "Two independent choices: which group (GroupId or GroupName), and how the rule is given (IpPermissions list, or the legacy single-rule fields). The two styles must not be mixed.",
    },
    "s3.GetObject": {
        "risk": "creates_resource",
        "user_inputs_required": ["bucket name", "object key"],
        "semantic_requirements": [
            "A download writes a file to the local disk, so it is treated as creating a local file and needs confirmation.",
            "The Python layer picks the save location (fixed downloads folder, sanitized file name, no overwrite). The model never chooses a local path.",
        ],
        "reason": "Downloads write to the local disk, so the risk is not read_only.",
    },
    "s3.PutObject": {
        "dataset_exclusions": ["Body"],
        "reason": "Upload content is user file data and must never enter training data.",
    },
    "lambda.Invoke": {
        "dataset_exclusions": ["Payload"],
        "reason": "Payloads can contain secrets or personal data, so they never enter training data.",
    },
    "ec2.CreateKeyPair": {
        "output_policy": "The private key is shown once in the terminal. Never logged, saved, or included in datasets or reports.",
        "reason": "The response contains a private key, so the output needs a handling rule.",
    },
    "rds.CreateDBInstance": {
        "must_require": ["DBInstanceIdentifier", "DBInstanceClass", "Engine"],
        "dataset_exclusions": ["MasterUserPassword"],
        "reason": "The master password is a secret. Required fields are checked against Botocore.",
    },
    "rds.ModifyDBInstance": {
        "dataset_exclusions": ["MasterUserPassword"],
        "reason": "MasterUserPassword is optional here, but it is still a secret.",
    },
}


def member_kind(shape):
    if shape.type_name == "list":
        return "simple" if shape.member.type_name in SIMPLE_TYPES else "complex"
    return "simple" if shape.type_name in SIMPLE_TYPES else "complex"


def scope_members(op_model, scope):
    shape = op_model.input_shape
    if shape is None:
        return None
    if scope is None:
        return shape.members
    member = shape.members.get(scope)
    return getattr(member, "members", None) if member is not None else None


def convert_one_of(op):
    new = dict(op)
    groups = new.pop("one_of", [])
    if groups and "choice_groups" not in new:
        new["choice_groups"] = [
            {"scope": None, "alternatives": [[name] for name in group]} for group in groups
        ]
    return new


def reason_for(key, field):
    patch = PATCHES.get(key, {})
    if field in patch and "reason" in patch:
        return patch["reason"]
    if field in ("one_of", "choice_groups"):
        return "Represented as choice_groups: each alternative lists members that must be supplied together, and exactly one alternative applies."
    if field == "approval":
        return "Approval aligned with the risk classification."
    if field == "destructive":
        return "Derived from risk."
    if field == "region_policy":
        return "IAM is a global service, so region is null."
    return "Set by review."


def build_v2(v1_ops):
    v2 = []
    for op in v1_ops:
        key = f"{op['service']}.{op['operation']}"
        new = convert_one_of(op)
        for field, value in PATCHES.get(key, {}).items():
            if field != "reason":
                new[field] = value
        if new["service"] == "iam":
            new["region_policy"] = "global_null"
        new["destructive"] = new["risk"] == "destructive"
        new["approval"] = EXPECTED_APPROVAL.get(new["risk"], new["approval"])
        v2.append(new)
    return v2


def diff_operation(key, before, after):
    entries = []
    for field in sorted(set(before) | set(after)):
        if field == "suggested_examples" or field.startswith("validation_"):
            continue
        b = before.get(field, "<absent>")
        a = after.get(field, "<absent>")
        if b != a:
            entries.append({"operation": key, "field": field, "before": b,
                            "after": a, "reason": reason_for(key, field)})
    return entries


def make_result(op, errs, warns, nested):
    status = "fail" if errs else ("pass_with_warnings" if warns else "pass")
    return {"service": op["service"], "operation": op["operation"],
            "validation_status": status, "errors": errs, "warnings": warns,
            "nested_members": nested}


def validate_operations(ops, session):
    models = {}
    results, global_errors, global_warnings = [], [], []

    names = [f"{o['service']}.{o['operation']}" for o in ops]
    duplicates = sorted(n for n, c in Counter(names).items() if c > 1)
    if duplicates:
        global_errors.append(f"duplicate operations: {duplicates}")
    if len(ops) != EXPECTED_OPERATIONS:
        global_errors.append(f"expected {EXPECTED_OPERATIONS} operations, found {len(ops)}")
    if botocore.__version__ != EXPECTED_BOTOCORE:
        global_errors.append(f"expected botocore {EXPECTED_BOTOCORE}, installed {botocore.__version__}")

    for op in ops:
        key = f"{op['service']}.{op['operation']}"
        errs, warns, nested = [], [], {}

        if op["service"] not in models:
            models[op["service"]] = session.get_service_model(op["service"])
        model = models[op["service"]]

        if op["operation"] not in model.operation_names:
            errs.append(f"{key}: not found in botocore {botocore.__version__}")
            results.append(make_result(op, errs, warns, nested))
            continue

        op_model = model.operation_model(op["operation"])
        shape = op_model.input_shape
        top_members = list(shape.members) if shape else []
        top_required = list(shape.required_members) if shape else []

        if top_required != op["required_parameters"]:
            errs.append(f"{key}: catalogue required {op['required_parameters']} differs from botocore {top_required}")
        expected_optional = [m for m in top_members if m not in top_required]
        if expected_optional != op["optional_parameters"]:
            errs.append(f"{key}: optional parameters differ from botocore")

        for name in op.get("must_require", []):
            if name not in top_required:
                errs.append(f"{key}: must_require '{name}' is not required by botocore")

        if op["risk"] not in RISKS:
            errs.append(f"{key}: unknown risk '{op['risk']}'")
        expected = EXPECTED_APPROVAL.get(op["risk"])
        if op["approval"] != expected:
            errs.append(f"{key}: approval '{op['approval']}' does not match risk '{op['risk']}' (expected '{expected}')")
        if op["destructive"] != (op["risk"] == "destructive"):
            errs.append(f"{key}: destructive flag does not match risk")

        region = op["region_policy"]
        if region not in REGION_POLICIES:
            errs.append(f"{key}: unknown region policy '{region}'")
        if op["service"] == "iam" and region != "global_null":
            errs.append(f"{key}: IAM operations must use global_null")
        if op["service"] != "iam" and region == "global_null":
            errs.append(f"{key}: global_null is only allowed for IAM")
        if region == "location_constraint" and key != "s3.CreateBucket":
            errs.append(f"{key}: location_constraint is only defined for s3.CreateBucket")

        if op["sensitive"] and not any("log" in s.lower() for s in op["semantic_requirements"]):
            errs.append(f"{key}: sensitive operation has no rule about logging")

        excluded = set(op.get("dataset_exclusions", []))
        for name in sorted(excluded):
            if name not in top_members:
                errs.append(f"{key}: dataset exclusion '{name}' is not a parameter in botocore")
        for name in top_members:
            if name in DATASET_EXCLUDED_MEMBERS and name not in excluded:
                errs.append(f"{key}: '{name}' holds secret or user data and must be listed in dataset_exclusions")

        complex_in_choice = False
        for index, group in enumerate(op.get("choice_groups", []), start=1):
            scope = group.get("scope")
            label = f"choice group {index}" + (f" (scope {scope})" if scope else "")
            members_here = scope_members(op_model, scope)
            if members_here is None:
                errs.append(f"{key}: {label} scope is not a structure in botocore")
                continue
            if scope is not None:
                nested[scope] = sorted(members_here)

            alternatives = group.get("alternatives", [])
            if len(alternatives) < 2:
                errs.append(f"{key}: {label} needs at least two alternatives")
            names_here = []
            for alt in alternatives:
                if not alt:
                    errs.append(f"{key}: {label} has an empty alternative")
                    continue
                for name in alt:
                    names_here.append(name)
                    if name not in members_here:
                        errs.append(f"{key}: {label} names '{name}', which is not a parameter in botocore")
                    elif member_kind(members_here[name]) == "complex":
                        complex_in_choice = True
            shared = sorted(n for n, c in Counter(names_here).items() if c > 1)
            if shared:
                errs.append(f"{key}: {label} alternatives are not mutually exclusive; shared: {shared}")
            if scope is None:
                overlap = sorted(set(names_here) & set(top_required))
                if overlap:
                    warns.append(f"{key}: {label} includes required parameter(s) {overlap}; confirm the choice still makes sense")

        status = op["generation_status"]
        if status not in ("ready", "deferred"):
            errs.append(f"{key}: unknown generation_status '{status}'")
        if status == "deferred" and not op.get("deferral_reason"):
            errs.append(f"{key}: deferred without a reason")
        if status == "ready":
            complex_required = [n for n in top_required if member_kind(shape.members[n]) == "complex"]
            if complex_required or complex_in_choice:
                errs.append(f"{key}: marked ready but needs complex input; defer it or add a builder")

        if not op.get("purpose"):
            errs.append(f"{key}: missing purpose")
        if not isinstance(op["suggested_examples"], int) or op["suggested_examples"] <= 0:
            errs.append(f"{key}: suggested_examples must be a positive integer")

        results.append(make_result(op, errs, warns, nested))

    return results, global_errors, global_warnings


def main():
    with open(INPUT_PATH, encoding="utf-8") as f:
        v1 = json.load(f)
    v1_ops = v1["operations"]
    v1_errors = v1.get("validation_errors", [])

    session = botocore.session.get_session()
    v2_ops = build_v2(v1_ops)
    results, global_errors, global_warnings = validate_operations(v2_ops, session)

    for op, res in zip(v2_ops, results):
        op["validation_status"] = res["validation_status"]
        op["validation_errors"] = res["errors"]
        op["validation_warnings"] = res["warnings"]
        op["botocore_nested_members"] = res["nested_members"]

    change_log = []
    for before, after in zip(v1_ops, v2_ops):
        change_log.extend(diff_operation(f"{after['service']}.{after['operation']}", before, after))

    all_errors = global_errors + [e for r in results for e in r["errors"]]
    all_warnings = global_warnings + [w for r in results for w in r["warnings"]]
    passed = not all_errors

    if passed and not all_warnings:
        verdict = "AUTOMATED CHECKS PASSED. Human semantic review is still required before generation."
    elif passed:
        verdict = "AUTOMATED CHECKS PASSED WITH WARNINGS. Review warnings before generation."
    else:
        verdict = "NOT VALIDATED. See validation_errors."

    ready = [o for o in v2_ops if o["generation_status"] == "ready"]
    deferred = [o for o in v2_ops if o["generation_status"] == "deferred"]
    names = lambda ops: [f"{o['service']}.{o['operation']}" for o in ops]

    previous = [{"v1_error": e,
                 "reproduced_in_v2": e in set(all_errors)} for e in v1_errors]

    totals = {
        "operations": len(v2_ops),
        "by_service": dict(Counter(o["service"] for o in v2_ops)),
        "ready_operations": len(ready),
        "deferred_operations": len(deferred),
        "suggested_examples_all": sum(o["suggested_examples"] for o in v2_ops),
        "suggested_examples_ready": sum(o["suggested_examples"] for o in ready),
        "risk_distribution_all": dict(Counter(o["risk"] for o in v2_ops)),
        "risk_distribution_ready": dict(Counter(o["risk"] for o in ready)),
        "approval_distribution_all": dict(Counter(o["approval"] for o in v2_ops)),
        "approval_distribution_ready": dict(Counter(o["approval"] for o in ready)),
        "validation_status_counts": dict(Counter(r["validation_status"] for r in results)),
        "deferred_list": names(deferred),
        "sensitive_operations": [n for n, o in zip(names(v2_ops), v2_ops) if o["sensitive"]],
    }

    proposal = {
        "status": "REVIEWED PROPOSAL v2 - awaiting human approval. Dataset not generated. v1 and the original catalogue were not modified.",
        "source": INPUT_PATH,
        "botocore_version": botocore.__version__,
        "operations": v2_ops,
    }

    report = {
        "verdict": verdict,
        "botocore_version": botocore.__version__,
        "expected_botocore_version": EXPECTED_BOTOCORE,
        "operation_count": len(v2_ops),
        "expected_operation_count": EXPECTED_OPERATIONS,
        "validation_errors": all_errors,
        "warnings": all_warnings,
        "previous_v1_errors": previous,
        "operations": [
            {
                "name": f"{r['service']}.{r['operation']}",
                "validation_status": r["validation_status"],
                "errors": r["errors"],
                "warnings": r["warnings"],
                "risk": o["risk"],
                "approval": o["approval"],
                "generation_status": o["generation_status"],
                "suggested_examples": o["suggested_examples"],
            }
            for r, o in zip(results, v2_ops)
        ],
        "totals": totals,
        "change_log": change_log,
    }

    os.makedirs("reports/catalogue", exist_ok=True)
    with open(PROPOSAL_PATH, "w", encoding="utf-8") as f:
        json.dump(proposal, f, indent=2)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("Operations:", len(v2_ops), "| botocore:", botocore.__version__)
    print("Ready:", len(ready), "| Deferred:", len(deferred))
    print("Suggested examples (all):", totals["suggested_examples_all"],
          "| (ready):", totals["suggested_examples_ready"])
    print("Validation status:", totals["validation_status_counts"])
    print("Risk distribution:", totals["risk_distribution_all"])
    print("Approval distribution:", totals["approval_distribution_all"])
    print("Changes logged:", len(change_log))
    if all_warnings:
        print("Warnings:")
        for w in all_warnings:
            print("  ", w)
    if all_errors:
        print("VALIDATION ERRORS:")
        for e in all_errors:
            print("  ", e)
    print("Verdict:", verdict)
    print("Proposal:", PROPOSAL_PATH)
    print("Review report:", REPORT_PATH)
    sys.exit(1 if all_errors else 0)


if __name__ == "__main__":
    main()
