import json
import os
import sys
from collections import Counter

import botocore
import botocore.session

PROPOSAL_PATH = "reports/catalogue/full_v2_operation_catalogue_reviewed_v2.json"
VALIDATION_PATHS = [
    "reports/full_v2_validation_report.json",
    "reports/catalogue/full_v2_operation_catalogue_review_v2.json",
]
JSON_OUT = "reports/catalogue/full_v2_semantic_audit.json"
MD_OUT = "reports/catalogue/full_v2_semantic_audit.md"
EXPECTED_BOTOCORE = "1.44.16"
EXPECTED_READY = 54

DOC_PATTERNS = {
    "ec2": "https://docs.aws.amazon.com/AWSEC2/latest/APIReference/API_{op}.html",
    "s3": "https://docs.aws.amazon.com/AmazonS3/latest/API/API_{op}.html",
    "lambda": "https://docs.aws.amazon.com/lambda/latest/api/API_{op}.html",
    "rds": "https://docs.aws.amazon.com/AmazonRDS/latest/APIReference/API_{op}.html",
    "iam": "https://docs.aws.amazon.com/IAM/latest/APIReference/API_{op}.html",
}

SIMPLE_TYPES = {"string", "boolean", "integer", "long"}
SECRET_OR_DATA_MEMBERS = {"Payload", "Body", "ZipFile", "MasterUserPassword",
                          "Password", "SecretString", "SecretAccessKey"}

DEFERRALS = {
    "lambda.Invoke": (
        "Invoking a function can change data, and its payload may contain secrets. "
        "Generating examples would teach the model to trigger side effects before the "
        "execution layer enforces confirmation and redacts payloads from logs."),
    "ec2.CreateKeyPair": (
        "The response contains a private key shown once. Examples are safe only after the "
        "execution layer has a no-log, show-once handler."),
    "s3.GetObject": (
        "Download destination, file-name sanitising and overwrite refusal are ShipFlow policy, "
        "not AWS behaviour. Defer until the sandboxed download handler is built and tested."),
    "iam.CreateUser": (
        "Human decision required: creating an IAM user produces an identity that can later hold "
        "credentials. Decide whether it should be 'confirm' or 'explicit_approval'. Not changed here."),
}


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def member_is_complex(member):
    if member.type_name == "list":
        return member.member.type_name not in SIMPLE_TYPES
    return member.type_name not in SIMPLE_TYPES


def scope_members(shape, scope):
    if scope is None:
        return shape.members
    holder = shape.members.get(scope)
    if holder is None:
        return None
    return getattr(holder, "members", None)


def finish(op, key, errors, defers, notes, evidence, previous_status):
    if errors:
        verdict = "NEEDS_FIX"
    elif defers:
        verdict = "DEFER"
    else:
        verdict = "PASS"
    recommendations = []
    if errors:
        recommendations.append("Correct the catalogue entry for the issues listed, then rerun this audit.")
    if defers:
        recommendations.append("Keep this operation out of generation until the dependency is resolved.")
    recommendations.extend(notes)
    return {
        "name": key,
        "service": op["service"],
        "operation": op["operation"],
        "verdict": verdict,
        "issues": errors,
        "deferral_reasons": defers,
        "recommendations": recommendations,
        "previous_validation_status": previous_status,
        "evidence": evidence,
    }


def audit_operation(op, models, previous_status):
    key = f"{op['service']}.{op['operation']}"
    errors, defers, notes = [], [], []
    evidence = {"botocore_version": botocore.__version__}

    service_model = models[op["service"]]
    if op["operation"] not in service_model.operation_names:
        errors.append("Operation does not exist in Botocore.")
        return finish(op, key, errors, defers, notes, evidence, previous_status)

    op_model = service_model.operation_model(op["operation"])
    shape = op_model.input_shape
    members = shape.members if shape else {}
    required = list(shape.required_members) if shape else []
    optional = [m for m in members if m not in required]

    evidence["botocore_required"] = required
    evidence["botocore_optional"] = optional
    evidence["botocore_has_documentation"] = bool(op_model.documentation)
    evidence["documentation_url_candidate"] = DOC_PATTERNS[op["service"]].format(op=op["operation"])
    evidence["documentation_verified"] = False

    if required != op["required_parameters"]:
        errors.append(f"Catalogue required {op['required_parameters']} differs from Botocore {required}.")

    nested = {}
    for index, group in enumerate(op.get("choice_groups", []), start=1):
        scope = group.get("scope")
        label = f"choice group {index}" + (f" (inside {scope})" if scope else "")
        names_here = scope_members(shape, scope) if shape else None
        if names_here is None:
            errors.append(f"{label}: scope '{scope}' is not a structure in Botocore.")
            continue
        if scope:
            nested[scope] = sorted(names_here)
        seen = []
        for alt in group.get("alternatives", []):
            for name in alt:
                seen.append(name)
                if name not in names_here:
                    errors.append(f"{label}: '{name}' is not a Botocore parameter here.")
                elif op["generation_status"] == "ready" and member_is_complex(names_here[name]):
                    errors.append(f"{label}: '{name}' is a nested structure, but the operation is marked ready.")
        dupes = sorted({n for n in seen if seen.count(n) > 1})
        if dupes:
            errors.append(f"{label}: alternatives share {dupes}, so they are not mutually exclusive.")
    if nested:
        evidence["botocore_nested_members"] = nested

    if op["generation_status"] == "ready":
        complex_required = [n for n in required if member_is_complex(members[n])]
        if complex_required:
            errors.append(f"Required parameter(s) {complex_required} are nested structures with no builder.")

    excluded = set(op.get("dataset_exclusions", []))
    for name in members:
        if name in SECRET_OR_DATA_MEMBERS and name not in excluded:
            errors.append(f"'{name}' holds secret or user data but is not in dataset_exclusions.")
    for name in sorted(excluded - set(members)):
        errors.append(f"dataset_exclusions names '{name}', which Botocore does not define here.")

    risk, approval = op["risk"], op["approval"]
    if risk in ("destructive", "permission_change") and approval != "explicit_approval":
        errors.append(f"Risk '{risk}' requires approval 'explicit_approval', found '{approval}'.")
    if risk == "side_effecting" and approval == "none":
        errors.append("Side-effecting operation has approval 'none'.")
    if op["sensitive"]:
        text = " ".join(op.get("semantic_requirements", []) + [
            op.get("output_policy") or "", op.get("execution_policy") or ""]).lower()
        if "log" not in text:
            errors.append("Sensitive operation has no logging or redaction rule.")

    if op["service"] == "iam" and op["region_policy"] != "global_null":
        errors.append("IAM operations must use region_policy 'global_null'.")
    if op["service"] != "iam" and op["region_policy"] == "global_null":
        errors.append("Only IAM may use region_policy 'global_null'.")

    if not op.get("purpose"):
        errors.append("Missing purpose.")

    evidence["aws_requirements"] = {
        "required_parameters": required,
        "choice_groups": op.get("choice_groups", []),
        "source": "Botocore 1.44.16 input shape (authoritative for parameter names and types)",
    }
    evidence["shipflow_policies"] = {
        "risk": risk,
        "approval": approval,
        "dataset_exclusions": sorted(excluded),
        "semantic_requirements": op.get("semantic_requirements", []),
        "execution_policy": op.get("execution_policy"),
        "output_policy": op.get("output_policy"),
        "source": "ShipFlow safety policy, not an AWS requirement",
    }

    if key in DEFERRALS:
        defers.append(DEFERRALS[key])
    if risk == "destructive":
        notes.append("Execution layer must show the exact target and require explicit approval before running.")
    if risk == "permission_change":
        notes.append("Execution layer must show the exact policy ARN and principal before running.")

    return finish(op, key, errors, defers, notes, evidence, previous_status)


def write_markdown(report):
    lines = [
        "# ShipFlow NL - Full v2 Semantic Audit",
        "",
        f"**Verdict counts:** PASS {report['counts']['PASS']}, "
        f"NEEDS_FIX {report['counts']['NEEDS_FIX']}, DEFER {report['counts']['DEFER']}",
        "",
        f"**Documentation verification:** {report['documentation_verification']}",
        "",
        f"**Botocore:** {report['botocore_version']} (expected {report['expected_botocore_version']})",
        "",
        f"**Ready operations found:** {report['ready_operations_found']} "
        f"(request expected {report['ready_operations_expected']})",
        "",
    ]
    if report["global_errors"]:
        lines += ["## Global errors", ""] + [f"- {e}" for e in report["global_errors"]] + [""]
    if report["global_notes"]:
        lines += ["## Notes", ""] + [f"- {n}" for n in report["global_notes"]] + [""]
    lines += ["## Operations", ""]
    for op in report["operations"]:
        lines += [f"### {op['name']}: {op['verdict']}", ""]
        lines.append(f"- Documentation (candidate, not verified): {op['evidence']['documentation_url_candidate']}")
        lines.append(f"- Botocore required: {op['evidence']['botocore_required']}")
        if op["issues"]:
            lines.append("- Issues:")
            lines += [f"  - {i}" for i in op["issues"]]
        if op["deferral_reasons"]:
            lines.append("- Deferral reasons:")
            lines += [f"  - {d}" for d in op["deferral_reasons"]]
        if op["recommendations"]:
            lines.append("- Recommendations:")
            lines += [f"  - {r}" for r in op["recommendations"]]
        lines.append("")
    with open(MD_OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    proposal = load_json(PROPOSAL_PATH)
    all_ops = proposal["operations"]
    ready = [o for o in all_ops if o["generation_status"] == "ready"]

    validation_path, validation = None, None
    for path in VALIDATION_PATHS:
        if os.path.exists(path):
            validation_path, validation = path, load_json(path)
            break
    previous = {}
    if validation:
        for item in validation.get("operations", []):
            previous[item["name"]] = item.get("validation_status")

    global_errors, global_notes = [], []
    if botocore.__version__ != EXPECTED_BOTOCORE:
        global_errors.append(f"Expected Botocore {EXPECTED_BOTOCORE}, installed {botocore.__version__}.")
    if len(ready) != EXPECTED_READY:
        global_notes.append(f"Ready operations found: {len(ready)}. The request expected {EXPECTED_READY}. "
                            "The audit covers the actual count.")
    if validation_path is None:
        global_notes.append("No validation report found; previous validation status is unavailable.")
    else:
        global_notes.append(f"Validation report used: {validation_path}")

    session = botocore.session.get_session()
    models = {}
    for op in ready:
        if op["service"] not in models:
            models[op["service"]] = session.get_service_model(op["service"])

    results = [audit_operation(op, models, previous.get(f"{op['service']}.{op['operation']}"))
               for op in ready]

    counts = Counter(r["verdict"] for r in results)
    counts_full = {"PASS": counts.get("PASS", 0), "NEEDS_FIX": counts.get("NEEDS_FIX", 0),
                   "DEFER": counts.get("DEFER", 0)}

    report = {
        "status": "AUDIT COMPLETE. Dataset not generated. Catalogues not modified. "
                  "PASS means automated and policy checks passed; AWS documentation is not verified.",
        "verdict_meaning": {
            "PASS": "Botocore and ShipFlow policy checks passed. Documentation still needs human confirmation.",
            "NEEDS_FIX": "A check failed. Correct the catalogue entry, then rerun.",
            "DEFER": "Safe generation depends on an unresolved dependency or human decision.",
        },
        "documentation_verification": "NOT PERFORMED by this script. Each candidate URL must be opened and confirmed by a person.",
        "source_files": {"proposal": PROPOSAL_PATH, "validation": validation_path},
        "botocore_version": botocore.__version__,
        "expected_botocore_version": EXPECTED_BOTOCORE,
        "ready_operations_found": len(ready),
        "ready_operations_expected": EXPECTED_READY,
        "deferred_in_catalogue_not_audited": len(all_ops) - len(ready),
        "counts": counts_full,
        "global_errors": global_errors,
        "global_notes": global_notes,
        "operations": results,
    }

    os.makedirs("reports/catalogue", exist_ok=True)
    with open(JSON_OUT, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    write_markdown(report)

    print("Ready operations audited:", len(ready))
    print("PASS:", counts_full["PASS"], "| NEEDS_FIX:", counts_full["NEEDS_FIX"], "| DEFER:", counts_full["DEFER"])
    for r in results:
        if r["verdict"] != "PASS":
            print(f"  {r['verdict']}: {r['name']}")
    if global_errors:
        print("GLOBAL ERRORS:", global_errors)
    print("Saved:", JSON_OUT, "and", MD_OUT)
    sys.exit(1 if (counts_full["NEEDS_FIX"] or global_errors) else 0)


if __name__ == "__main__":
    main()
