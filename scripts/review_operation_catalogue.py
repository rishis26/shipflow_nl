import json
import os
import sys
from collections import Counter

import botocore
import botocore.session

ORIGINAL_PATH = "reports/catalogue/full_v2_operation_catalogue.json"
REVIEWED_PATH = "reports/catalogue/full_v2_operation_catalogue_reviewed.json"
SIMPLE_TYPES = {"string", "boolean", "integer", "long"}

RISKS = ["read_only", "creates_resource", "modifies_resource",
         "permission_change", "side_effecting", "destructive"]
CATEGORY_RISK = {
    "read": "read_only", "create": "creates_resource", "update": "modifies_resource",
    "lifecycle": "modifies_resource", "execute": "side_effecting", "delete": "destructive",
}

# Human-readable labels used when asking the user for missing values
LABELS = {
    "InstanceIds": "instance ID", "InstanceId": "instance ID", "VolumeId": "volume ID",
    "GroupId": "security group ID", "GroupName": "security group name",
    "KeyName": "key pair name", "Bucket": "bucket name", "Key": "object key",
    "FunctionName": "function name", "DBInstanceIdentifier": "database identifier",
    "DBSnapshotIdentifier": "snapshot identifier", "UserName": "user name",
    "RoleName": "role name", "PolicyArn": "policy ARN",
}

# Rules that apply to a whole service
SERVICE_RULES = {
    "iam": {
        "region_policy": "global_null",
        "reason": "IAM is a global service. Region is null in every answer, and the "
                  "generator never assigns a random IAM region.",
    },
}

# Per-operation review rules. Anything not listed keeps the default for its category.
RULES = {
    # ---------------- EC2 ----------------
    "ec2.RunInstances": {
        "generation_status": "deferred",
        "deferral_reason": "Needs a user-supplied ImageId or LaunchTemplate. The generator must never invent AMI IDs.",
        "one_of": [["ImageId", "LaunchTemplate"]],
        "user_inputs_required": ["image ID or launch template", "instance type"],
        "clarify_when_missing": ["image ID or launch template", "instance type"],
        "semantic_requirements": [
            "Exactly one of ImageId or LaunchTemplate, supplied by the user.",
            "InstanceType supplied by the user. No default is assumed.",
            "MinCount and MaxCount are set to 1 by code, not by the model.",
            "Launching creates billable resources. Confirm before running.",
        ],
        "reason": "Botocore does not require an image, so 'launch a server' would otherwise produce an invalid or fabricated launch.",
    },
    "ec2.TerminateInstances": {
        "semantic_requirements": [
            "Irreversible. Terminated instances cannot be recovered.",
            "Instance IDs must come from the user. Never guess them.",
        ],
        "reason": "Termination permanently deletes instances, and root volumes are deleted by default.",
    },
    "ec2.AuthorizeSecurityGroupIngress": {
        "risk": "permission_change",
        "complex": True,
        "generation_status": "deferred",
        "deferral_reason": "Rule structure is nested and conditional. Needs a dedicated builder and user-supplied ports and sources.",
        "one_of": [["GroupId", "GroupName"]],
        "user_inputs_required": ["security group", "port", "protocol", "source address range"],
        "clarify_when_missing": ["security group ID or name", "port and protocol", "source address range"],
        "semantic_requirements": [
            "Exactly one of GroupId or GroupName.",
            "Rules come through IpPermissions, or through the legacy IpProtocol/FromPort/ToPort/CidrIp fields for simple cases. Never mix the two styles.",
            "A 0.0.0.0/0 source opens the port to the whole internet and needs explicit approval.",
            "Ports and sources must come from the user. Never guess them.",
        ],
        "reason": "Opening a port changes who can reach resources, so it is a permission change. Its inputs are nested and conditional.",
    },
    "ec2.DeleteSecurityGroup": {
        "one_of": [["GroupId", "GroupName"]],
        "semantic_requirements": [
            "Exactly one of GroupId or GroupName. Neither may be empty.",
            "Fails if the group is still attached to resources.",
        ],
        "reason": "Botocore requires neither identifier, so a request with no identifier would otherwise be sent.",
    },
    "ec2.DeleteSnapshot": {
        "semantic_requirements": ["Snapshot ID must come from the user.", "Irreversible."],
        "reason": "Deleting a snapshot permanently removes that backup.",
    },
    "ec2.CreateKeyPair": {
        "sensitive": True,
        "semantic_requirements": [
            "The private key is returned only once. Show it on screen only. Never log, store, or put it in datasets or reports.",
        ],
        "reason": "The output contains a private key.",
    },
    "ec2.CreateTags": {
        "generation_status": "deferred",
        "deferral_reason": "Tags is a list of key/value structures. Needs a structure builder.",
        "reason": "Tags is a nested structure, which the current generator cannot build.",
    },
    "ec2.ModifyInstanceAttribute": {
        "generation_status": "deferred",
        "deferral_reason": "Attribute values differ by type. Needs one builder per attribute.",
        "semantic_requirements": [
            "InstanceId must come from the user.",
            "At least one attribute to change, with a valid value for that attribute.",
        ],
        "reason": "The required value depends on which attribute is changed.",
    },

    # ---------------- S3 ----------------
    "s3.CreateBucket": {
        "region_policy": "location_constraint",
        "complex": True,
        "generation_status": "deferred",
        "deferral_reason": "Needs the CreateBucketConfiguration builder for regions other than us-east-1.",
        "semantic_requirements": [
            "In us-east-1, omit CreateBucketConfiguration.",
            "In any other region, CreateBucketConfiguration.LocationConstraint must equal that region.",
            "Bucket names are globally unique. A name may already be taken.",
        ],
        "reason": "Outside us-east-1, creating a bucket without LocationConstraint fails.",
    },
    "s3.GetObject": {
        "approval": "confirm",
        "execution_policy": "The Python layer saves the file to a fixed downloads folder inside the project, "
                            "uses a sanitized file name, and refuses to overwrite an existing file. "
                            "The model never chooses a local path.",
        "reason": "The operation writes a file to the local disk, so the write location must be controlled by code.",
    },
    "s3.PutObject": {
        "risk": "creates_resource",
        "generation_status": "deferred",
        "deferral_reason": "Needs a real local file path from the user. Never invent one.",
        "user_inputs_required": ["bucket name", "object key", "local source file path (from user)"],
        "clarify_when_missing": ["bucket name", "object key", "source file path"],
        "execution_policy": "The Python layer checks that the file exists and is readable, that it is inside an "
                            "allowed folder, and that it is under a size limit, then uploads. The model only asks "
                            "for the path. It never writes one.",
        "reason": "Uploading needs a real source file. Inventing a path would fail or upload the wrong data.",
    },
    "s3.PutBucketVersioning": {
        "complex": True,
        "generation_status": "deferred",
        "deferral_reason": "VersioningConfiguration is a nested structure.",
        "semantic_requirements": ["Status must be Enabled or Suspended, chosen by the user."],
        "reason": "The setting is a nested structure with a fixed set of values.",
    },
    "s3.PutBucketEncryption": {
        "complex": True,
        "generation_status": "deferred",
        "deferral_reason": "ServerSideEncryptionConfiguration is a nested structure.",
        "semantic_requirements": ["Encryption rules must be chosen by the user."],
        "reason": "The configuration is a nested structure.",
    },
    "s3.DeleteBucket": {
        "semantic_requirements": [
            "The bucket must be empty. S3 refuses to delete a non-empty bucket.",
            "Irreversible once deleted.",
        ],
        "reason": "Deleting a bucket is permanent and fails on non-empty buckets.",
    },
    "s3.DeleteObject": {
        "semantic_requirements": [
            "On a versioned bucket this adds a delete marker rather than removing data. Say so before running.",
        ],
        "reason": "The effect depends on whether versioning is enabled.",
    },

    # ---------------- Lambda ----------------
    "lambda.Invoke": {
        "risk": "side_effecting",
        "sensitive": True,
        "approval": "confirm",
        "semantic_requirements": [
            "The function may change data or call other services. Confirm before running.",
            "The payload may contain secrets. Never log it.",
        ],
        "reason": "Invoking runs code, so it can have side effects. The payload and response can contain sensitive data.",
    },
    "lambda.CreateFunction": {
        "risk": "creates_resource",
        "complex": True,
        "generation_status": "deferred",
        "deferral_reason": "Needs a real code artifact (zip or S3 location) and an existing IAM role ARN.",
        "user_inputs_required": ["execution role ARN", "code artifact (zip file or S3 location)"],
        "clarify_when_missing": ["execution role ARN", "code artifact"],
        "semantic_requirements": [
            "Code must be ZipFile, or S3Bucket plus S3Key, supplied by the user.",
            "Role must be an existing IAM role ARN supplied by the user. Never invent one.",
        ],
        "reason": "The function needs real code and a real role. Neither can be generated.",
    },
    "lambda.UpdateFunctionCode": {
        "risk": "modifies_resource",
        "complex": True,
        "generation_status": "deferred",
        "deferral_reason": "Needs a real code artifact supplied by the user.",
        "one_of": [["ZipFileBytes", "S3Bucket"]],
        "user_inputs_required": ["code artifact (zip file or S3 location)"],
        "clarify_when_missing": ["code artifact"],
        "semantic_requirements": ["Exactly one of ZipFileBytes or S3Bucket plus S3Key, supplied by the user."],
        "reason": "Replacing code needs a real artifact.",
    },
    "lambda.UpdateFunctionConfiguration": {
        "generation_status": "deferred",
        "deferral_reason": "The user must choose which setting to change and its new value.",
        "semantic_requirements": ["At least one setting must change, with a value supplied by the user."],
        "reason": "Without a chosen setting, the request has no change to make.",
    },
    "lambda.DeleteFunction": {
        "semantic_requirements": ["Deletes the function and its configuration. Versions and aliases are affected."],
        "reason": "Deleting a function removes its configuration.",
    },

    # ---------------- RDS ----------------
    "rds.StopDBInstance": {
        "semantic_requirements": ["Applications cannot reach the database while it is stopped."],
        "reason": "Stopping a database makes it unavailable.",
    },
    "rds.RebootDBInstance": {
        "semantic_requirements": ["Causes a brief outage."],
        "reason": "Rebooting interrupts database access.",
    },
    "rds.CreateDBInstance": {
        "risk": "creates_resource",
        "sensitive": True,
        "generation_status": "deferred",
        "deferral_reason": "Requires a master password, which must never be generated, logged, or stored.",
        "user_inputs_required": ["database identifier", "instance class", "engine",
                                 "storage size", "master password (never generated)"],
        "clarify_when_missing": ["database identifier", "instance class", "engine",
                                 "storage size", "master password"],
        "semantic_requirements": [
            "MasterUserPassword is a secret. Never generate, log, or save it.",
            "AllocatedStorage is required for most engines and must come from the user.",
            "Creation is billable. Confirm before running.",
        ],
        "reason": "Creating a database needs a secret credential and a billing decision.",
    },
    "rds.ModifyDBInstance": {
        "generation_status": "deferred",
        "deferral_reason": "The user must choose which settings change.",
        "semantic_requirements": [
            "At least one setting must change, with a value supplied by the user.",
            "Some changes apply immediately and can cause downtime. ApplyImmediately must be an explicit user choice.",
        ],
        "reason": "Changes can cause downtime, so the timing must be chosen by the user.",
    },
    "rds.DeleteDBInstance": {
        "risk": "destructive",
        "one_of": [["FinalDBSnapshotIdentifier", "SkipFinalSnapshot"]],
        "generation_status": "deferred",
        "deferral_reason": "The user must choose between a final snapshot and skipping it. The model never defaults to skipping.",
        "clarify_when_missing": ["final snapshot name, or confirmation to skip the final snapshot"],
        "semantic_requirements": [
            "Irreversible without a final snapshot.",
            "Exactly one of FinalDBSnapshotIdentifier or SkipFinalSnapshot.",
        ],
        "reason": "Deleting a database is permanent. Skipping the final snapshot must be an explicit user decision.",
    },

    # ---------------- IAM ----------------
    "iam.CreateRole": {
        "risk": "permission_change",
        "generation_status": "deferred",
        "deferral_reason": "The trust policy must be real JSON approved by the user.",
        "user_inputs_required": ["trust policy document (JSON)"],
        "clarify_when_missing": ["trust policy (who may assume the role)"],
        "semantic_requirements": [
            "AssumeRolePolicyDocument is a trust policy supplied by the user. Never default to a wildcard principal.",
        ],
        "reason": "A role's trust policy decides who can assume it, so creating one changes permissions.",
    },
    "iam.AttachUserPolicy": {
        "risk": "permission_change",
        "generation_status": "deferred",
        "deferral_reason": "PolicyArn must be a real policy ARN supplied by the user.",
        "user_inputs_required": ["user name", "policy ARN (from user)"],
        "clarify_when_missing": ["user name", "policy ARN"],
        "semantic_requirements": [
            "PolicyArn must be a real policy ARN supplied by the user. Never invent one.",
            "Grants permissions. Requires explicit approval.",
        ],
        "reason": "Attaching a policy grants permissions to a user.",
    },
    "iam.AttachRolePolicy": {
        "risk": "permission_change",
        "generation_status": "deferred",
        "deferral_reason": "PolicyArn must be a real policy ARN supplied by the user.",
        "user_inputs_required": ["role name", "policy ARN (from user)"],
        "clarify_when_missing": ["role name", "policy ARN"],
        "semantic_requirements": [
            "PolicyArn must be a real policy ARN supplied by the user. Never invent one.",
            "Grants permissions to whatever assumes the role. Requires explicit approval.",
        ],
        "reason": "Attaching a policy grants permissions to a role.",
    },
    "iam.DeleteUser": {
        "semantic_requirements": [
            "The user should have no access keys or attached policies first. The API rejects deletion otherwise.",
        ],
        "reason": "Deletion is permanent and fails while keys or policies remain.",
    },
    "iam.DeleteRole": {
        "semantic_requirements": [
            "Attached policies must be detached first. The API rejects deletion otherwise.",
        ],
        "reason": "Deletion is permanent and fails while policies remain attached.",
    },
}


def default_approval(risk):
    if risk == "read_only":
        return "none"
    if risk in ("permission_change", "destructive"):
        return "explicit_approval"
    return "confirm"


def classify_support(shape, required):
    for name in required:
        member = shape.members[name]
        if member.type_name in SIMPLE_TYPES:
            continue
        if member.type_name == "list" and member.member.type_name == "string":
            continue
        return "needs_structure_builder"
    return "simple"


def main():
    with open(ORIGINAL_PATH, encoding="utf-8") as f:
        original = json.load(f)

    session = botocore.session.get_session()
    models = {}
    errors, warnings = [], []
    reviewed, change_log = [], []
    matched_rules = set()

    for orig in original["operations"]:
        service, op_name = orig["service"], orig["operation"]
        key = f"{service}.{op_name}"

        if service not in models:
            models[service] = session.get_service_model(service)
        model = models[service]
        if op_name not in model.operation_names:
            errors.append(f"{key}: not found in botocore {botocore.__version__}")
            continue

        shape = model.operation_model(op_name).input_shape
        members = list(shape.members) if shape else []
        required = list(shape.required_members) if shape else []
        if required != orig["required_parameters"]:
            warnings.append(f"{key}: required parameters differ from the original catalogue")

        fields = {
            "risk": CATEGORY_RISK[orig["category"]],
            "region_policy": "regional",
            "sensitive": False,
            "complex": False,
            "one_of": [],
            "semantic_requirements": [],
            "clarify_when_missing": [LABELS.get(r, r) for r in required],
            "user_inputs_required": [],
            "execution_policy": None,
            "generation_status": "ready",
            "deferral_reason": None,
        }
        applied = []

        if service in SERVICE_RULES:
            svc = SERVICE_RULES[service]
            fields["region_policy"] = svc["region_policy"]
            applied.append(("service_rule", {"region_policy": svc["region_policy"]}, svc["reason"]))

        rule = RULES.get(key)
        if rule:
            matched_rules.add(key)
            overrides = {k: v for k, v in rule.items() if k != "reason"}
            fields.update(overrides)
            applied.append(("operation_rule", overrides, rule["reason"]))

        if "approval" not in fields:
            fields["approval"] = default_approval(fields["risk"])

        computed = classify_support(shape, required) if shape else "simple"
        support = "complex_semantics" if fields.pop("complex") else computed

        if fields["risk"] not in RISKS:
            errors.append(f"{key}: unknown risk '{fields['risk']}'")
        for group in fields["one_of"]:
            for name in group:
                if name not in members:
                    errors.append(f"{key}: rule names '{name}', which is not a parameter of {op_name}")
        if fields["generation_status"] == "ready" and support != "simple":
            errors.append(f"{key}: marked ready but generator_support is {support}")
        if fields["generation_status"] == "deferred" and not fields["deferral_reason"]:
            errors.append(f"{key}: deferred without a reason")

        reviewed.append({
            "service": service,
            "operation": op_name,
            "category": orig["category"],
            "purpose": orig["purpose"],
            "risk": fields["risk"],
            "destructive": fields["risk"] == "destructive",
            "approval": fields["approval"],
            "sensitive": fields["sensitive"],
            "region_policy": fields["region_policy"],
            "required_parameters": required,
            "optional_parameters": [m for m in members if m not in required],
            "one_of": fields["one_of"],
            "semantic_requirements": fields["semantic_requirements"],
            "clarify_when_missing": fields["clarify_when_missing"],
            "user_inputs_required": fields["user_inputs_required"],
            "execution_policy": fields["execution_policy"],
            "generator_support": support,
            "generation_status": fields["generation_status"],
            "deferral_reason": fields["deferral_reason"],
            "suggested_examples": orig["suggested_examples"],
        })

        for source, changes, reason in applied:
            change_log.append({"operation": key, "source": source, "changes": changes, "reason": reason})

    for key in RULES:
        if key not in matched_rules:
            errors.append(f"rule {key} matches no operation in the catalogue")

    ready = [r for r in reviewed if r["generation_status"] == "ready"]
    deferred = [r for r in reviewed if r["generation_status"] == "deferred"]

    report = {
        "status": "REVIEWED PROPOSAL - awaiting approval. Dataset not generated. Original catalogue not modified.",
        "source_catalogue": ORIGINAL_PATH,
        "botocore_version": botocore.__version__,
        "scope": {
            "original_operations": len(original["operations"]),
            "reviewed_operations": len(reviewed),
            "scope_changed": len(reviewed) != len(original["operations"]),
        },
        "validation_errors": errors,
        "warnings": warnings,
        "totals": {
            "by_service": dict(Counter(r["service"] for r in reviewed)),
            "by_risk": dict(Counter(r["risk"] for r in reviewed)),
            "by_approval": dict(Counter(r["approval"] for r in reviewed)),
            "ready_operations": len(ready),
            "deferred_operations": len(deferred),
            "ready_suggested_examples": sum(r["suggested_examples"] for r in ready),
            "sensitive_operations": [f"{r['service']}.{r['operation']}" for r in reviewed if r["sensitive"]],
            "deferred_list": [f"{r['service']}.{r['operation']}" for r in deferred],
        },
        "change_log": change_log,
        "operations": reviewed,
    }

    os.makedirs("reports/catalogue", exist_ok=True)
    with open(REVIEWED_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("Operations:", len(reviewed), "(original:", len(original["operations"]), ")")
    print("By risk:", report["totals"]["by_risk"])
    print("By approval:", report["totals"]["by_approval"])
    print("Ready:", len(ready), "| Deferred:", len(deferred))
    print("Sensitive:", report["totals"]["sensitive_operations"])
    print("Changes logged:", len(change_log))
    if warnings:
        print("Warnings:")
        for w in warnings:
            print("  ", w)
    if errors:
        print("VALIDATION ERRORS:")
        for e in errors:
            print("  ", e)
        sys.exit(1)
    print("Validation: passed")
    print("Saved to:", REVIEWED_PATH)


if __name__ == "__main__":
    main()