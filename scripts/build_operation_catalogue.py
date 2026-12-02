import json
import os
import sys
from collections import Counter

import botocore
import botocore.session

REPORT_PATH = "reports/catalogue/full_v2_operation_catalogue.json"
SIMPLE_TYPES = {"string", "boolean", "integer", "long"}
DESTRUCTIVE_PREFIXES = ("Delete", "Terminate", "Remove", "Detach", "Deregister")
COUNT_NORMAL = 300
COUNT_DESTRUCTIVE = 120

# (service, operation, category, destructive, purpose)
ENTRIES = [
    # EC2 (20)
    ("ec2", "DescribeInstances", "read", False, "List EC2 instances and their current state."),
    ("ec2", "DescribeVolumes", "read", False, "List EBS volumes and what they are attached to."),
    ("ec2", "DescribeSecurityGroups", "read", False, "List security groups and their firewall rules."),
    ("ec2", "DescribeVpcs", "read", False, "List virtual private networks (VPCs)."),
    ("ec2", "DescribeSubnets", "read", False, "List subnets inside VPCs."),
    ("ec2", "DescribeImages", "read", False, "List machine images (AMIs) available to the account."),
    ("ec2", "DescribeSnapshots", "read", False, "List EBS volume snapshots."),
    ("ec2", "StartInstances", "lifecycle", False, "Start stopped EC2 instances."),
    ("ec2", "StopInstances", "lifecycle", False, "Stop running EC2 instances without deleting them."),
    ("ec2", "RebootInstances", "lifecycle", False, "Restart running EC2 instances."),
    ("ec2", "RunInstances", "create", False, "Launch new EC2 instances."),
    ("ec2", "TerminateInstances", "delete", True, "Permanently destroy EC2 instances."),
    ("ec2", "CreateSecurityGroup", "create", False, "Create a new firewall group for EC2."),
    ("ec2", "AuthorizeSecurityGroupIngress", "update", False, "Allow inbound traffic on a security group."),
    ("ec2", "CreateSnapshot", "create", False, "Take a snapshot of an EBS volume."),
    ("ec2", "CreateKeyPair", "create", False, "Create an SSH key pair for logging in to instances."),
    ("ec2", "CreateTags", "update", False, "Add tags to EC2 resources."),
    ("ec2", "ModifyInstanceAttribute", "update", False, "Change settings of an existing instance."),
    ("ec2", "DeleteSnapshot", "delete", True, "Permanently delete an EBS snapshot."),
    ("ec2", "DeleteSecurityGroup", "delete", True, "Delete a security group."),

    # S3 (15)
    ("s3", "ListBuckets", "read", False, "List all S3 buckets in the account."),
    ("s3", "ListObjectsV2", "read", False, "List objects inside a bucket."),
    ("s3", "GetObject", "read", False, "Download an object from a bucket."),
    ("s3", "HeadBucket", "read", False, "Check that a bucket exists and is accessible."),
    ("s3", "GetBucketLocation", "read", False, "Find the region a bucket lives in."),
    ("s3", "GetBucketVersioning", "read", False, "Check whether versioning is enabled on a bucket."),
    ("s3", "GetBucketEncryption", "read", False, "Check the default encryption setting of a bucket."),
    ("s3", "GetPublicAccessBlock", "read", False, "Check the public access block settings of a bucket."),
    ("s3", "GetBucketPolicy", "read", False, "Read the access policy attached to a bucket."),
    ("s3", "CreateBucket", "create", False, "Create a new S3 bucket."),
    ("s3", "PutObject", "create", False, "Upload an object to a bucket."),
    ("s3", "PutBucketVersioning", "update", False, "Turn bucket versioning on or off."),
    ("s3", "PutBucketEncryption", "update", False, "Set default encryption for a bucket."),
    ("s3", "DeleteObject", "delete", True, "Delete an object from a bucket."),
    ("s3", "DeleteBucket", "delete", True, "Delete an empty S3 bucket."),

    # Lambda (12)
    ("lambda", "ListFunctions", "read", False, "List Lambda functions in a region."),
    ("lambda", "GetFunction", "read", False, "Show a Lambda function's details and code location."),
    ("lambda", "GetFunctionConfiguration", "read", False, "Show a Lambda function's settings."),
    ("lambda", "ListVersionsByFunction", "read", False, "List published versions of a function."),
    ("lambda", "ListAliases", "read", False, "List aliases pointing at function versions."),
    ("lambda", "ListEventSourceMappings", "read", False, "List triggers connected to a function."),
    ("lambda", "Invoke", "execute", False, "Run a Lambda function and return its result (may have side effects)."),
    ("lambda", "CreateFunction", "create", False, "Create a new Lambda function."),
    ("lambda", "PublishVersion", "create", False, "Publish a fixed version of a function."),
    ("lambda", "UpdateFunctionConfiguration", "update", False, "Change a function's settings, such as memory or timeout."),
    ("lambda", "UpdateFunctionCode", "update", False, "Replace a function's code."),
    ("lambda", "DeleteFunction", "delete", True, "Delete a Lambda function."),

    # RDS (12)
    ("rds", "DescribeDBInstances", "read", False, "List database instances and their status."),
    ("rds", "DescribeDBClusters", "read", False, "List database clusters (such as Aurora)."),
    ("rds", "DescribeDBSnapshots", "read", False, "List database snapshots."),
    ("rds", "DescribeDBEngineVersions", "read", False, "List available database engine versions."),
    ("rds", "DescribeEvents", "read", False, "Show recent database events and maintenance notices."),
    ("rds", "StartDBInstance", "lifecycle", False, "Start a stopped database instance."),
    ("rds", "StopDBInstance", "lifecycle", False, "Stop a running database instance."),
    ("rds", "RebootDBInstance", "lifecycle", False, "Restart a database instance."),
    ("rds", "CreateDBSnapshot", "create", False, "Take a snapshot of a database instance."),
    ("rds", "CreateDBInstance", "create", False, "Create a new database instance."),
    ("rds", "ModifyDBInstance", "update", False, "Change a database instance's settings."),
    ("rds", "DeleteDBInstance", "delete", True, "Permanently delete a database instance."),

    # IAM (12)
    ("iam", "ListUsers", "read", False, "List IAM users."),
    ("iam", "ListRoles", "read", False, "List IAM roles."),
    ("iam", "ListPolicies", "read", False, "List IAM policies."),
    ("iam", "GetUser", "read", False, "Show an IAM user's details."),
    ("iam", "GetRole", "read", False, "Show an IAM role's details."),
    ("iam", "ListAttachedUserPolicies", "read", False, "List policies attached to a user."),
    ("iam", "CreateUser", "create", False, "Create a new IAM user."),
    ("iam", "CreateRole", "create", False, "Create a new IAM role."),
    ("iam", "AttachUserPolicy", "update", False, "Attach a policy to a user (grants permissions)."),
    ("iam", "AttachRolePolicy", "update", False, "Attach a policy to a role (grants permissions)."),
    ("iam", "DeleteUser", "delete", True, "Delete an IAM user."),
    ("iam", "DeleteRole", "delete", True, "Delete an IAM role."),
]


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
    session = botocore.session.get_session()
    models, catalogue, missing, warnings = {}, [], [], []

    for service, operation, category, destructive, purpose in ENTRIES:
        if service not in models:
            models[service] = session.get_service_model(service)
        model = models[service]

        if operation not in model.operation_names:
            missing.append(f"{service}.{operation}")
            continue

        shape = model.operation_model(operation).input_shape
        members = list(shape.members) if shape else []
        required = list(shape.required_members) if shape else []
        optional = [m for m in members if m not in required]
        looks_destructive = operation.startswith(DESTRUCTIVE_PREFIXES)

        if looks_destructive != destructive:
            warnings.append(f"{service}.{operation}: destructive flag does not match its name")

        catalogue.append({
            "service": service,
            "operation": operation,
            "category": category,
            "purpose": purpose,
            "destructive": destructive,
            "required_parameters": required,
            "optional_parameters": optional,
            "generator_support": classify_support(shape, required) if shape else "simple",
            "suggested_examples": COUNT_DESTRUCTIVE if destructive else COUNT_NORMAL,
        })

    total_examples = sum(c["suggested_examples"] for c in catalogue)
    destructive_examples = sum(c["suggested_examples"] for c in catalogue if c["destructive"])

    report = {
        "status": "PROPOSAL - awaiting review. full_v2 has not been generated.",
        "botocore_version": botocore.__version__,
        "verified_against_botocore": not missing,
        "missing_operations": missing,
        "warnings": warnings,
        "totals": {
            "operations": len(catalogue),
            "destructive_operations": sum(1 for c in catalogue if c["destructive"]),
            "suggested_examples": total_examples,
            "destructive_example_share": round(destructive_examples / total_examples, 3),
            "operations_needing_structure_builder": sum(
                1 for c in catalogue if c["generator_support"] != "simple"
            ),
        },
        "per_service": dict(Counter(c["service"] for c in catalogue)),
        "operations": catalogue,
    }

    os.makedirs("reports/catalogue", exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("Operations:", report["totals"]["operations"], "| per service:", report["per_service"])
    print("Suggested examples:", total_examples,
          "| destructive share:", report["totals"]["destructive_example_share"])
    print("Verified against botocore", botocore.__version__ + ":", report["verified_against_botocore"])
    if missing:
        print("MISSING (not found in botocore):")
        for name in missing:
            print("  ", name)
    print("Need a structure builder:", [f"{c['service']}.{c['operation']}"
                                        for c in catalogue if c["generator_support"] != "simple"])
    if warnings:
        print("Warnings:")
        for w in warnings:
            print("  ", w)
    print("Saved to:", REPORT_PATH)

    sys.exit(1 if missing else 0)


if __name__ == "__main__":
    main()
