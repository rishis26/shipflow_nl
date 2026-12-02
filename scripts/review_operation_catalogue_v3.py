import copy
import json
import os
import sys
from collections import Counter

import botocore
import botocore.session

import review_operation_catalogue_v2 as v2_mod
import semantic_audit_v2 as sem_mod

V2_CATALOGUE_PATH = "reports/catalogue/full_v2_operation_catalogue_reviewed_v2.json"
V1_CATALOGUE_PATH = "reports/catalogue/full_v2_operation_catalogue.json"
DOC_AUDIT_PATH = "reports/catalogue/full_v2_official_documentation_audit.json"
SEM_AUDIT_PATH = "reports/catalogue/full_v2_semantic_audit.json"

V3_CATALOGUE_PATH = "reports/catalogue/full_v2_operation_catalogue_v3.json"
V3_VALIDATION_PATH = "reports/catalogue/full_v2_operation_catalogue_v3_validation.json"
V3_REVIEW_MD_PATH = "reports/catalogue/full_v2_operation_catalogue_v3_review.md"
V3_CHANGELOG_MD_PATH = "reports/catalogue/full_v2_operation_catalogue_v3_change_log.md"

EXPECTED_BOTOCORE = "1.44.16"
EXPECTED_OPERATIONS = 71
EXPECTED_READY = 50
EXPECTED_DEFERRED = 21

REGION_POLICIES_V3 = {
    "regional",
    "global_null",
    "location_constraint",
    "global_or_bucket_region_match",
}

DOCS_URLS = {
    "ec2": "https://docs.aws.amazon.com/AWSEC2/latest/APIReference/API_{op}.html",
    "s3": "https://docs.aws.amazon.com/AmazonS3/latest/API/API_{op}.html",
    "lambda": "https://docs.aws.amazon.com/lambda/latest/api/API_{op}.html",
    "rds": "https://docs.aws.amazon.com/AmazonRDS/latest/APIReference/API_{op}.html",
    "iam": "https://docs.aws.amazon.com/IAM/latest/APIReference/API_{op}.html",
}

# 20 targeted refinements (13 AWS documentation fixes + 7 human review policy decisions)
# plus explicit deferral alignment for the 4 semantic-audit DEFER operations.
REFINEMENTS = {
    # ---------------- 13 DOCUMENTATION FIXES ----------------
    "ec2.DescribeInstances": {
        "kind": "doc_fix",
        "affects_training_data": True,
        "affects_execution_validation": True,
        "reason": "AWS DescribeInstances docs state MaxResults cannot be specified in the same request as InstanceIds.",
        "patches": {
            "semantic_requirements": [
                "AWS API requirement: Do not specify MaxResults together with InstanceIds (mutually exclusive).",
                "AWS API guidance: Prefer pagination (MaxResults/NextToken) or scoping (Filters/InstanceIds); unpaginated unfiltered requests risk throttling/timeouts.",
                "AWS behaviour note: Recently terminated instances may appear for ~1 hour; EC2 follows eventual consistency.",
            ],
            "validation_rules": {
                "mutually_exclusive_groups": [
                    {
                        "parameters": ["InstanceIds", "MaxResults"],
                        "layer": "aws_api",
                        "rule": "MaxResults cannot be specified in the same request as InstanceIds.",
                    }
                ]
            },
        },
    },
    "ec2.DescribeSecurityGroups": {
        "kind": "doc_fix",
        "affects_training_data": True,
        "affects_execution_validation": True,
        "reason": "AWS DescribeSecurityGroups docs restrict GroupNames to the Default VPC; nondefault VPC lookups require GroupIds or Filters.",
        "patches": {
            "semantic_requirements": [
                "AWS API requirement: GroupNames applies only to the Default VPC; for security groups in a nondefault VPC, use GroupIds or Filters (e.g., group-name with vpc-id).",
                "AWS API constraint: MaxResults valid range is 5 to 1000.",
            ],
            "validation_rules": {
                "conditional_requirements": [
                    {
                        "if_condition": "target security group is in a nondefault VPC",
                        "forbidden_parameters": ["GroupNames"],
                        "required_alternative": ["GroupIds", "Filters"],
                        "layer": "aws_api",
                        "rule": "GroupNames works only for the Default VPC; nondefault VPC requires GroupIds or Filters.",
                    }
                ],
                "parameter_constraints": {
                    "MaxResults": {"min": 5, "max": 1000, "layer": "aws_api"}
                },
            },
        },
    },
    "ec2.DeleteSecurityGroup": {
        "kind": "doc_fix",
        "affects_training_data": True,
        "affects_execution_validation": True,
        "reason": "Catalogue lacked clarification fields for GroupId/GroupName choice group, omitted Default-VPC-only restriction on GroupName, and omitted SG-to-SG DependencyViolation cases.",
        "patches": {
            "clarify_when_missing": ["security group ID (or security group name if in default VPC)"],
            "user_inputs_required": ["security group ID or default-VPC security group name"],
            "semantic_requirements": [
                "AWS API / ShipFlow semantic requirement: Exactly one of GroupId or GroupName. Neither may be empty.",
                "AWS API requirement: GroupName works only for the Default VPC; security groups in a nondefault VPC require GroupId.",
                "AWS API constraint: Fails with DependencyViolation if associated with an instance/network interface, referenced by another security group in the same VPC, or has a VPC association.",
                "ShipFlow safety policy: Irreversible destructive deletion; requires explicit approval showing exact target identifier.",
            ],
            "validation_rules": {
                "conditional_requirements": [
                    {
                        "if_condition": "target security group is in a nondefault VPC",
                        "forbidden_parameters": ["GroupName"],
                        "then_require": ["GroupId"],
                        "layer": "aws_api",
                        "rule": "GroupName works only in the Default VPC; nondefault VPC security groups require GroupId.",
                    }
                ],
                "clarification_policy": {
                    "require_one_of_groups": [["GroupId"], ["GroupName"]],
                    "layer": "shipflow_semantic",
                    "rule": "Trigger clarification if neither GroupId nor GroupName is provided by the user.",
                },
                "execution_safeguards": [
                    "Check for DependencyViolation risk (attached instances/ENIs, SG-to-SG references in same VPC, VPC associations) and require explicit approval.",
                ],
            },
        },
    },
    "s3.ListBuckets": {
        "kind": "doc_fix",
        "affects_training_data": True,
        "affects_execution_validation": True,
        "reason": "AWS ListBuckets lists general-purpose buckets globally when BucketRegion is omitted, and requires client endpoint region == BucketRegion when BucketRegion is supplied.",
        "patches": {
            "region_policy": "global_or_bucket_region_match",
            "semantic_requirements": [
                "AWS API behaviour: Without BucketRegion, ListBuckets returns all general-purpose buckets across all regions owned by the account (not supported for S3 directory buckets).",
                "AWS API requirement: If BucketRegion is specified, the client request endpoint region must equal BucketRegion (mismatched regional endpoints are rejected).",
                "AWS API constraint: Unpaginated requests fail when account general-purpose bucket quota exceeds 10,000; MaxBuckets range is 1..10000 (default page size 10,000 when BucketRegion, Prefix, or ContinuationToken is set without MaxBuckets).",
            ],
            "validation_rules": {
                "conditional_requirements": [
                    {
                        "if_present": ["BucketRegion"],
                        "endpoint_must_match": "BucketRegion",
                        "layer": "aws_api",
                        "rule": "When BucketRegion is specified, the request must be sent to the matching regional endpoint.",
                    }
                ],
                "parameter_constraints": {
                    "MaxBuckets": {"min": 1, "max": 10000, "layer": "aws_api"}
                },
            },
            "execution_policy": (
                "Execution layer routes ListBuckets to the matching BucketRegion endpoint whenever BucketRegion is provided; "
                "when omitted, treats response as account-global across general-purpose buckets (directory buckets excluded)."
            ),
        },
    },
    "s3.DeleteObject": {
        "kind": "doc_fix",
        "affects_training_data": True,
        "affects_execution_validation": True,
        "reason": "AWS DeleteObject docs distinguish unversioned permanent delete, versioned delete marker vs permanent VersionId delete, suspended-versioning null-version removal, conditional MFA requirement, and directory-bucket parameter rules.",
        "patches": {
            "semantic_requirements": [
                "AWS API behaviour (unversioned bucket): Permanently deletes the object.",
                "AWS API behaviour (versioned bucket): Without VersionId, inserts a delete marker; WITH VersionId, permanently deletes that specific object version.",
                "AWS API behaviour (versioning-suspended bucket): Without VersionId, removes any null-version object AND inserts a delete marker; WITH VersionId, permanently deletes that version.",
                "AWS API requirement: If MFA Delete is enabled on the bucket and VersionId is specified, MFA (x-amz-mfa) is required over HTTPS.",
                "AWS API constraint: BypassGovernanceRetention=true requires s3:BypassGovernanceRetention permission; for directory buckets only VersionId='null' is supported, IfMatchLastModifiedTime/IfMatchSize apply only to directory buckets, and MFA/BypassGovernanceRetention/RequestPayer are unsupported.",
                "ShipFlow safety policy: Inform the user whether a delete marker or permanent deletion applies and require explicit approval.",
            ],
            "validation_rules": {
                "conditional_requirements": [
                    {
                        "if_condition": "bucket has MFA Delete enabled AND VersionId is provided",
                        "then_require": ["MFA"],
                        "layer": "aws_api",
                        "rule": "MFA (x-amz-mfa) is required to permanently delete a versioned object when MFA Delete is enabled.",
                    },
                    {
                        "if_condition": "target bucket is a directory bucket",
                        "forbidden_parameters": ["MFA", "BypassGovernanceRetention", "RequestPayer"],
                        "allowed_version_id": ["null"],
                        "layer": "aws_api",
                        "rule": "Directory buckets support only VersionId='null' and reject MFA, BypassGovernanceRetention, and RequestPayer.",
                    },
                    {
                        "if_condition": "target bucket is a general-purpose bucket",
                        "forbidden_parameters": ["IfMatchLastModifiedTime", "IfMatchSize"],
                        "layer": "aws_api",
                        "rule": "IfMatchLastModifiedTime and IfMatchSize are supported only for directory buckets.",
                    },
                ],
                "parameter_constraints": {
                    "Key": {"min_length": 1, "layer": "aws_api"}
                },
            },
        },
    },
    "lambda.ListFunctions": {
        "kind": "doc_fix",
        "affects_training_data": True,
        "affects_execution_validation": True,
        "reason": "AWS ListFunctions docs require FunctionVersion='ALL' when MasterRegion is specified, and return FunctionConfiguration objects containing Environment (omitted from CloudTrail logs).",
        "patches": {
            "sensitive": True,
            "semantic_requirements": [
                "AWS API requirement: If MasterRegion is specified, FunctionVersion MUST be set to 'ALL'.",
                "AWS API constraint: MaxItems valid range is 1..10000, capped at 50 items per response.",
                "ShipFlow safety policy: Response includes Environment variables (omitted by AWS from CloudTrail logs); redact Functions[*].Environment.Variables from application and execution logs while keeping legitimate results visible to authorized users.",
            ],
            "output_policy": (
                "Redact Functions[*].Environment.Variables from application logs, execution logs, and datasets. "
                "Authorized users may view legitimate API results interactively without logging secrets."
            ),
            "validation_rules": {
                "conditional_requirements": [
                    {
                        "if_present": ["MasterRegion"],
                        "then_require": ["FunctionVersion"],
                        "then_value": {"FunctionVersion": "ALL"},
                        "layer": "aws_api",
                        "rule": "When MasterRegion is specified, FunctionVersion must be set to 'ALL'.",
                    }
                ],
                "parameter_constraints": {
                    "MaxItems": {"min": 1, "max": 10000, "response_cap": 50, "layer": "aws_api"}
                },
                "log_redaction": {
                    "redact_in_logs": ["Functions[*].Environment.Variables"],
                    "user_visible": "permitted_for_authorized_user",
                    "layer": "shipflow_safety_execution",
                },
            },
        },
    },
    "lambda.DeleteFunction": {
        "kind": "doc_fix",
        "affects_training_data": True,
        "affects_execution_validation": True,
        "reason": "AWS DeleteFunction docs state deletion is irreversible, Qualifier deletes a single version (failing if referenced by an alias) vs deleting the entire function and all versions/aliases when Qualifier is omitted, and event source mappings are not automatically deleted.",
        "patches": {
            "semantic_requirements": [
                "AWS API behaviour: Irreversible — a deleted Lambda function cannot be recovered.",
                "AWS API behaviour: Without Qualifier, deletes the function, its configuration, and ALL versions and aliases. With Qualifier, deletes only that version and fails if an alias references it.",
                "AWS API behaviour: Event source mappings are NOT deleted automatically; DeleteEventSourceMapping must be called separately (and direct service triggers removed in the source service).",
                "ShipFlow safety policy: Destructive operation; execution layer must show exact FunctionName and Qualifier (if any) and require explicit approval.",
            ],
            "validation_rules": {
                "execution_safeguards": [
                    "Show exact FunctionName and Qualifier (or warn that ALL versions and aliases will be deleted if Qualifier is omitted).",
                    "Note that event source mappings remain until deleted via DeleteEventSourceMapping.",
                ]
            },
        },
    },
    "rds.DescribeDBSnapshots": {
        "kind": "doc_fix",
        "affects_training_data": True,
        "affects_execution_validation": True,
        "reason": "AWS DescribeDBSnapshots docs require SnapshotType when DBSnapshotIdentifier refers to an automated snapshot, and define IncludeShared/IncludePublic interaction constraints.",
        "patches": {
            "semantic_requirements": [
                "AWS API requirement: If DBSnapshotIdentifier refers to an automated snapshot, SnapshotType must also be specified.",
                "AWS API constraint: IncludeShared and IncludePublic do not apply when SnapshotType is 'manual' or 'automated'; IncludePublic does not apply when SnapshotType='shared'; IncludeShared does not apply when SnapshotType='public'.",
                "AWS API constraint: MaxRecords defaults to 100 (valid range 20..100).",
            ],
            "validation_rules": {
                "conditional_requirements": [
                    {
                        "if_condition": "DBSnapshotIdentifier identifies an automated snapshot",
                        "then_require": ["SnapshotType"],
                        "then_value": {"SnapshotType": "automated"},
                        "layer": "aws_api",
                        "rule": "SnapshotType must be specified when DBSnapshotIdentifier refers to an automated snapshot.",
                    }
                ],
                "parameter_constraints": {
                    "MaxRecords": {"min": 20, "max": 100, "default": 100, "layer": "aws_api"}
                },
            },
        },
    },
    "rds.DescribeEvents": {
        "kind": "doc_fix",
        "affects_training_data": True,
        "affects_execution_validation": True,
        "reason": "AWS DescribeEvents docs require SourceType when SourceIdentifier is supplied and explicitly state Filters.Filter.N is not currently supported (while Botocore still defines Filters in the input shape).",
        "patches": {
            "dataset_exclusions": ["Filters"],
            "semantic_requirements": [
                "AWS API requirement: If SourceIdentifier is supplied, SourceType must also be provided, and SourceIdentifier must match the identifier type for SourceType.",
                "AWS API constraint: Do NOT use Filters — AWS documentation explicitly states Filters.Filter.N is not currently supported (retained in optional_parameters solely to match Botocore 1.44.16 input shape; excluded from datasets and execution).",
                "AWS API defaults: Duration defaults to 60 minutes; maximum event retention is 14 days; MaxRecords defaults to 100 (valid range 20..100).",
            ],
            "validation_rules": {
                "conditional_requirements": [
                    {
                        "if_present": ["SourceIdentifier"],
                        "then_require": ["SourceType"],
                        "layer": "aws_api",
                        "rule": "If SourceIdentifier is supplied, SourceType must also be provided.",
                    }
                ],
                "unsupported_parameters": [
                    {
                        "parameter": "Filters",
                        "layer": "aws_api",
                        "reason": "AWS documentation explicitly states Filters.Filter.N is not currently supported.",
                    }
                ],
                "parameter_constraints": {
                    "MaxRecords": {"min": 20, "max": 100, "default": 100, "layer": "aws_api"},
                    "Duration": {"default_minutes": 60, "max_retention_days": 14, "layer": "aws_api"},
                },
            },
            "execution_policy": "Execution layer rejects requests containing unsupported parameter Filters with a clear validation error.",
        },
    },
    "rds.StopDBInstance": {
        "kind": "doc_fix",
        "affects_training_data": True,
        "affects_execution_validation": True,
        "reason": "AWS StopDBInstance docs state stopped instances automatically restart after 7 days, do not apply to Aurora/RDS Custom, and DBSnapshotIdentifier creates a DB snapshot before stopping.",
        "patches": {
            "semantic_requirements": [
                "AWS API behaviour: Applications cannot reach the database while it is stopped.",
                "AWS API behaviour (CRITICAL): Stopping an RDS DB instance is temporary — AWS automatically restarts the instance after 7 days (resuming compute billing).",
                "AWS API constraint: Does not apply to RDS Custom, Aurora MySQL, or Aurora PostgreSQL (use StopDBCluster for Aurora).",
                "AWS API side effect: Supplying optional DBSnapshotIdentifier creates a persistent DB snapshot immediately before stopping.",
            ],
            "validation_rules": {
                "execution_safeguards": [
                    "Warn user before confirmation that stopping is temporary and AWS automatically restarts the instance after 7 days.",
                    "If DBSnapshotIdentifier is provided, warn that a persistent billable DB snapshot will be created before stopping.",
                ]
            },
        },
    },
    "rds.RebootDBInstance": {
        "kind": "doc_fix",
        "affects_training_data": True,
        "affects_execution_validation": True,
        "reason": "AWS RebootDBInstance docs state ForceFailover cannot be enabled unless the DB instance is configured for Multi-AZ, and RebootDBInstance does not apply to RDS Custom.",
        "patches": {
            "semantic_requirements": [
                "AWS API behaviour: Rebooting restarts the database engine service and causes a momentary outage.",
                "AWS API constraint: ForceFailover=true cannot be enabled unless the DB instance is configured for Multi-AZ.",
                "AWS API constraint: Does not apply to RDS Custom (Multi-AZ DB clusters use RebootDBCluster).",
            ],
            "validation_rules": {
                "conditional_requirements": [
                    {
                        "if_condition": "ForceFailover == true",
                        "precondition": "DB instance must be configured for Multi-AZ",
                        "layer": "aws_api",
                        "rule": "ForceFailover cannot be enabled if the DB instance is not Multi-AZ.",
                    }
                ]
            },
        },
    },
    "iam.DeleteUser": {
        "kind": "doc_fix",
        "affects_training_data": True,
        "affects_execution_validation": True,
        "reason": "AWS DeleteUser docs list 9 subordinate entity types that must be removed before deletion (not just access keys and attached policies) and mark deletion irreversible.",
        "patches": {
            "semantic_requirements": [
                "AWS API constraint: Programmatic deletion fails with DeleteConflict unless ALL attached subordinate entities are removed first: password (DeleteLoginProfile), access keys (DeleteAccessKey), signing certificates (DeleteSigningCertificate), SSH public keys (DeleteSSHPublicKey), Git/service-specific credentials (DeleteServiceSpecificCredential), MFA devices (DeactivateMFADevice/DeleteVirtualMFADevice), inline policies (DeleteUserPolicy), attached managed policies (DetachUserPolicy), and group memberships (RemoveUserFromGroup).",
                "ShipFlow safety policy: Permanent and irreversible deletion; execution layer must display exact UserName and require explicit approval.",
            ],
            "validation_rules": {
                "prerequisites": {
                    "layer": "aws_api",
                    "must_remove_before_delete": [
                        "LoginProfile",
                        "AccessKeys",
                        "SigningCertificates",
                        "SSHPublicKeys",
                        "ServiceSpecificCredentials",
                        "MFADevices",
                        "InlinePolicies",
                        "AttachedManagedPolicies",
                        "GroupMemberships",
                    ],
                }
            },
        },
    },
    "iam.DeleteRole": {
        "kind": "doc_fix",
        "affects_training_data": True,
        "affects_execution_validation": True,
        "reason": "AWS DeleteRole docs require removing inline policies and instance profiles in addition to managed policies, forbid deleting service-linked roles directly, and warn that deleting a role used by running EC2 instances breaks applications.",
        "patches": {
            "semantic_requirements": [
                "AWS API constraint: Programmatic deletion fails with DeleteConflict unless inline policies (DeleteRolePolicy), attached managed policies (DetachRolePolicy), and instance profile associations (RemoveRoleFromInstanceProfile) are removed first.",
                "AWS API constraint: Service-linked roles cannot be deleted via DeleteRole (fails with UnmodifiableEntity; must delete through the owning service).",
                "AWS API operational warning: Deleting a role or instance profile associated with a running EC2 instance breaks applications running on that instance.",
                "ShipFlow safety policy: Permanent and irreversible deletion; execution layer must display exact RoleName and require explicit approval.",
            ],
            "validation_rules": {
                "prerequisites": {
                    "layer": "aws_api",
                    "must_remove_before_delete": [
                        "InlinePolicies",
                        "AttachedManagedPolicies",
                        "InstanceProfileAssociations",
                    ],
                    "forbidden_role_types": ["ServiceLinkedRole"],
                }
            },
        },
    },

    # ---------------- 7 HUMAN REVIEW DECISIONS ----------------
    "ec2.CreateSecurityGroup": {
        "kind": "human_decision",
        "affects_training_data": True,
        "affects_execution_validation": True,
        "reason": "Human policy decision: Always ask for VpcId when the user has not specified a VPC; never silently assume the default VPC.",
        "patches": {
            "clarify_when_missing": ["Description", "security group name", "VPC ID"],
            "user_inputs_required": [
                "security group description",
                "security group name",
                "VPC ID (must be supplied by user; do not silently assume default VPC)",
            ],
            "semantic_requirements": [
                "ShipFlow semantic policy: Always ask for VpcId when the user has not specified a VPC; do not silently assume the default VPC.",
                "AWS API constraint: VpcId is required by AWS for nondefault VPCs (AWS defaults to the default VPC only if VpcId is omitted, failing if none exists).",
                "AWS API constraint: GroupName up to 255 chars, cannot start with 'sg-', unique within VPC; Description up to 255 chars with allowed characters.",
            ],
            "validation_rules": {
                "clarification_policy": {
                    "require_user_supplied": ["Description", "GroupName", "VpcId"],
                    "layer": "shipflow_semantic",
                    "rule": "Trigger clarification if VpcId is missing; never silently assume the default VPC.",
                },
                "parameter_constraints": {
                    "GroupName": {"max_length": 255, "disallowed_prefix": "sg-", "layer": "aws_api"},
                    "Description": {"max_length": 255, "layer": "aws_api"},
                },
            },
            "execution_policy": "Execution layer must verify VpcId is present (from user input) before calling CreateSecurityGroup.",
        },
    },
    "s3.GetBucketLocation": {
        "kind": "human_decision",
        "affects_training_data": True,
        "affects_execution_validation": True,
        "reason": "Human policy decision: Retain s3.GetBucketLocation for compatibility, prefer s3.HeadBucket for new location-related requests, and document LocationConstraint normalization (us-east-1 -> null, EU -> eu-west-1).",
        "patches": {
            "semantic_requirements": [
                "ShipFlow compatibility policy: Retained for backward compatibility; prefer s3.HeadBucket for new bucket-region discovery requests per AWS best-practice guidance.",
                "AWS API behaviour: LocationConstraint returns null/empty for buckets in us-east-1 and 'EU' for buckets in eu-west-1; normalize null -> 'us-east-1' and 'EU' -> 'eu-west-1'.",
                "AWS API constraint: Not supported for directory buckets; cross-account calls outside the bucket's home region fail because bucket policy does not apply outside home region.",
            ],
            "execution_policy": (
                "Execution layer normalizes LocationConstraint output (null/empty -> 'us-east-1', 'EU' -> 'eu-west-1') "
                "and may prefer HeadBucket for general bucket-region lookup workflows."
            ),
            "validation_rules": {
                "compatibility_status": {
                    "status": "retained_legacy",
                    "preferred_alternative": "s3.HeadBucket",
                    "output_normalization": {"null": "us-east-1", "EU": "eu-west-1"},
                    "layer": "shipflow_safety_execution",
                }
            },
        },
    },
    "lambda.GetFunction": {
        "kind": "human_decision",
        "affects_training_data": False,
        "affects_execution_validation": True,
        "reason": "Human policy decision: Redact Code.Location (pre-signed 10-min download URL) and Configuration.Environment.Variables from application/execution logs while allowing authorized users to view legitimate API results.",
        "patches": {
            "sensitive": True,
            "semantic_requirements": [
                "AWS API behaviour: Response includes Code.Location (a 10-minute pre-signed URL to download the deployment package) and Configuration.Environment (omitted by AWS from CloudTrail logs).",
                "ShipFlow safety policy: Redact Code.Location and Configuration.Environment.Variables from application and execution logs (and never store secrets in training data), without blocking authorized users from viewing legitimate API results interactively.",
            ],
            "output_policy": (
                "Redact Code.Location and Configuration.Environment.Variables from application logs, execution logs, and reports. "
                "Authorized users may view legitimate API results in the interactive session."
            ),
            "validation_rules": {
                "log_redaction": {
                    "redact_in_logs": ["Code.Location", "Configuration.Environment.Variables"],
                    "user_visible": "permitted_for_authorized_user",
                    "layer": "shipflow_safety_execution",
                }
            },
        },
    },
    "lambda.GetFunctionConfiguration": {
        "kind": "human_decision",
        "affects_training_data": False,
        "affects_execution_validation": True,
        "reason": "Human policy decision: Redact Environment.Variables from application/execution logs while allowing authorized users to view legitimate API results.",
        "patches": {
            "sensitive": True,
            "semantic_requirements": [
                "AWS API behaviour: Response includes Environment (omitted by AWS from CloudTrail logs).",
                "ShipFlow safety policy: Redact Environment.Variables from application and execution logs (and never store secrets in training data), without blocking authorized users from viewing legitimate API results interactively.",
            ],
            "output_policy": (
                "Redact Environment.Variables from application logs, execution logs, and reports. "
                "Authorized users may view legitimate API results in the interactive session."
            ),
            "validation_rules": {
                "log_redaction": {
                    "redact_in_logs": ["Environment.Variables"],
                    "user_visible": "permitted_for_authorized_user",
                    "layer": "shipflow_safety_execution",
                }
            },
        },
    },
    "lambda.ListVersionsByFunction": {
        "kind": "human_decision",
        "affects_training_data": False,
        "affects_execution_validation": True,
        "reason": "Human policy decision: Redact Environment.Variables from application/execution logs across returned FunctionConfiguration versions while allowing authorized users to view legitimate API results.",
        "patches": {
            "sensitive": True,
            "semantic_requirements": [
                "AWS API constraint: MaxItems valid range 1..10000, capped at 50 items per response; response Versions items include Environment (omitted from CloudTrail logs).",
                "ShipFlow safety policy: Redact Versions[*].Environment.Variables from application and execution logs (and never store secrets in training data), without blocking authorized users from viewing legitimate API results interactively.",
            ],
            "output_policy": (
                "Redact Versions[*].Environment.Variables from application logs, execution logs, and reports. "
                "Authorized users may view legitimate API results in the interactive session."
            ),
            "validation_rules": {
                "log_redaction": {
                    "redact_in_logs": ["Versions[*].Environment.Variables"],
                    "user_visible": "permitted_for_authorized_user",
                    "layer": "shipflow_safety_execution",
                }
            },
        },
    },
    "lambda.PublishVersion": {
        "kind": "human_decision",
        "affects_training_data": False,
        "affects_execution_validation": True,
        "reason": "Human policy decision: Redact sensitive environment data (Environment.Variables) from application/execution logs while allowing authorized users to view legitimate API results.",
        "patches": {
            "sensitive": True,
            "semantic_requirements": [
                "AWS API behaviour: Does not publish a new version if code and configuration have not changed since the last version; response includes Environment (omitted from CloudTrail logs).",
                "ShipFlow safety policy: Redact Environment.Variables from application and execution logs (and never store secrets in training data), without blocking authorized users from viewing legitimate API results interactively.",
            ],
            "output_policy": (
                "Redact Environment.Variables from application logs, execution logs, and reports. "
                "Authorized users may view legitimate API results in the interactive session."
            ),
            "validation_rules": {
                "log_redaction": {
                    "redact_in_logs": ["Environment.Variables"],
                    "user_visible": "permitted_for_authorized_user",
                    "layer": "shipflow_safety_execution",
                }
            },
        },
    },
    "iam.GetUser": {
        "kind": "human_decision",
        "affects_training_data": True,
        "affects_execution_validation": True,
        "reason": "Human policy decision: Allow omitted UserName only when the user explicitly asks about their current IAM identity; for ambiguous requests, ask for clarification.",
        "patches": {
            "clarify_when_missing": ["user name (unless explicitly asking about current IAM identity)"],
            "user_inputs_required": ["IAM user name (or explicit request for current caller identity)"],
            "semantic_requirements": [
                "ShipFlow semantic policy: Allow omitted UserName ONLY when the user explicitly asks about their current IAM identity (e.g., 'my IAM user', 'current user'); for ambiguous requests without UserName, ask for clarification.",
                "AWS API behaviour: If UserName is omitted, IAM resolves the caller from the signing access key ID; calling GetUser without UserName fails when authenticated with IAM role / STS temporary credentials.",
            ],
            "validation_rules": {
                "clarification_policy": {
                    "allow_omitted_UserName_only_when": "user explicitly asks about current IAM identity",
                    "otherwise_require_clarification": ["UserName"],
                    "layer": "shipflow_semantic",
                }
            },
            "execution_policy": (
                "Execution layer allows UserName=None only when intent explicitly targets the caller's own IAM identity "
                "(and reports a clear error if active credentials are STS/assumed-role credentials)."
            ),
        },
    },
}

# Preserve the 4 semantic-audit DEFER operations as deferred in v3.
DEFER_UPDATES = {
    "ec2.CreateKeyPair": {
        "generation_status": "deferred",
        "deferral_reason": sem_mod.DEFERRALS["ec2.CreateKeyPair"],
        "reason": "Semantic audit DEFER preserved: response contains a one-time private key requiring a no-log, show-once execution handler.",
    },
    "s3.GetObject": {
        "generation_status": "deferred",
        "deferral_reason": sem_mod.DEFERRALS["s3.GetObject"],
        "reason": "Semantic audit DEFER preserved: requires sandboxed download destination, filename sanitization, and overwrite refusal.",
    },
    "lambda.Invoke": {
        "generation_status": "deferred",
        "deferral_reason": sem_mod.DEFERRALS["lambda.Invoke"],
        "reason": "Semantic audit DEFER preserved: side-effecting execution and payload redaction safeguards not yet built.",
    },
    "iam.CreateUser": {
        "generation_status": "deferred",
        "deferral_reason": sem_mod.DEFERRALS["iam.CreateUser"],
        "reason": "Semantic audit DEFER preserved: awaiting human decision on confirm vs explicit_approval.",
    },
}


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def build_v3(v2_ops):
    v3_ops = []
    change_log = []

    for orig_op in v2_ops:
        op = copy.deepcopy(orig_op)
        key = f"{op['service']}.{op['operation']}"

        if key in REFINEMENTS:
            ref = REFINEMENTS[key]
            before_snap = {}
            after_snap = {}
            for field, new_val in ref["patches"].items():
                before_snap[field] = op.get(field, "<absent>")
                op[field] = copy.deepcopy(new_val)
                after_snap[field] = new_val
            change_log.append({
                "operation": key,
                "kind": ref["kind"],
                "doc_url": DOCS_URLS[op["service"]].format(op=op["operation"]),
                "before": before_snap,
                "after": after_snap,
                "reason": ref["reason"],
                "affects_training_data": ref["affects_training_data"],
                "affects_execution_validation": ref["affects_execution_validation"],
            })

        if key in DEFER_UPDATES:
            du = DEFER_UPDATES[key]
            before_snap = {
                "generation_status": op.get("generation_status"),
                "deferral_reason": op.get("deferral_reason"),
            }
            op["generation_status"] = du["generation_status"]
            op["deferral_reason"] = du["deferral_reason"]
            after_snap = {
                "generation_status": op["generation_status"],
                "deferral_reason": op["deferral_reason"],
            }
            change_log.append({
                "operation": key,
                "kind": "deferral_sync",
                "doc_url": DOCS_URLS[op["service"]].format(op=op["operation"]),
                "before": before_snap,
                "after": after_snap,
                "reason": du["reason"],
                "affects_training_data": True,
                "affects_execution_validation": True,
            })

        v3_ops.append(op)

    return v3_ops, change_log


def validate_v3(v3_ops, v2_ops, v1_ops, doc_audit, session):
    errors = []
    warnings = []
    models = {}

    names = [f"{o['service']}.{o['operation']}" for o in v3_ops]
    if len(v3_ops) != EXPECTED_OPERATIONS:
        errors.append(f"Expected {EXPECTED_OPERATIONS} operations, found {len(v3_ops)}.")
    dupes = sorted(n for n, c in Counter(names).items() if c > 1)
    if dupes:
        errors.append(f"Duplicate operations: {dupes}")
    if botocore.__version__ != EXPECTED_BOTOCORE:
        errors.append(f"Expected botocore {EXPECTED_BOTOCORE}, found {botocore.__version__}.")

    v1_names = [f"{o['service']}.{o['operation']}" for o in v1_ops]
    if names != v1_names:
        errors.append("Operation list or ordering differs from original v1 catalogue.")

    ready = [o for o in v3_ops if o["generation_status"] == "ready"]
    deferred = [o for o in v3_ops if o["generation_status"] == "deferred"]
    if len(ready) != EXPECTED_READY:
        errors.append(f"Expected {EXPECTED_READY} ready operations, found {len(ready)}.")
    if len(deferred) != EXPECTED_DEFERRED:
        errors.append(f"Expected {EXPECTED_DEFERRED} deferred operations, found {len(deferred)}.")

    # Verify the 4 semantic-audit DEFER ops are deferred
    for dname in DEFER_UPDATES:
        match = next((o for o in v3_ops if f"{o['service']}.{o['operation']}" == dname), None)
        if not match or match["generation_status"] != "deferred" or not match.get("deferral_reason"):
            errors.append(f"{dname} must remain deferred with a deferral_reason.")

    # Per-operation Botocore + v3 policy + extended rule checks
    per_op_results = []
    for op in v3_ops:
        key = f"{op['service']}.{op['operation']}"
        op_errs, op_warns = [], []

        if op["service"] not in models:
            models[op["service"]] = session.get_service_model(op["service"])
        model = models[op["service"]]

        if op["operation"] not in model.operation_names:
            op_errs.append(f"{key}: not in botocore {botocore.__version__}")
            per_op_results.append({"name": key, "status": "fail", "errors": op_errs, "warnings": op_warns})
            errors.extend(op_errs)
            continue

        op_model = model.operation_model(op["operation"])
        shape = op_model.input_shape
        top_members = list(shape.members) if shape else []
        top_required = list(shape.required_members) if shape else []
        expected_optional = [m for m in top_members if m not in top_required]

        if op["required_parameters"] != top_required:
            op_errs.append(f"{key}: required_parameters {op['required_parameters']} != botocore {top_required}")
        if op["optional_parameters"] != expected_optional:
            op_errs.append(f"{key}: optional_parameters != botocore optional members")

        # Validate choice_groups
        for idx, grp in enumerate(op.get("choice_groups", []), start=1):
            members_here = v2_mod.scope_members(op_model, grp.get("scope"))
            if members_here is None:
                op_errs.append(f"{key}: choice group {idx} invalid scope {grp.get('scope')}")
                continue
            seen = []
            for alt in grp.get("alternatives", []):
                for name in alt:
                    seen.append(name)
                    if name not in members_here:
                        op_errs.append(f"{key}: choice group {idx} unknown param '{name}'")
                    elif op["generation_status"] == "ready" and v2_mod.member_kind(members_here[name]) == "complex":
                        op_errs.append(f"{key}: ready op has complex choice param '{name}'")
            shared = sorted(n for n, c in Counter(seen).items() if c > 1)
            if shared:
                op_errs.append(f"{key}: choice group {idx} alternatives overlap: {shared}")

        # Validate risk / approval / destructive
        if op["risk"] not in v2_mod.RISKS:
            op_errs.append(f"{key}: unknown risk {op['risk']}")
        if op["approval"] != v2_mod.EXPECTED_APPROVAL.get(op["risk"]):
            op_errs.append(f"{key}: approval {op['approval']} mismatches risk {op['risk']}")
        if op["destructive"] != (op["risk"] == "destructive"):
            op_errs.append(f"{key}: destructive flag mismatch")

        # Validate region_policy (v3 extended)
        rp = op["region_policy"]
        if rp not in REGION_POLICIES_V3:
            op_errs.append(f"{key}: unknown v3 region_policy '{rp}'")
        if op["service"] == "iam" and rp != "global_null":
            op_errs.append(f"{key}: IAM must use global_null")
        if op["service"] != "iam" and rp == "global_null":
            op_errs.append(f"{key}: global_null reserved for IAM")
        if rp == "location_constraint" and key != "s3.CreateBucket":
            op_errs.append(f"{key}: location_constraint reserved for s3.CreateBucket")
        if rp == "global_or_bucket_region_match" and key != "s3.ListBuckets":
            op_errs.append(f"{key}: global_or_bucket_region_match reserved for s3.ListBuckets")

        # Validate sensitivity & log redaction
        if op["sensitive"]:
            text = " ".join(
                op.get("semantic_requirements", [])
                + [op.get("output_policy") or "", op.get("execution_policy") or ""]
            ).lower()
            if "log" not in text:
                op_errs.append(f"{key}: sensitive operation lacks logging/redaction rule")

        # Validate dataset exclusions
        excluded = set(op.get("dataset_exclusions", []))
        for name in sorted(excluded - set(top_members)):
            op_errs.append(f"{key}: dataset_exclusion '{name}' not in Botocore input shape")
        for name in top_members:
            if name in v2_mod.DATASET_EXCLUDED_MEMBERS and name not in excluded:
                op_errs.append(f"{key}: secret/data member '{name}' missing from dataset_exclusions")

        # Validate v3 validation_rules references (only check valid Botocore parameter names)
        vr = op.get("validation_rules", {})
        for mx in vr.get("mutually_exclusive_groups", []):
            for p in mx.get("parameters", []):
                if p not in top_members:
                    op_errs.append(f"{key}: mutually_exclusive_groups names unknown param '{p}'")
        for cr in vr.get("conditional_requirements", []):
            for p in cr.get("if_present", []) + cr.get("then_require", []) + cr.get("forbidden_parameters", []):
                if p not in top_members:
                    op_errs.append(f"{key}: conditional_requirements names unknown param '{p}'")
            ep = cr.get("endpoint_must_match")
            if ep and ep not in top_members:
                op_errs.append(f"{key}: endpoint_must_match unknown param '{ep}'")
        for up in vr.get("unsupported_parameters", []):
            if up.get("parameter") not in top_members:
                op_errs.append(f"{key}: unsupported_parameters unknown param '{up.get('parameter')}'")
        for p in vr.get("parameter_constraints", {}):
            if p not in top_members:
                op_errs.append(f"{key}: parameter_constraints unknown param '{p}'")

        # Check ready complex params
        if op["generation_status"] == "ready":
            complex_req = [n for n in top_required if v2_mod.member_kind(shape.members[n]) == "complex"]
            if complex_req:
                op_errs.append(f"{key}: ready op has complex required params {complex_req}")
        elif not op.get("deferral_reason"):
            op_errs.append(f"{key}: deferred without deferral_reason")

        # Update validation fields on op copy
        op["validation_status"] = "fail" if op_errs else ("pass_with_warnings" if op_warns else "pass")
        op["validation_errors"] = op_errs
        op["validation_warnings"] = op_warns

        errors.extend(op_errs)
        warnings.extend(op_warns)
        per_op_results.append({
            "name": key,
            "validation_status": op["validation_status"],
            "errors": op_errs,
            "warnings": op_warns,
            "generation_status": op["generation_status"],
            "risk": op["risk"],
            "approval": op["approval"],
            "sensitive": op["sensitive"],
            "region_policy": op["region_policy"],
        })

    # Verify all 13 doc fixes + 7 human decisions from doc audit were addressed
    doc_ops = {o["name"]: o for o in doc_audit["operations"]}
    expected_20 = {name for name, o in doc_ops.items() if o["verdict"] in ("NEEDS_FIX", "NEEDS_HUMAN_REVIEW")}
    applied_20 = {k for k, v in REFINEMENTS.items()}
    if expected_20 != applied_20:
        errors.append(f"Refinement coverage mismatch vs doc audit: expected {sorted(expected_20 ^ applied_20)}")

    # Regression check: verify the 50-4-17 operations not in REFINEMENTS or DEFER_UPDATES are byte-identical to v2
    v2_map = {f"{o['service']}.{o['operation']}": o for o in v2_ops}
    v3_map = {f"{o['service']}.{o['operation']}": o for o in v3_ops}
    untouched = [k for k in v3_map if k not in REFINEMENTS and k not in DEFER_UPDATES]
    unexpected_changes = [k for k in untouched if v3_map[k] != v2_map[k]]
    if unexpected_changes:
        errors.append(f"Unexpected changes in untouched operations: {unexpected_changes}")

    # Real programmatic checks for conditional rules, clarification coverage, invalid combinations, and unsafe defaults
    cond_ops = {
        "ec2.DescribeSecurityGroups", "ec2.DeleteSecurityGroup", "s3.ListBuckets",
        "s3.DeleteObject", "lambda.ListFunctions", "rds.DescribeDBSnapshots",
        "rds.DescribeEvents", "rds.RebootDBInstance",
    }
    cond_ok = all(
        bool(v3_map[k].get("validation_rules", {}).get("conditional_requirements"))
        for k in cond_ops
    )
    if not cond_ok:
        errors.append("One or more conditional-requirement operations lack structured validation_rules.conditional_requirements.")

    clarify_ok = True
    for op in ready:
        k = f"{op['service']}.{op['operation']}"
        needs_clarify = bool(op["required_parameters"] or op.get("choice_groups") or k in ("ec2.CreateSecurityGroup", "iam.GetUser"))
        if needs_clarify and not op.get("clarify_when_missing"):
            clarify_ok = False
            errors.append(f"{k}: ready operation needing user input has empty clarify_when_missing.")

    combos_ok = (
        bool(v3_map["ec2.DescribeInstances"].get("validation_rules", {}).get("mutually_exclusive_groups"))
        and "Filters" in v3_map["rds.DescribeEvents"].get("dataset_exclusions", [])
        and any(u.get("parameter") == "Filters" for u in v3_map["rds.DescribeEvents"].get("validation_rules", {}).get("unsupported_parameters", []))
    )
    if not combos_ok:
        errors.append("Invalid parameter combination / unsupported parameter rules check failed.")

    lambda_sensitive_ops = {
        "lambda.ListFunctions", "lambda.GetFunction", "lambda.GetFunctionConfiguration",
        "lambda.ListVersionsByFunction", "lambda.PublishVersion",
    }
    defaults_ok = (
        "VPC ID" in v3_map["ec2.CreateSecurityGroup"].get("clarify_when_missing", [])
        and bool(v3_map["iam.GetUser"].get("validation_rules", {}).get("clarification_policy"))
        and any("7 days" in s for s in v3_map["rds.StopDBInstance"].get("semantic_requirements", []))
        and bool(v3_map["s3.GetBucketLocation"].get("validation_rules", {}).get("compatibility_status"))
        and all(
            v3_map[k].get("sensitive") is True
            and bool(v3_map[k].get("output_policy"))
            and bool(v3_map[k].get("validation_rules", {}).get("log_redaction"))
            for k in lambda_sensitive_ops
        )
    )
    if not defaults_ok:
        errors.append("Unsafe defaults / sensitivity redaction checks failed.")

    # Run legacy v2 validator on v3 to verify exact compatibility / expected schema extension delta
    v2_legacy_results, v2_legacy_gerrs, v2_legacy_gwarns = v2_mod.validate_operations(v3_ops, session)
    legacy_non_region_errors = [
        e for e in (v2_legacy_gerrs + [err for r in v2_legacy_results for err in r["errors"]])
        if "unknown region policy 'global_or_bucket_region_match'" not in e
    ]

    # Run legacy semantic_audit_v2 checks on the 50 ready ops in v3
    sem_audit_results = [
        sem_mod.audit_operation(op, models, "pass")
        for op in ready
    ]
    sem_non_defer_issues = [
        r for r in sem_audit_results if r["verdict"] != "PASS"
    ]

    return {
        "errors": errors,
        "warnings": warnings,
        "per_op_results": per_op_results,
        "untouched_count": len(untouched),
        "unexpected_changes": unexpected_changes,
        "cond_ok": cond_ok,
        "clarify_ok": clarify_ok,
        "combos_ok": combos_ok,
        "defaults_ok": defaults_ok,
        "legacy_v2_validator_summary": {
            "total_errors": len(v2_legacy_gerrs) + sum(len(r["errors"]) for r in v2_legacy_results),
            "expected_v3_region_extension_delta": [
                e for r in v2_legacy_results for e in r["errors"]
                if "unknown region policy 'global_or_bucket_region_match'" in e
            ],
            "unexpected_legacy_v2_errors": legacy_non_region_errors,
            "legacy_v2_warnings": v2_legacy_gwarns + [w for r in v2_legacy_results for w in r["warnings"]],
        },
        "semantic_audit_v2_on_v3_ready": {
            "ready_ops_checked": len(sem_audit_results),
            "pass_count": sum(1 for r in sem_audit_results if r["verdict"] == "PASS"),
            "non_pass": sem_non_defer_issues,
        },
    }


def write_review_md(v3_cat, val_report):
    t = val_report["totals"]
    lines = [
        "# ShipFlow NL — Full v2 Catalogue v3 Review Summary",
        "",
        f"- **Status:** {v3_cat['status']}",
        f"- **Botocore Version:** `{v3_cat['botocore_version']}`",
        f"- **Total Operations:** {t['operations']} (`ready`: **{t['ready_operations']}**, `deferred`: **{t['deferred_operations']}**)",
        f"- **Untouched Operations Verified Identical to v2:** {val_report['regression']['untouched_operations_verified_identical']} / {t['operations']}",
        f"- **v3 Validation Errors:** {len(val_report['validation_errors'])}",
        "",
        "## Risk & Approval Distribution (All 71 / Ready 50)",
        "",
        f"- **All 71 by Risk:** {t['risk_distribution_all']}",
        f"- **Ready 50 by Risk:** {t['risk_distribution_ready']}",
        f"- **All 71 by Approval:** {t['approval_distribution_all']}",
        f"- **Ready 50 by Approval:** {t['approval_distribution_ready']}",
        f"- **Sensitive Operations (All / Ready):** {len(t['sensitive_operations_all'])} all / {len(t['sensitive_operations_ready'])} ready — {', '.join(f'`{n}`' for n in t['sensitive_operations_all'])}",
        "",
        "## Minimal Compatible Schema Extensions Introduced in v3",
        "",
        "1. `region_policy = \"global_or_bucket_region_match\"` (for `s3.ListBuckets`): captures AWS's rule that omitting `BucketRegion` lists general-purpose buckets globally while specifying `BucketRegion` requires matching the regional endpoint.",
        "2. `validation_rules` (optional object on refined operations) containing structured, layer-tagged (`aws_api`, `shipflow_semantic`, `shipflow_safety_execution`) constraints:",
        "   - `mutually_exclusive_groups` (`ec2.DescribeInstances`)",
        "   - `conditional_requirements` (`ec2.DescribeSecurityGroups`, `ec2.DeleteSecurityGroup`, `s3.ListBuckets`, `s3.DeleteObject`, `lambda.ListFunctions`, `rds.DescribeDBSnapshots`, `rds.DescribeEvents`, `rds.RebootDBInstance`)",
        "   - `unsupported_parameters` (`rds.DescribeEvents` -> `Filters`)",
        "   - `parameter_constraints` (ranges, lengths, defaults)",
        "   - `clarification_policy` (`ec2.CreateSecurityGroup`, `ec2.DeleteSecurityGroup`, `iam.GetUser`)",
        "   - `prerequisites` (`iam.DeleteUser`, `iam.DeleteRole`)",
        "   - `execution_safeguards` / `compatibility_status` (`ec2.DeleteSecurityGroup`, `lambda.DeleteFunction`, `rds.StopDBInstance`, `s3.GetBucketLocation`)",
        "   - `log_redaction` (`lambda.ListFunctions`, `lambda.GetFunction`, `lambda.GetFunctionConfiguration`, `lambda.ListVersionsByFunction`, `lambda.PublishVersion`) separating application/execution log redaction from authorized user-visible output.",
        "",
        "## Deferred Operations Preserved (21 total: 17 existing + 4 semantic-audit DEFER)",
        "",
    ]
    for name in t["deferred_list"]:
        op = next(o for o in v3_cat["operations"] if f"{o['service']}.{o['operation']}" == name)
        lines.append(f"- **`{name}`** — {op['deferral_reason']}")
    lines += [
        "",
        "## Layer Separation Summary",
        "",
        "- **AWS API Requirements:** Parameter rules, mutual exclusions, conditional requirements, unsupported parameters, lifecycle defaults (e.g., RDS 7-day auto-restart), and deletion prerequisites come strictly from fetched official AWS API documentation.",
        "- **Botocore Schema Requirements:** `required_parameters` and `optional_parameters` match Botocore `1.44.16` input shapes verbatim (e.g., `rds.DescribeEvents` retains `Filters` in `optional_parameters` for schema fidelity while `dataset_exclusions` + `unsupported_parameters` block its use).",
        "- **ShipFlow Semantic Requirements:** Clarification triggers (`ec2.CreateSecurityGroup` `VpcId`, `ec2.DeleteSecurityGroup`, `iam.GetUser` explicit-self rule) and choice-group enforcement.",
        "- **ShipFlow Safety & Execution Policies:** Destructive explicit approvals, log redaction of Lambda `Environment.Variables` and `Code.Location` without hiding legitimate results from authorized users, and retaining `s3.GetBucketLocation` as legacy-compatible while preferring `s3.HeadBucket`.",
        "",
    ]
    with open(V3_REVIEW_MD_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def write_changelog_md(change_log):
    lines = [
        "# ShipFlow NL — Full v2 Catalogue v3 Change Log",
        "",
        f"Total operations updated: **{len(change_log)}** (13 AWS documentation fixes + 7 human review decisions + 4 semantic-audit DEFER alignments).",
        "",
    ]
    for entry in change_log:
        lines += [
            f"## `{entry['operation']}` ({entry['kind']})",
            "",
            f"- **Supporting AWS Documentation:** {entry['doc_url']}",
            f"- **Affects Training Data:** {'Yes' if entry['affects_training_data'] else 'No'}",
            f"- **Affects Execution-Layer Validation:** {'Yes' if entry['affects_execution_validation'] else 'No'}",
            f"- **Reason for Change:** {entry['reason']}",
            f"- **Previous Behaviour:** `{json.dumps(entry['before'], ensure_ascii=False)}`",
            f"- **New Behaviour:** `{json.dumps(entry['after'], ensure_ascii=False)}`",
            "",
        ]
    with open(V3_CHANGELOG_MD_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    v1_cat = load_json(V1_CATALOGUE_PATH)
    v2_cat = load_json(V2_CATALOGUE_PATH)
    doc_audit = load_json(DOC_AUDIT_PATH)

    v3_ops, change_log = build_v3(v2_cat["operations"])
    session = botocore.session.get_session()
    val = validate_v3(v3_ops, v2_cat["operations"], v1_cat["operations"], doc_audit, session)

    ready = [o for o in v3_ops if o["generation_status"] == "ready"]
    deferred = [o for o in v3_ops if o["generation_status"] == "deferred"]
    names = lambda ops: [f"{o['service']}.{o['operation']}" for o in ops]

    totals = {
        "operations": len(v3_ops),
        "by_service": dict(Counter(o["service"] for o in v3_ops)),
        "ready_operations": len(ready),
        "deferred_operations": len(deferred),
        "suggested_examples_all": sum(o["suggested_examples"] for o in v3_ops),
        "suggested_examples_ready": sum(o["suggested_examples"] for o in ready),
        "risk_distribution_all": dict(Counter(o["risk"] for o in v3_ops)),
        "risk_distribution_ready": dict(Counter(o["risk"] for o in ready)),
        "approval_distribution_all": dict(Counter(o["approval"] for o in v3_ops)),
        "approval_distribution_ready": dict(Counter(o["approval"] for o in ready)),
        "validation_status_counts": dict(Counter(o["validation_status"] for o in v3_ops)),
        "deferred_list": names(deferred),
        "sensitive_operations_all": [f"{o['service']}.{o['operation']}" for o in v3_ops if o["sensitive"]],
        "sensitive_operations_ready": [f"{o['service']}.{o['operation']}" for o in ready if o["sensitive"]],
    }

    passed = (
        len(val["errors"]) == 0
        and len(val["legacy_v2_validator_summary"]["unexpected_legacy_v2_errors"]) == 0
        and val["semantic_audit_v2_on_v3_ready"]["pass_count"] == EXPECTED_READY
    )

    v3_cat = {
        "status": "REFINED PROPOSAL v3 - validated against Botocore 1.44.16, official AWS documentation, and approved human policy decisions. Dataset not generated. v1 and v2 reports unmodified.",
        "source": V2_CATALOGUE_PATH,
        "documentation_audit_source": DOC_AUDIT_PATH,
        "botocore_version": botocore.__version__,
        "totals": totals,
        "operations": v3_ops,
    }

    val_report = {
        "verdict": "PASSED: All 71 operations accounted for, 20 refinements + 4 deferrals verified, 0 errors." if passed else "FAILED: See validation_errors.",
        "passed": passed,
        "botocore_version": botocore.__version__,
        "expected_botocore_version": EXPECTED_BOTOCORE,
        "source_catalogue": V3_CATALOGUE_PATH,
        "checks_executed": {
            "1_json_parsing": True,
            "2_exact_operation_count_71": len(v3_ops) == 71,
            "3_no_missing_or_duplicates": len(v3_ops) == 71 and len(set(names(v3_ops))) == 71,
            "4_botocore_version_1_44_16": botocore.__version__ == EXPECTED_BOTOCORE,
            "5_required_parameters": not any("required_parameters" in e for e in val["errors"]),
            "6_conditional_requirements": val["cond_ok"],
            "7_alternative_parameter_groups": not any("choice group" in e for e in val["errors"]),
            "8_clarification_rules": val["clarify_ok"],
            "9_all_13_doc_corrections_applied": sum(1 for c in change_log if c["kind"] == "doc_fix") == 13,
            "10_all_7_human_decisions_applied": sum(1 for c in change_log if c["kind"] == "human_decision") == 7,
            "11_risk_classifications": not any("unknown risk" in e for e in val["errors"]),
            "12_approval_classifications": not any("approval" in e for e in val["errors"]),
            "13_sensitive_output_policies": not any("sensitive operation" in e for e in val["errors"]),
            "14_dataset_exclusions": not any("dataset_exclusion" in e for e in val["errors"]),
            "15_deferred_operation_status": len(deferred) == EXPECTED_DEFERRED and not any("must remain deferred" in e for e in val["errors"]),
            "16_no_unsupported_parameter_names": not any("unknown param" in e for e in val["errors"]),
            "17_no_invalid_parameter_combinations": val["combos_ok"],
            "18_no_unsafe_defaults": val["defaults_ok"],
        },
        "totals": totals,
        "regression": {
            "compared_against": [V1_CATALOGUE_PATH, V2_CATALOGUE_PATH],
            "changed_operations_count": len(change_log),
            "changed_operations": [c["operation"] for c in change_log],
            "untouched_operations_verified_identical": val["untouched_count"],
            "unexpected_changes_in_untouched": val["unexpected_changes"],
            "legacy_v2_validator_on_v3": val["legacy_v2_validator_summary"],
            "semantic_audit_v2_on_v3_ready": val["semantic_audit_v2_on_v3_ready"],
        },
        "validation_errors": val["errors"],
        "validation_warnings": val["warnings"],
        "operations": val["per_op_results"],
    }

    os.makedirs("reports/catalogue", exist_ok=True)
    with open(V3_CATALOGUE_PATH, "w", encoding="utf-8") as f:
        json.dump(v3_cat, f, indent=2)
    with open(V3_VALIDATION_PATH, "w", encoding="utf-8") as f:
        json.dump(val_report, f, indent=2)
    write_review_md(v3_cat, val_report)
    write_changelog_md(change_log)

    print("V3 Catalogue:", V3_CATALOGUE_PATH)
    print("V3 Validation:", V3_VALIDATION_PATH)
    print("V3 Review MD:", V3_REVIEW_MD_PATH)
    print("V3 Changelog MD:", V3_CHANGELOG_MD_PATH)
    print("Operations:", totals["operations"], "| Ready:", totals["ready_operations"], "| Deferred:", totals["deferred_operations"])
    print("Changed:", len(change_log), "| Untouched identical:", val["untouched_count"])
    print("Legacy v2 unexpected errors:", len(val["legacy_v2_validator_summary"]["unexpected_legacy_v2_errors"]))
    print("Semantic audit v2 PASS on v3 ready:", val["semantic_audit_v2_on_v3_ready"]["pass_count"], "/", EXPECTED_READY)
    print("Passed:", passed)
    if val["errors"]:
        print("ERRORS:", val["errors"])
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
