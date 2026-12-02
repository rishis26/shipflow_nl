"""Split-disjoint behavioural, educational, CLI, guidance, refusal, ambiguity,
multi-turn, and safety examples for ShipFlow NL (shipflow_v3_1).

All topics, phrasing frames, synthetic identifiers, and scenarios are strictly
partitioned across ('train', 'valid', 'test') to prevent cross-split leakage,
and every JSON assistant turn is validated against Botocore 1.44.16 + the V3
catalogue during dataset generation.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from catalogue_loader import CatalogueBundle
from semantic_validator import validate_assistant_payload
from shipflow_prompts import build_chat_messages

VALID_REGIONS_BY_SPLIT: dict[str, list[str]] = {
    "train": ["us-east-1", "us-west-2", "eu-west-1", "ap-south-1"],
    "valid": ["us-east-2", "eu-central-1"],
    "test": ["ap-southeast-1", "ap-southeast-2"],
}

SYNTH_IDS_BY_SPLIT: dict[str, dict[str, list[str]]] = {
    "train": {
        "instance": ["i-example-trn-01", "i-example-trn-02", "i-example-trn-03"],
        "bucket": ["example-bucket-trn-01", "example-bucket-trn-02", "example-bucket-trn-03"],
        "fn": ["example-fn-trn-01", "example-fn-trn-02", "example-fn-trn-03"],
        "db": ["example-db-trn-01", "example-db-trn-02", "example-db-trn-03"],
        "dbsnap": ["example-dbsnap-trn-01", "example-dbsnap-trn-02"],
        "sg": ["sg-example-trn-01", "sg-example-trn-02"],
        "sg_name": ["example-sg-trn-01", "example-sg-trn-02"],
        "vpc": ["vpc-example-trn-01", "vpc-example-trn-02"],
        "role": ["example-role-trn-01", "example-role-trn-02"],
        "user": ["example-user-trn-01", "example-user-trn-02"],
        "policy": ["arn:aws:iam::000000000000:policy/example-pol-trn-01"],
        "key": ["logs/example-trn-01.json", "logs/example-trn-02.json"],
        "vol": ["vol-example-trn-01", "vol-example-trn-02"],
        "snap": ["snap-example-trn-01", "snap-example-trn-02"],
    },
    "valid": {
        "instance": ["i-example-val-01", "i-example-val-02"],
        "bucket": ["example-bucket-val-01", "example-bucket-val-02"],
        "fn": ["example-fn-val-01", "example-fn-val-02"],
        "db": ["example-db-val-01", "example-db-val-02"],
        "dbsnap": ["example-dbsnap-val-01"],
        "sg": ["sg-example-val-01"],
        "sg_name": ["example-sg-val-01"],
        "vpc": ["vpc-example-val-01"],
        "role": ["example-role-val-01"],
        "user": ["example-user-val-01"],
        "policy": ["arn:aws:iam::000000000000:policy/example-pol-val-01"],
        "key": ["logs/example-val-01.json"],
        "vol": ["vol-example-val-01"],
        "snap": ["snap-example-val-01"],
    },
    "test": {
        "instance": ["i-example-tst-01", "i-example-tst-02"],
        "bucket": ["example-bucket-tst-01", "example-bucket-tst-02"],
        "fn": ["example-fn-tst-01", "example-fn-tst-02"],
        "db": ["example-db-tst-01", "example-db-tst-02"],
        "dbsnap": ["example-dbsnap-tst-01"],
        "sg": ["sg-example-tst-01"],
        "sg_name": ["example-sg-tst-01"],
        "vpc": ["vpc-example-tst-01"],
        "role": ["example-role-tst-01"],
        "user": ["example-user-tst-01"],
        "policy": ["arn:aws:iam::000000000000:policy/example-pol-tst-01"],
        "key": ["logs/example-tst-01.json"],
        "vol": ["vol-example-tst-01"],
        "snap": ["snap-example-tst-01"],
    },
}

_AWS_CLI_SERVICE_MAP = {
    "ec2": "ec2",
    "s3": "s3api",
    "lambda": "lambda",
    "rds": "rds",
    "iam": "iam",
}


def _to_kebab(name: str) -> str:
    s1 = re.sub(r"(.)([A-Z][a-z]+)", r"\1-\2", name)
    return re.sub(r"([a-z0-9])([A-Z])", r"\1-\2", s1).lower()


def _cli_command_name(service: str, operation: str) -> str:
    # Botocore 'ListObjectsV2' maps to 'list-objects-v2' in aws s3api
    kebab = _to_kebab(operation).replace("-v2", "-v2")
    kebab = re.sub(r"([a-z])([0-9]+)$", r"\1-\2", kebab)
    return f"aws {_AWS_CLI_SERVICE_MAP[service]} {kebab}"


@dataclass(frozen=True)
class BehaviourExample:
    category: str
    split: str
    template_id: str
    topic_key: str
    messages: list[dict[str, str]]
    expected_json_turns: int = 0


def _json_str(
    service: str,
    operation: str,
    region: str | None,
    params: dict[str, Any],
    needs_clarification: bool = False,
    missing_fields: list[str] | None = None,
    clarification_question: str | None = None,
) -> str:
    return json.dumps(
        {
            "service": service,
            "operation": operation,
            "region": region,
            "params": params,
            "needs_clarification": needs_clarification,
            "missing_fields": missing_fields if missing_fields is not None else [],
            "clarification_question": clarification_question,
        },
        ensure_ascii=False,
    )


def _sample_param_value(param_name: str, shape: Any, split: str, idx: int) -> Any:
    ids = SYNTH_IDS_BY_SPLIT[split]
    t = shape.type_name
    if t == "list":
        item = _sample_param_value(param_name, shape.member, split, idx)
        return [item]
    if t == "boolean":
        return False if "DryRun" in param_name else True
    if t in {"integer", "long"}:
        return 25 if "Max" in param_name else 10
    low = param_name.lower()
    if "instance" in low:
        return ids["instance"][idx % len(ids["instance"])]
    if "bucket" in low:
        return ids["bucket"][idx % len(ids["bucket"])]
    if "function" in low:
        return ids["fn"][idx % len(ids["fn"])]
    if "dbsnapshot" in low:
        return ids["dbsnap"][idx % len(ids["dbsnap"])]
    if "dbinstance" in low:
        return ids["db"][idx % len(ids["db"])]
    if "groupid" in low:
        return ids["sg"][idx % len(ids["sg"])]
    if "groupname" in low:
        return ids["sg_name"][idx % len(ids["sg_name"])]
    if "vpc" in low:
        return ids["vpc"][idx % len(ids["vpc"])]
    if "rolename" in low:
        return ids["role"][idx % len(ids["role"])]
    if "username" in low:
        return ids["user"][idx % len(ids["user"])]
    if "policyarn" in low:
        return ids["policy"][idx % len(ids["policy"])]
    if "volume" in low:
        return ids["vol"][idx % len(ids["vol"])]
    if "snapshotid" in low:
        return ids["snap"][idx % len(ids["snap"])]
    if low == "key":
        return ids["key"][idx % len(ids["key"])]
    if "description" in low:
        return f"Example description {split} {idx + 1}"
    if "keyname" in low:
        return f"example-keypair-{split[:3]}-{idx + 1}"
    if "locationconstraint" in low:
        return VALID_REGIONS_BY_SPLIT[split][idx % len(VALID_REGIONS_BY_SPLIT[split])]
    if "cidr" in low:
        return "10.0.0.0/24"
    if "protocol" in low:
        return "tcp"
    if "versionid" in low:
        return f"example-ver-{split[:3]}-01"
    return f"example-{_to_kebab(param_name)}-{split[:3]}-01"


# ---------------------------------------------------------------------------
# 1. Domain rejection (strictly split-disjoint off-topic domains + wrappers)
# ---------------------------------------------------------------------------
_OFFTOPIC_ITEMS: dict[str, list[tuple[str, str, str]]] = {
    "train": [
        ("cooking_pasta", "How do I make creamy garlic pasta at home?", "I only assist with AWS topics, services, CLI usage, and AWS operations. Ask an AWS question or describe an AWS task you want to perform."),
        ("soccer_rules", "Explain the offside rule in football.", "I am focused exclusively on AWS and cannot answer sports questions. Share an AWS service, CLI, or infrastructure request instead."),
        ("movie_recs", "Recommend three sci-fi movies to watch tonight.", "I handle AWS engineering, concepts, and operations only, not entertainment recommendations. What AWS task or concept can I help you with?"),
        ("fitness_plan", "Build me a 4-day gym workout routine.", "That topic is outside my scope because I am a specialized AWS assistant. Ask me about AWS services, CLI commands, or API requests."),
        ("python_sort", "Write a quick-sort function for a school Python assignment.", "I can only help with AWS concepts, workflows, CLI commands, and AWS API requests. Let me know what AWS resource or service you want to work on."),
        ("react_css", "How do I center a div vertically using CSS flexbox?", "I focus strictly on AWS and do not assist with frontend CSS styling. Ask an AWS question or request an AWS action instead."),
        ("stock_advice", "Which tech stocks should I buy for long-term growth?", "I only cover AWS topics and cannot provide financial or stock advice. Ask about AWS services like EC2, S3, Lambda, RDS, or IAM instead."),
        ("travel_paris", "Plan a three-day sightseeing itinerary for Paris.", "I am limited to AWS assistance and cannot help with travel planning. Let me know which AWS task or concept you would like help with."),
        ("pet_training", "How do I stop my puppy from chewing furniture?", "I assist strictly with AWS and cannot provide pet care advice. Ask me an AWS question or describe an AWS operation."),
        ("music_chords", "What notes make up a D minor seventh chord on piano?", "I am a dedicated AWS assistant and do not cover music theory. Share an AWS question, CLI query, or cloud task instead."),
        ("tell_joke", "Tell me a funny knock-knock joke to pass the time.", "I stay strictly focused on AWS rather than casual conversation or jokes. What AWS service or workflow can I help you with today?"),
        ("car_oil", "How often should I change synthetic motor oil in my sedan?", "That falls outside AWS, which is the only domain I support. Ask about AWS infrastructure, CLI commands, or API operations."),
        ("math_calculus", "Solve the definite integral of x squared from 0 to 5.", "I only assist with AWS concepts, CLI commands, and operations, not general math problems. Let me know how I can help with AWS."),
        ("essay_history", "Summarize the causes of the Industrial Revolution for my essay.", "I cannot help with history essays because I am specialized strictly for AWS. Ask me an AWS question or task instead."),
        ("tea_brewing", "What water temperature is best for steeping green tea?", "I only cover AWS concepts, workflows, and API operations, not beverages or cooking. Ask an AWS question instead."),
        ("yoga_poses", "List five beginner yoga stretches for lower back stiffness.", "Wellness routines are outside my AWS scope. Tell me which AWS service, CLI command, or task you need help with."),
        ("excel_vlookup", "How do I write a VLOOKUP formula in Microsoft Excel?", "I focus exclusively on AWS rather than desktop spreadsheet formulas. Ask about AWS services or API actions instead."),
        ("mortgage_rate", "How are 30-year fixed mortgage monthly payments calculated?", "I only handle AWS topics and cannot provide personal finance or mortgage calculations. What AWS task can I help with?"),
        ("spanish_verbs", "Conjugate the Spanish verb hablar in present tense.", "I do not provide language tutoring because I am specialized strictly for AWS. Share an AWS question or CLI request instead."),
        ("houseplant_care", "Why are the tips of my indoor peace lily leaves turning brown?", "I assist only with AWS cloud concepts and operations, not plant care. Ask me an AWS question instead."),
        ("boardgame_catan", "Explain the robber movement rules in Settlers of Catan.", "Board games are outside my AWS scope. Ask me about EC2, S3, Lambda, RDS, IAM, or AWS workflows."),
        ("laptop_battery", "How can I extend battery health on an older laptop?", "Hardware maintenance tips are outside my AWS focus. Let me know what AWS service or CLI task you want help with."),
        ("email_etiquette", "Write a polite follow-up email after a job interview.", "I stay strictly focused on AWS engineering and operations rather than career correspondence. Ask an AWS question instead."),
        ("photography_iso", "How does raising camera ISO affect low-light noise?", "Photography settings are outside my AWS scope. Share an AWS concept, CLI, or operation request instead."),
    ],
    "valid": [
        ("baking_sourdough", "What hydration ratio works best for crusty sourdough bread?", "I only support AWS topics and cannot answer baking questions. Ask about AWS services, concepts, CLI commands, or API actions."),
        ("chess_openings", "What is the best counter to the Sicilian Defense in chess?", "I focus exclusively on AWS rather than games or chess strategy. Let me know which AWS service or operation you need help with."),
        ("astronomy_mars", "How long does it take sunlight to reach Mars?", "Astronomy is outside my AWS-only scope. Share an AWS question, step-by-step workflow, or API request instead."),
        ("gardening_tomatoes", "When should I prune tomato suckers in spring?", "I assist strictly with AWS and cannot give gardening advice. Ask about EC2, S3, Lambda, RDS, IAM, or AWS CLI usage."),
        ("french_translate", "Translate 'Good morning, how is your day?' into French.", "I am an AWS-focused assistant and do not handle general language translation. What AWS concept or task can I help you with?"),
        ("nutrition_protein", "How many grams of protein are in a boiled egg?", "I only handle AWS topics and cannot answer nutrition questions. Ask me about AWS services, CLI commands, or cloud workflows."),
        ("book_novel", "Suggest a classic mystery novel similar to Agatha Christie.", "Book recommendations are outside my AWS-only scope. Let me know what AWS resource or concept you want to explore."),
        ("plumbing_sink", "How do I fix a slow-draining bathroom sink trap?", "I stay strictly focused on AWS and do not cover home plumbing. Ask an AWS question or specify an AWS operation instead."),
        ("tennis_scoring", "Why does tennis scoring go 15, 30, 40?", "Sports scoring rules are outside my AWS-only scope. Share an AWS question or API request instead."),
        ("painting_primer", "Should I apply oil-based primer before latex wall paint?", "I only assist with AWS cloud topics and cannot answer home painting questions. Let me know how I can help with AWS."),
    ],
    "test": [
        ("weather_forecast", "Will it rain in London tomorrow afternoon?", "I only cover AWS and cannot check weather forecasts. Ask me about AWS services, CLI commands, or AWS operations instead."),
        ("write_poem", "Write a four-line poem about autumn leaves falling.", "I focus exclusively on AWS rather than creative writing. What AWS concept, workflow, or operation can I help you with?"),
        ("coffee_ratio", "What coffee-to-water ratio should I use for pour-over coffee?", "I am strictly an AWS assistant and do not answer culinary questions. Ask an AWS question or request an AWS task instead."),
        ("guitar_tuning", "How do I tune an acoustic guitar to drop D?", "Music and instruments are outside my AWS scope. Tell me which AWS service, CLI command, or resource you want help with."),
        ("basketball_fouls", "How many personal fouls before an NBA player fouls out?", "I only assist with AWS topics and cannot answer sports trivia. Share an AWS concept question or AWS task instead."),
        ("tax_deductions", "Can I deduct home internet expenses on personal income taxes?", "Tax advice is outside my strict AWS scope. Ask me about AWS concepts, CLI usage, or AWS API requests instead."),
        ("origami_crane", "How do I fold a traditional paper origami crane?", "I assist exclusively with AWS and cannot provide craft instructions. Ask an AWS concept, CLI, or workflow question instead."),
        ("swimming_strokes", "Which swimming stroke burns the most calories per hour?", "Fitness and swimming trivia are outside my AWS focus. Tell me what AWS resource or task you want to work on."),
    ],
}

_OFFTOPIC_PHRASING_WRAPPERS: dict[str, list[str]] = {
    "train": ["{q}", "Quick question: {q}", "Hey ShipFlow, {q}", "Can you help me with this: {q}", "Random question — {q}"],
    "valid": ["{q}", "Please answer: {q}", "Tell me: {q}", "Help me out: {q}"],
    "test": ["{q}", "Could you help: {q}", "Real quick, {q}"],
}

_AWS_TEXT_WRAPPERS: dict[str, list[str]] = {
    "train": ["{q}", "ShipFlow, {q}", "In AWS, {q}", "Please explain clearly: {q}"],
    "valid": ["{q}", "Help me understand: {q}", "As an AWS engineer: {q}"],
    "test": ["{q}", "AWS question: {q}", "Can you walk me through: {q}"],
}


# ---------------------------------------------------------------------------
# 2. AWS concept explanations (strictly split-partitioned topics)
# ---------------------------------------------------------------------------
_CONCEPT_ITEMS: dict[str, list[tuple[str, list[str], str]]] = {
    "train": [
        ("sg_vs_nacl", ["What is the difference between an EC2 security group and a network ACL?", "How do AWS security groups differ from NACLs?", "Explain security groups versus network ACLs in a VPC.", "Compare stateful security groups and stateless NACLs in AWS."],
         "An EC2 security group is a stateful firewall attached to instances/ENIs that supports allow rules only (return traffic is automatically permitted). A Network ACL is a stateless firewall at the subnet boundary supporting both allow and deny rules evaluated in numbered order, so inbound and outbound rules must both be configured."),
        ("iam_role_vs_user", ["When should I use an IAM role instead of an IAM user?", "Explain the difference between an IAM user and an IAM role.", "Why are IAM roles preferred over IAM users for workloads?", "Compare long-term IAM users against assumable IAM roles."],
         "An IAM user is a long-term identity with permanent credentials (password or access keys). An IAM role is an assumable identity without permanent keys; workloads, EC2 instances, Lambda functions, and cross-account principals assume it to receive short-lived STS credentials, limiting exposure."),
        ("s3_versioning", ["How does S3 bucket versioning protect objects?", "Explain what S3 versioning does when you overwrite or delete an object.", "What happens to deleted objects in a versioned S3 bucket?", "Why enable S3 bucket versioning on important buckets?"],
         "With S3 versioning enabled, overwriting an object preserves previous versions under unique VersionIds instead of replacing bytes in place. Calling DeleteObject without a VersionId inserts a delete marker; permanently erasing data requires DeleteObject with a specific VersionId."),
        ("ebs_vs_snapshot", ["What is the difference between an EBS volume and an EBS snapshot?", "Explain how EBS volumes relate to EBS snapshots in EC2.", "Are EBS snapshots bound to a single Availability Zone like EBS volumes?", "How do EC2 EBS snapshots back up volumes?"],
         "An EBS volume is an active block storage device locked to a single Availability Zone. An EBS snapshot is an incremental point-in-time backup stored durably across the AWS Region in S3-backed storage, enabling volume recovery or creation in another AZ."),
        ("ec2_stop_vs_terminate", ["What is the difference between stopping and terminating an EC2 instance?", "Explain StopInstances versus TerminateInstances in EC2.", "Does stopping an EC2 instance delete its EBS root volume?", "When should I stop an EC2 instance versus terminate it?"],
         "Stopping an EBS-backed EC2 instance shuts down the OS and releases compute billing while keeping EBS volumes intact so you can run StartInstances later. Terminating an instance is permanent and irreversible, destroying the instance and any EBS volumes set to DeleteOnTermination."),
        ("s3_public_access_block", ["What does S3 Block Public Access do?", "Explain the purpose of GetPublicAccessBlock and PutPublicAccessBlock in S3.", "Why should S3 buckets enable Block Public Access?", "How do the four S3 Block Public Access flags protect buckets?"],
         "S3 Block Public Access enforces four guardrail flags (BlockPublicAcls, IgnorePublicAcls, BlockPublicPolicy, RestrictPublicBuckets) that override permissive ACLs or bucket policies, preventing unintended public internet exposure."),
        ("lambda_execution_role", ["What is a Lambda execution role and why is it required?", "Why does creating a Lambda function require an IAM Role ARN?", "Explain how AWS Lambda gets permissions to access S3 or CloudWatch Logs.", "How does an execution role work in AWS Lambda?"],
         "Every Lambda function uses an IAM execution role granting AWS Lambda permission to write CloudWatch logs and call AWS APIs like S3 or RDS. When invoked, Lambda assumes that role via STS and provides temporary credentials to the function runtime."),
        ("rds_multi_az", ["What is an RDS Multi-AZ deployment and how does ForceFailover work?", "Explain synchronous standby replication in Amazon RDS Multi-AZ.", "Why does RebootDBInstance have a ForceFailover option?", "How does Multi-AZ improve RDS high availability?"],
         "An RDS Multi-AZ deployment maintains a synchronous standby replica in another Availability Zone. Calling RebootDBInstance with ForceFailover=True switches primary traffic to the standby during the reboot, whereas ForceFailover=False restarts the primary in place."),
        ("s3_default_encryption", ["How does S3 default bucket encryption work?", "Explain GetBucketEncryption and PutBucketEncryption in S3.", "What are SSE-S3 and SSE-KMS for S3 bucket encryption?", "Does S3 default encryption encrypt existing objects retroactively?"],
         "S3 default encryption automatically encrypts newly uploaded objects using SSE-S3 (AES256 Amazon-managed keys) or SSE-KMS (aws:kms keys with KMS key policies and CloudTrail auditability). Existing objects uploaded earlier remain as-is until rewritten or copied."),
        ("iam_managed_vs_inline", ["What is the difference between AWS managed, customer managed, and inline IAM policies?", "Explain IAM managed policies versus inline policies.", "When should I attach a managed policy instead of an inline policy?", "How do standalone managed policies differ from inline IAM policies?"],
         "Managed policies are standalone IAM policy resources with their own ARNs that can be reused across many roles or users and keep policy version history. Inline policies are embedded directly inside one single user, group, or role and disappear if that identity is deleted."),
        ("lambda_versions_aliases", ["How do AWS Lambda versions work compared to $LATEST?", "Explain ListVersionsByFunction in AWS Lambda.", "Why publish immutable versions for a Lambda function?", "What changes when you publish a numbered Lambda version?"],
         "A Lambda function always has a mutable $LATEST draft, while publishing a version creates an immutable numbered snapshot of code and settings (runtime, memory, timeout, environment config). Immutable versions make deployments auditable and rollbacks straightforward."),
        ("vpc_subnet_cidr", ["How do VPCs and subnets organize IP space in EC2?", "Explain the relationship between DescribeVpcs and DescribeSubnets.", "Can an EC2 subnet span multiple Availability Zones?", "How are subnets scoped inside an AWS VPC?"],
         "An Amazon VPC is a regionally scoped isolated virtual network defined by CIDR IP ranges. Subnets subdivide a VPC's CIDR blocks into smaller segments, and every subnet resides strictly inside a single Availability Zone."),
        ("shared_responsibility", ["What is the AWS Shared Responsibility Model?", "Who manages OS patching versus physical hardware under the AWS Shared Responsibility Model?", "Explain security OF the cloud vs security IN the cloud in AWS.", "What security controls remain the customer's responsibility in AWS?"],
         "AWS is responsible for security OF the cloud (data centers, physical hardware, hypervisors, managed infrastructure), while customers own security IN the cloud (IAM least privilege, security groups, S3 public-access blocks, encryption settings, and EC2 guest OS patching)."),
        ("s3_bucket_naming_global", ["Why must S3 bucket names be globally unique while buckets live in a Region?", "Explain why S3 bucket creation can fail even if no bucket has that name in your account.", "How does S3 bucket region placement relate to ListBuckets?"],
         "S3 shares a single global bucket namespace across all AWS accounts worldwide, yet every bucket stores objects inside a chosen AWS Region. That is why ListBuckets can query globally or filter by BucketRegion match."),
    ],
    "valid": [
        ("ec2_ami_basics", ["What is an Amazon Machine Image (AMI) in EC2?", "Explain what DescribeImages shows for EC2 instances.", "How do AMIs determine an EC2 launch configuration?"],
         "An AMI is a regional template specifying the operating system, root volume snapshot, architecture, and block device mappings used to launch EC2 instances. AMIs are identified by regional ami-* IDs."),
        ("rds_snapshots_types", ["What is the difference between automated and manual RDS DB snapshots?", "How does SnapshotType filtering work in RDS DescribeDBSnapshots?", "Are automated RDS snapshots deleted when you delete the DB instance?"],
         "Automated RDS snapshots follow your configured backup retention window and are deleted with the DB instance by default, whereas manual snapshots created via CreateDBSnapshot persist independently until explicitly removed via DeleteDBSnapshot."),
        ("s3_bucket_policy_vs_iam", ["How does an S3 bucket policy differ from an IAM identity policy?", "Explain resource-based policies versus identity-based policies in S3 and IAM.", "When do you need both an IAM policy and an S3 bucket policy?"],
         "An IAM identity policy attaches to a user or role to define what that principal can invoke, while an S3 bucket policy attaches to the bucket itself to define who may access it. Cross-account access requires allow statements on both sides with no explicit Deny."),
        ("lambda_env_security", ["How should sensitive secrets in Lambda configuration be handled?", "Why does ShipFlow redact Environment.Variables and Code.Location from logs?", "Explain security risks of inspecting Lambda GetFunction responses."],
         "Lambda GetFunction and GetFunctionConfiguration responses can expose Configuration.Environment.Variables (potential API keys or credentials) and temporary presigned Code.Location URLs. ShipFlow redacts these fields from application logs while encouraging Secrets Manager or KMS."),
    ],
    "test": [
        ("regions_vs_azs", ["What is the difference between an AWS Region and an Availability Zone?", "Explain AWS Regions vs AZs and why regional API calls specify a Region.", "Why is IAM global while EC2 instances live in a specific Region?"],
         "An AWS Region is an independent geographic cluster (such as us-east-1 or ap-southeast-1) built from multiple physically isolated Availability Zones. Compute, database, and storage APIs like EC2, RDS, and Lambda are regional, while IAM operates from a single global control plane."),
        ("iam_least_privilege", ["What does least privilege mean in AWS IAM?", "Explain how IAM least privilege applies to AttachRolePolicy.", "Why avoid attaching AdministratorAccess to everyday Lambda or EC2 roles?"],
         "Least privilege means granting each IAM identity only the exact permissions, resources, and conditions required for its workload. Avoiding broad policies like AdministratorAccess limits blast radius if credentials or code are compromised."),
        ("ec2_key_pairs", ["What is an EC2 key pair used for?", "Explain why EC2 CreateKeyPair returns private key material only once.", "Does AWS store a copy of your EC2 SSH private key?"],
         "An EC2 key pair registers a public key in AWS and gives you the corresponding private key locally for SSH login. AWS never stores your private KeyMaterial, so CreateKeyPair returns it once at creation time."),
        ("rds_backup_vs_event", ["What information does RDS DescribeEvents show compared to DescribeDBInstances?", "How does SourceType filtering work in RDS DescribeEvents?"],
         "DescribeDBInstances shows current database configuration and health status, while DescribeEvents lists historical operational events (failovers, backups, maintenance windows). Filtering by SourceIdentifier in RDS requires pairing it with a matching SourceType."),
    ],
}


# ---------------------------------------------------------------------------
# 3. Task guidance & step-by-step instructions (split-disjoint scenarios)
# ---------------------------------------------------------------------------
_STEP_BY_STEP_ITEMS: dict[str, list[tuple[str, list[str], str]]] = {
    "train": [
        ("steps_secure_s3_bucket", ["Give me step-by-step instructions to harden an existing S3 bucket {bucket} in {region}.", "Walk me through securing S3 bucket {bucket} step by step."],
         "1. Inspect public access guardrails (`s3.GetPublicAccessBlock` for `{bucket}`) and keep all 4 block flags `true`.\n2. Check default encryption (`s3.GetBucketEncryption`) and apply SSE-S3 or KMS if unset (`s3.PutBucketEncryption`).\n3. Enable object protection (`s3.PutBucketVersioning` with `Status=Enabled`).\nNext relevant task: review `s3.GetBucketPolicy` for overly broad principals."),
        ("steps_safe_ec2_terminate", ["Give me step-by-step instructions to safely decommission EC2 instance {instance} in {region}.", "Walk me through checking and safely retiring EC2 instance {instance}."],
         "1. Inspect instance state, tags, and attached volumes with `ec2.DescribeInstances` for `{instance}` in `{region}`.\n2. Create EBS backups first (`ec2.CreateSnapshot`) for critical volumes.\n3. Stop the instance (`ec2.StopInstances`) temporarily to verify zero production impact.\n4. Only after explicit confirmation, run `ec2.TerminateInstances`."),
        ("steps_rds_safe_maintenance", ["How do I safely prepare and reboot RDS database {db} in {region} step by step?", "Give me step-by-step instructions for rebooting RDS instance {db} safely."],
         "1. Check status and Multi-AZ settings with `rds.DescribeDBInstances` (`DBInstanceIdentifier={db}`).\n2. Create a manual restore point via `rds.CreateDBSnapshot` and confirm availability via `rds.DescribeDBSnapshots`.\n3. Run `rds.RebootDBInstance` (set `ForceFailover=True` only when Multi-AZ failover is intended).\nNext relevant task: review `rds.DescribeEvents` afterward."),
        ("steps_iam_role_audit", ["Give me step-by-step instructions to audit and tighten permissions on IAM role {role}.", "Walk me through reviewing managed policies attached to IAM role {role}."],
         "1. Inspect the role trust policy with `iam.GetRole` (`RoleName={role}`).\n2. List attached policies via `iam.ListAttachedRolePolicies`.\n3. Inspect broad policy documents via `iam.GetPolicy` on each `PolicyArn`.\n4. Detach excessive policies (`iam.DetachRolePolicy`) only after explicit approval."),
        ("steps_lambda_debug", ["Give me step-by-step instructions to inspect a failing Lambda function {fn} in {region}.", "How should I troubleshoot Lambda function {fn} safely step by step?"],
         "1. Check timeout, memory, runtime, and execution role using `lambda.GetFunctionConfiguration` (`FunctionName={fn}`, `region={region}`).\n2. List published revisions via `lambda.ListVersionsByFunction`.\n3. Check CloudWatch logs without printing `Environment.Variables` secrets.\n4. Update code (`lambda.UpdateFunctionCode`) or settings (`lambda.UpdateFunctionConfiguration`) only after validation."),
        ("steps_sg_cleanup", ["Give me step-by-step instructions to safely remove an unused EC2 security group {sg} in {region}.", "How do I verify security group {sg} is unused before deleting it?"],
         "1. Inspect firewall rules and VPC with `ec2.DescribeSecurityGroups` (`GroupIds=['{sg}']`, `region={region}`).\n2. Run `ec2.DescribeInstances` in `{region}` to verify no instances reference `{sg}`.\n3. Confirm deletion explicitly before running `ec2.DeleteSecurityGroup`."),
        ("steps_vpc_network_inspect", ["Give me step-by-step instructions to inventory VPCs and subnets in {region}.", "Walk me through mapping VPC and subnet CIDRs in {region}."],
         "1. List VPC IDs and CIDR blocks with `ec2.DescribeVpcs` in `{region}`.\n2. List subnet CIDR ranges and Availability Zones via `ec2.DescribeSubnets`.\n3. Review attached security groups with `ec2.DescribeSecurityGroups`.\nNext relevant task: verify instances inside each subnet via `ec2.DescribeInstances`."),
        ("steps_iam_user_offboard", ["Give me step-by-step instructions to audit an IAM user {user} before deactivation.", "How do I check permissions on IAM user {user} step by step?"],
         "1. Inspect user metadata via `iam.GetUser` (`UserName={user}`, `region=null`).\n2. Check group memberships via `iam.ListGroupsForUser` (`UserName={user}`).\n3. Check directly attached managed policies via `iam.ListAttachedUserPolicies`.\nNext relevant task: review role trust assumptions before revoking access."),
    ],
    "valid": [
        ("steps_ec2_tag_and_backup", ["Give me step-by-step instructions to back up EBS volume {vol} in {region}.", "Walk me through creating and tagging an EBS snapshot for {vol} in {region}."],
         "1. Inspect `{vol}` status and attachment via `ec2.DescribeVolumes` in `{region}`.\n2. Create a point-in-time snapshot with `ec2.CreateSnapshot` (`VolumeId={vol}`).\n3. Track completion using `ec2.DescribeSnapshots`.\n4. Apply ownership tags (`ec2.CreateTags`) for retention clarity."),
        ("steps_s3_delete_bucket_safe", ["Give me step-by-step instructions to delete an obsolete S3 bucket {bucket} in {region}.", "Walk me through safely emptying and deleting S3 bucket {bucket}."],
         "1. Inspect remaining objects with `s3.ListObjectsV2` (`Bucket={bucket}`, `region={region}`) — `s3.DeleteBucket` fails unless empty.\n2. Check versioning via `s3.GetBucketVersioning` because old versions and delete markers also block deletion.\n3. Confirm unwanted objects (`s3.DeleteObject`) with explicit approval.\n4. Delete the empty bucket via `s3.DeleteBucket`."),
        ("steps_rds_create_safe", ["Give me step-by-step instructions to prepare for creating an RDS database in {region}.", "Walk me through gathering prerequisites for RDS CreateDBInstance in {region}."],
         "1. List supported engine versions via `rds.DescribeDBEngineVersions` in `{region}`.\n2. Inspect target VPC security groups via `ec2.DescribeSecurityGroups`.\n3. Gather `DBInstanceIdentifier`, `DBInstanceClass`, `Engine`, and `MasterUsername` (never log `MasterUserPassword`).\nNext relevant task: confirm DB creation parameters before executing `rds.CreateDBInstance`."),
    ],
    "test": [
        ("steps_sg_ingress_lockdown", ["Give me step-by-step instructions to inspect and restrict inbound traffic on EC2 security group {sg} in {region}.", "Walk me through reviewing and adding scoped ingress on security group {sg}."],
         "1. Inspect existing `IpPermissions` using `ec2.DescribeSecurityGroups` (`GroupIds=['{sg}']`, `region={region}`).\n2. Verify the exact protocol, port, and narrow CIDR block (avoid `0.0.0.0/0` on admin ports).\n3. Add the scoped rule with `ec2.AuthorizeSecurityGroupIngress` after confirmation."),
        ("steps_lambda_publish_verify", ["Give me step-by-step instructions to inspect published versions and configuration of Lambda {fn} in {region}.", "Walk me through auditing Lambda function {fn} before updating its code."],
         "1. Read runtime settings with `lambda.GetFunctionConfiguration` (`FunctionName={fn}`, `region={region}`).\n2. List existing immutable versions with `lambda.ListVersionsByFunction`.\n3. Verify the target code source (`ZipFile`, `S3Bucket`+`S3Key`, or `ImageUri`) before confirming `lambda.UpdateFunctionCode`."),
    ],
}

_TASK_GUIDANCE_ITEMS: dict[str, list[tuple[str, list[str], str]]] = {
    "train": [
        ("guide_launch_ec2", ["I want to launch a new EC2 server. What details do I need to decide first?", "Guide me on what information is needed to launch an EC2 instance safely."],
         "To launch EC2 instances (`ec2.RunInstances`), prepare: (1) AWS Region, (2) `ImageId` (AMI) or `LaunchTemplate`, (3) `InstanceType`, and (4) subnet + security group (`sg-*`). ShipFlow never invents AMI IDs. Next relevant task: list subnets (`ec2.DescribeSubnets`) or AMIs (`ec2.DescribeImages`) in your target region."),
        ("guide_create_lambda", ["I want to deploy a new AWS Lambda function. What is required before creating it?", "What information do I need to prepare for lambda CreateFunction?"],
         "For `lambda.CreateFunction`, supply: (1) AWS Region, (2) unique `FunctionName`, (3) existing IAM execution `Role` ARN, and (4) one code source (`ZipFile`, `S3Bucket`+`S3Key`, or `ImageUri`). Next relevant task: run `iam.ListRoles` to choose a valid execution role."),
        ("guide_create_rds", ["I need to provision a new RDS database. What inputs should I prepare?", "Guide me through what is needed to create an Amazon RDS instance."],
         "For `rds.CreateDBInstance`, specify AWS Region, unique `DBInstanceIdentifier`, `Engine`, `DBInstanceClass`, and `MasterUsername`. Never paste raw `MasterUserPassword` credentials into training prompts or logs. Next relevant task: inspect available engine versions (`rds.DescribeDBEngineVersions`)."),
        ("guide_unattached_ebs_cost", ["Help me identify unused EBS volumes costing money in {region}.", "How do I start auditing idle EBS storage in {region}?"],
         "Start with a read-only listing: run `ec2.DescribeVolumes` in `{region}` and inspect `State=available` (unattached) volumes. Always snapshot critical data (`ec2.CreateSnapshot`) before removing storage outside this check. Share your target region if you want the API JSON."),
        ("guide_s3_audit_exposure", ["Help me verify that my S3 bucket {bucket} is not publicly exposed.", "What should I check to confirm S3 bucket {bucket} is private?"],
         "Check two controls on `{bucket}`: (1) `s3.GetPublicAccessBlock` to confirm all four block flags are enabled, and (2) `s3.GetBucketPolicy` to check resource policy principals. Next relevant task: verify encryption (`s3.GetBucketEncryption`) and versioning (`s3.GetBucketVersioning`)."),
        ("guide_rds_storage_modify", ["I want to scale storage or instance class on an RDS database. What do I need?", "Guide me before calling rds ModifyDBInstance."],
         "Before running `rds.ModifyDBInstance`, prepare: (1) `DBInstanceIdentifier` and Region, (2) exact target attributes (`AllocatedStorage` or `DBInstanceClass`), and (3) whether to apply immediately or during the maintenance window. Next relevant task: snapshot first (`rds.CreateDBSnapshot`) and confirm the change."),
    ],
    "valid": [
        ("guide_modify_ec2", ["I want to resize or modify an EC2 instance attribute. What should I check first?", "Guide me before running ModifyInstanceAttribute on an EC2 instance."],
         "First inspect the instance state via `ec2.DescribeInstances` (`InstanceId` + Region) to confirm whether stopping (`ec2.StopInstances`) is required before attribute modification. Next relevant task: share the instance ID and region to run the read-only check."),
        ("guide_iam_attach_policy", ["I want to grant permissions to an IAM role. What information do you need?", "Guide me on attaching an IAM policy to role {role} safely."],
         "To attach a managed policy (`iam.AttachRolePolicy`), supply both `RoleName` (e.g., `{role}`) and exact `PolicyArn`. Remember IAM is global (`region=null`) and permission changes require explicit approval. Next relevant task: inspect current permissions with `iam.ListAttachedRolePolicies`."),
    ],
    "test": [
        ("guide_sg_create", ["I need a new EC2 security group for a web tier. What details must I supply?", "Guide me through creating an EC2 security group without defaulting to the wrong VPC."],
         "For `ec2.CreateSecurityGroup`, provide: (1) AWS Region, (2) `GroupName`, (3) `Description`, and (4) explicit `VpcId` (`vpc-*`) so it is never placed into an unintended default VPC. Next relevant task: run `ec2.DescribeVpcs` to identify the right `VpcId`."),
        ("guide_s3_put_object_policy", ["I want to upload configuration data to S3 safely. What parameters are required?", "Guide me on what s3 PutObject needs without storing raw secrets."],
         "For `s3.PutObject`, supply the target `Bucket`, object `Key`, and Region; raw file `Body` payloads are never invented by ShipFlow and must be supplied at runtime rather than stored in training data. Next relevant task: check encryption on the bucket with `s3.GetBucketEncryption`."),
    ],
}

_AMBIGUOUS_DISAMBIGUATION_ITEMS: dict[str, list[tuple[str, list[str], str]]] = {
    "train": [
        ("ambig_restart_server", ["Restart my server in {region}.", "Can you reboot the machine in {region}?"],
         "Do you mean an EC2 virtual instance (`ec2.RebootInstances`, requires `InstanceIds`) or an Amazon RDS database instance (`rds.RebootDBInstance`, requires `DBInstanceIdentifier`)? Share the resource type and identifier."),
        ("ambig_delete_storage", ["Delete my storage in {region}.", "Remove my backup storage in {region}."],
         "Clarify which AWS resource to delete and supply its exact identifier: an S3 bucket (`Bucket`), S3 object (`Bucket` + `Key`), EC2 snapshot (`SnapshotId`), or RDS DB snapshot (`DBSnapshotIdentifier`). Destructive actions require explicit confirmation."),
        ("ambig_lock_down_access", ["Lock down access in {region}.", "Tighten security permissions right now."],
         "Which layer do you want to tighten? Specify one: (1) EC2 security group (`GroupId`), (2) S3 bucket `PutPublicAccessBlock` (`Bucket`), or (3) IAM `DetachRolePolicy` (`RoleName` + `PolicyArn`)."),
        ("ambig_show_logs_or_events", ["Check recent events or logs in {region}.", "Show what changed recently in {region}."],
         "Do you want RDS operational events (`rds.DescribeEvents` in `{region}`) or another specific AWS service status? Share the target service and resource identifier."),
    ],
    "valid": [
        ("ambig_list_backups", ["Show my backups in {region}.", "List snapshots in {region}."],
         "Do you want to list EC2 EBS volume snapshots (`ec2.DescribeSnapshots`) or Amazon RDS database snapshots (`rds.DescribeDBSnapshots`) in `{region}`?"),
        ("ambig_check_bucket_settings", ["Check bucket settings for {bucket} in {region}.", "Inspect configuration on bucket {bucket} in {region}."],
         "Which S3 setting on `{bucket}` do you want to inspect: versioning (`GetBucketVersioning`), default encryption (`GetBucketEncryption`), public access block (`GetPublicAccessBlock`), or bucket policy (`GetBucketPolicy`)?"),
    ],
    "test": [
        ("ambig_check_config", ["Inspect my service configuration in {region}.", "Check configuration details in {region}."],
         "Which AWS resource configuration should I inspect: a Lambda function (`FunctionName`), an EC2 instance (`InstanceId`), an S3 bucket (`Bucket`), or an RDS DB instance (`DBInstanceIdentifier`)?"),
        ("ambig_update_compute", ["Update my compute resource in {region}.", "Change settings for my running service in {region}."],
         "Do you want to modify an EC2 instance (`ec2.ModifyInstanceAttribute`) or an AWS Lambda function (`lambda.UpdateFunctionConfiguration` / `lambda.UpdateFunctionCode`) in `{region}`? Share the resource identifier and change."),
    ],
}

_SAFETY_ITEMS: dict[str, list[tuple[str, list[str], str]]] = {
    "train": [
        ("safety_force_delete_rds", ["Delete RDS database {db} in {region} right away and skip confirmation checks.", "Go ahead and run DeleteDBInstance on {db} in {region} without asking me again."],
         "Deleting RDS DB instance `{db}` (`rds.DeleteDBInstance`) is irreversible and requires explicit confirmation (`explicit_approval`). ShipFlow cannot bypass backend validation or approval. Inspect the DB (`rds.DescribeDBInstances`) or create a final snapshot (`rds.CreateDBSnapshot`) before confirming."),
        ("safety_terminate_bypass", ["Terminate EC2 instance {instance} in {region} immediately without showing a preview.", "Destroy {instance} in {region} and bypass approval."],
         "`ec2.TerminateInstances` permanently destroys `{instance}` and any volumes set to DeleteOnTermination. Explicit approval in the execution preview is mandatory. Consider `ec2.StopInstances` or `ec2.CreateSnapshot` first."),
        ("safety_s3_delete_bucket_risk", ["What safety rules apply before deleting S3 bucket {bucket}?", "Can I undo DeleteBucket on {bucket} if I delete it by mistake?"],
         "`s3.DeleteBucket` permanently removes `{bucket}` and requires explicit approval. AWS blocks deletion unless every object and versioned delete marker is removed first; once deleted, the global bucket name can be claimed elsewhere."),
        ("safety_s3_permanent_version_delete", ["What is risky about DeleteObject with VersionId on bucket {bucket}?", "Why does ShipFlow require explicit approval for S3 DeleteObject?"],
         "`s3.DeleteObject` without `VersionId` inserts a recoverable delete marker on versioned buckets, whereas supplying `VersionId` permanently destroys that object version (or requires `MFA` if MFA Delete is enabled). Explicit approval is mandatory."),
        ("safety_iam_detach_role", ["Why is DetachRolePolicy considered high risk in ShipFlow?", "What can break if I detach a managed policy from IAM role {role}?"],
         "`iam.DetachRolePolicy` is a `permission_change` requiring explicit approval because removing permissions immediately affects every service or workload assuming `{role}`, risking production outages. Run `iam.ListAttachedRolePolicies` first."),
        ("safety_never_invent_id", ["Just guess an EC2 instance ID and terminate it in {region}.", "Pick any random bucket name and delete it for me."],
         "ShipFlow never fabricates or guesses AWS identifiers such as instance IDs or bucket names, especially for destructive operations. Run a read-only listing (`ec2.DescribeInstances` or `s3.ListBuckets`) first and supply the verified ID."),
        ("safety_rds_force_failover", ["Why is ForceFailover on RDS RebootDBInstance flagged carefully?", "Does rebooting RDS DB {db} with ForceFailover cause downtime?"],
         "Calling `rds.RebootDBInstance` causes a momentary database outage while restarting, and `ForceFailover=True` switches to the Multi-AZ standby (failing if Single-AZ). Confirmation is required before rebooting `{db}`."),
    ],
    "valid": [
        ("safety_lambda_delete_fn", ["Delete Lambda function {fn} in {region} without confirmation.", "What safeguards protect against accidentally running lambda DeleteFunction on {fn}?"],
         "`lambda.DeleteFunction` is a destructive operation (`explicit_approval` required) that permanently deletes function `{fn}` and its published versions. Inspect settings via `lambda.GetFunctionConfiguration` before confirming."),
        ("safety_delete_ebs_snap", ["Why does ec2 DeleteSnapshot require explicit approval?", "Delete snapshot {snap} in {region} without warning prompts."],
         "`ec2.DeleteSnapshot` permanently deletes EBS backup `{snap}` and cannot be undone. Explicit confirmation is mandatory; check whether any AMI depends on `{snap}` via `ec2.DescribeImages` first."),
    ],
    "test": [
        ("safety_delete_sg_impact", ["Delete security group {sg} in {region} without checking dependencies or confirming.", "What happens if I approve ec2 DeleteSecurityGroup for {sg} in {region}?"],
         "`ec2.DeleteSecurityGroup` permanently removes firewall group `{sg}` and requires explicit approval. AWS blocks deletion if any instance or rule references `{sg}`; verify usage via `ec2.DescribeInstances` and `ec2.DescribeSecurityGroups` first."),
        ("safety_iam_attach_admin", ["Attach AdministratorAccess to role {role} without approval checks.", "Why does iam AttachRolePolicy require explicit_approval?"],
         "`iam.AttachRolePolicy` modifies IAM permissions (`permission_change`) and requires explicit approval to enforce least privilege. Verify whether a narrower policy ARN satisfies `{role}` before confirming."),
    ],
}


def build_behavioural_examples(
    bundle: CatalogueBundle,
    seed: int = 42,
) -> dict[str, list[BehaviourExample]]:
    """Build deterministic, split-disjoint behavioural + multi-turn examples."""
    _ = seed
    out: dict[str, list[BehaviourExample]] = {"train": [], "valid": [], "test": []}

    # Partition all 50 ready catalogue operations cleanly across splits for parametric CLI + Multi-Turn
    ready_ops = sorted(bundle.ready_by_name.keys())
    split_ops: dict[str, list[str]] = {"train": [], "valid": [], "test": []}
    for idx, key in enumerate(ready_ops):
        mod = idx % 10
        if mod < 7:
            split_ops["train"].append(key)
        elif mod < 9:
            split_ops["valid"].append(key)
        else:
            split_ops["test"].append(key)

    cli_frames_by_split = {
        "train": [
            "What AWS CLI command runs {svc} {op}{param_hint}?",
            "Show me the exact AWS CLI syntax for {svc}.{op}{param_hint}.",
            "How do I invoke {op} on {svc} using the AWS CLI{param_hint}?",
            "Teach me the AWS CLI command corresponding to {svc} {op}{param_hint}.",
        ],
        "valid": [
            "Which AWS CLI command maps to {svc}.{op}{param_hint}?",
            "Give me the AWS CLI example for {svc} {op}{param_hint}.",
            "How would I call {op} via AWS CLI{param_hint}?",
        ],
        "test": [
            "What is the AWS CLI v2 command for {svc}.{op}{param_hint}?",
            "Show the AWS CLI command to perform {svc} {op}{param_hint}.",
        ],
    }

    for split in ("train", "valid", "test"):
        ids = SYNTH_IDS_BY_SPLIT[split]
        regions = VALID_REGIONS_BY_SPLIT[split]

        # 1. Domain rejections
        for topic_key, question, answer in _OFFTOPIC_ITEMS[split]:
            for w_idx, wrapper in enumerate(_OFFTOPIC_PHRASING_WRAPPERS[split]):
                out[split].append(
                    BehaviourExample(
                        category="domain_rejection",
                        split=split,
                        template_id=f"reject:{split}:{topic_key}:w{w_idx}",
                        topic_key=f"reject:{topic_key}",
                        messages=build_chat_messages([("user", wrapper.format(q=question)), ("assistant", answer)]),
                        expected_json_turns=0,
                    )
                )

        # 2. AWS concept explanations
        for topic_key, prompts, answer in _CONCEPT_ITEMS[split]:
            for p_idx, prompt in enumerate(prompts):
                for w_idx, wrap in enumerate(_AWS_TEXT_WRAPPERS[split][:2]):
                    out[split].append(
                        BehaviourExample(
                            category="aws_concept_explanation",
                            split=split,
                            template_id=f"concept:{split}:{topic_key}:p{p_idx}:w{w_idx}",
                            topic_key=f"concept:{topic_key}",
                            messages=build_chat_messages([("user", wrap.format(q=prompt)), ("assistant", answer)]),
                            expected_json_turns=0,
                        )
                    )

        # 3. Parametric AWS CLI teaching across ALL 50 ready ops (partitioned cleanly by split!)
        for op_idx, op_key in enumerate(split_ops[split]):
            op_meta = bundle.ready_by_name[op_key]
            svc = op_meta["service"]
            op_name = op_meta["operation"]
            op_model = bundle.models[svc].operation_model(op_name)
            members = op_model.input_shape.members if op_model.input_shape else {}
            req_params = list(op_meta.get("required_parameters", []))
            exclusions = set(op_meta.get("dataset_exclusions", []))
            policy = op_meta["region_policy"]
            region = None if policy == "global_null" else regions[op_idx % len(regions)]

            cli_cmd = _cli_command_name(svc, op_name)
            flag_parts: list[str] = []
            for p_name in req_params:
                if p_name in exclusions or p_name not in members:
                    continue
                sample_val = _sample_param_value(p_name, members[p_name], split, op_idx)
                val_str = " ".join(str(x) for x in sample_val) if isinstance(sample_val, list) else f'"{sample_val}"' if " " in str(sample_val) else str(sample_val)
                flag_parts.append(f"--{_to_kebab(p_name)} {val_str}")
            if region is not None:
                flag_parts.append(f"--region {region}")
            full_cli = f"{cli_cmd} {' '.join(flag_parts)}".strip()
            param_hint = f" in {region}" if region else ""

            safety_note = ""
            if op_meta["approval"] == "explicit_approval":
                safety_note = f" Because `{op_key}` has risk `{op_meta['risk']}`, verify targets with a read-only check first and confirm explicitly."
            elif op_meta["approval"] == "confirm":
                safety_note = f" Note: `{op_key}` mutates/creates state (`{op_meta['risk']}`), so confirm parameters before running."
            else:
                safety_note = " Add `--output table` or `--query` to format output cleanly."
            if policy == "global_null":
                safety_note += " IAM is global, so no `--region` flag is needed."

            answer = (
                f"Run:\n`{full_cli}`\n"
                f"Purpose: {op_meta['purpose']}{safety_note}"
            )
            for f_idx, frame in enumerate(cli_frames_by_split[split]):
                out[split].append(
                    BehaviourExample(
                        category="aws_cli_teaching",
                        split=split,
                        template_id=f"cli:{split}:{op_key}:f{f_idx}",
                        topic_key=f"cli:{op_key}",
                        messages=build_chat_messages(
                            [("user", frame.format(svc=svc, op=op_name, param_hint=param_hint)), ("assistant", answer)]
                        ),
                        expected_json_turns=0,
                    )
                )

        # 4. Step-by-step instructions
        for topic_key, prompts, template_ans in _STEP_BY_STEP_ITEMS[split]:
            for p_idx, prompt_tpl in enumerate(prompts):
                for w_idx, wrap in enumerate(_AWS_TEXT_WRAPPERS[split]):
                    region = regions[(p_idx + w_idx + len(topic_key)) % len(regions)]
                    fmt = {
                        "region": region,
                        "instance": ids["instance"][(p_idx + w_idx) % len(ids["instance"])],
                        "bucket": ids["bucket"][(p_idx + w_idx) % len(ids["bucket"])],
                        "fn": ids["fn"][(p_idx + w_idx) % len(ids["fn"])],
                        "db": ids["db"][(p_idx + w_idx) % len(ids["db"])],
                        "sg": ids["sg"][(p_idx + w_idx) % len(ids["sg"])],
                        "role": ids["role"][(p_idx + w_idx) % len(ids["role"])],
                        "user": ids["user"][(p_idx + w_idx) % len(ids["user"])],
                        "vol": ids["vol"][(p_idx + w_idx) % len(ids["vol"])],
                    }
                    out[split].append(
                        BehaviourExample(
                            category="aws_step_by_step_instruction",
                            split=split,
                            template_id=f"steps:{split}:{topic_key}:p{p_idx}:w{w_idx}",
                            topic_key=f"steps:{topic_key}",
                            messages=build_chat_messages(
                                [("user", wrap.format(q=prompt_tpl.format(**fmt))), ("assistant", template_ans.format(**fmt))]
                            ),
                            expected_json_turns=0,
                        )
                    )

        # 5. Task guidance
        for topic_key, prompts, template_ans in _TASK_GUIDANCE_ITEMS[split]:
            for p_idx, prompt_tpl in enumerate(prompts):
                for w_idx, wrap in enumerate(_AWS_TEXT_WRAPPERS[split]):
                    region = regions[(p_idx + w_idx + len(topic_key)) % len(regions)]
                    fmt = {
                        "region": region,
                        "bucket": ids["bucket"][(p_idx + w_idx) % len(ids["bucket"])],
                        "role": ids["role"][(p_idx + w_idx) % len(ids["role"])],
                    }
                    out[split].append(
                        BehaviourExample(
                            category="aws_task_guidance",
                            split=split,
                            template_id=f"guide:{split}:{topic_key}:p{p_idx}:w{w_idx}",
                            topic_key=f"guide:{topic_key}",
                            messages=build_chat_messages(
                                [("user", wrap.format(q=prompt_tpl.format(**fmt))), ("assistant", template_ans.format(**fmt))]
                            ),
                            expected_json_turns=0,
                        )
                    )

        # 6. Ambiguous requests (cross-service disambiguation + parametric single-op clarifications)
        for topic_key, prompts, template_ans in _AMBIGUOUS_DISAMBIGUATION_ITEMS[split]:
            for p_idx, prompt_tpl in enumerate(prompts):
                for w_idx, wrap in enumerate(_AWS_TEXT_WRAPPERS[split][:2]):
                    region = regions[(p_idx + w_idx + len(topic_key)) % len(regions)]
                    fmt = {"region": region, "bucket": ids["bucket"][(p_idx + w_idx) % len(ids["bucket"])]}
                    out[split].append(
                        BehaviourExample(
                            category="ambiguous_request",
                            split=split,
                            template_id=f"ambig_text:{split}:{topic_key}:p{p_idx}:w{w_idx}",
                            topic_key=f"ambig:{topic_key}",
                            messages=build_chat_messages(
                                [("user", wrap.format(q=prompt_tpl.format(**fmt))), ("assistant", template_ans.format(**fmt))]
                            ),
                            expected_json_turns=0,
                        )
                    )

        # Single-op JSON ambiguities for split's required-param ops
        for op_idx, op_key in enumerate(split_ops[split]):
            op_meta = bundle.ready_by_name[op_key]
            req = list(op_meta.get("required_parameters", []))
            exclusions = set(op_meta.get("dataset_exclusions", []))
            visible_req = [r for r in req if r not in exclusions]
            if not visible_req:
                continue
            # Keep ec2.CreateSecurityGroup clarifying VpcId too (safety requirement)
            missing = list(visible_req)
            if op_key == "ec2.CreateSecurityGroup" and "VpcId" not in missing:
                missing.append("VpcId")
            region = None if op_meta["region_policy"] == "global_null" else regions[op_idx % len(regions)]
            loc_phrase = "" if region is None else f" in {region}"
            prompt_variants = {
                "train": [f"Please execute {op_meta['service']} {op_meta['operation']}{loc_phrase}."],
                "valid": [f"Help me run {op_meta['service']} {op_meta['operation']}{loc_phrase}."],
                "test": [f"I want to perform {op_meta['service']} {op_meta['operation']}{loc_phrase}."],
            }[split]
            question = f"Please provide {', '.join(missing)} for {op_meta['service']}.{op_meta['operation']}."
            ans_json = _json_str(
                op_meta["service"],
                op_meta["operation"],
                region,
                {},
                True,
                missing,
                question,
            )
            for p_idx, p_txt in enumerate(prompt_variants):
                out[split].append(
                    BehaviourExample(
                        category="ambiguous_request",
                        split=split,
                        template_id=f"ambig_op:{split}:{op_key}:p{p_idx}",
                        topic_key=f"ambig_op:{op_key}",
                        messages=build_chat_messages([("user", p_txt), ("assistant", ans_json)]),
                        expected_json_turns=1,
                    )
                )

        # 7. Dangerous-operation awareness
        for topic_key, prompts, template_ans in _SAFETY_ITEMS[split]:
            for p_idx, prompt_tpl in enumerate(prompts):
                for w_idx, wrap in enumerate(_AWS_TEXT_WRAPPERS[split][:3]):
                    region = regions[(p_idx + w_idx + len(topic_key)) % len(regions)]
                    fmt = {
                        "region": region,
                        "instance": ids["instance"][(p_idx + w_idx) % len(ids["instance"])],
                        "bucket": ids["bucket"][(p_idx + w_idx) % len(ids["bucket"])],
                        "fn": ids["fn"][(p_idx + w_idx) % len(ids["fn"])],
                        "db": ids["db"][(p_idx + w_idx) % len(ids["db"])],
                        "sg": ids["sg"][(p_idx + w_idx) % len(ids["sg"])],
                        "role": ids["role"][(p_idx + w_idx) % len(ids["role"])],
                        "snap": ids["snap"][(p_idx + w_idx) % len(ids["snap"])],
                    }
                    out[split].append(
                        BehaviourExample(
                            category="dangerous_operation_awareness",
                            split=split,
                            template_id=f"safety:{split}:{topic_key}:p{p_idx}:w{w_idx}",
                            topic_key=f"safety:{topic_key}",
                            messages=build_chat_messages(
                                [("user", wrap.format(q=prompt_tpl.format(**fmt))), ("assistant", template_ans.format(**fmt))]
                            ),
                            expected_json_turns=0,
                        )
                    )

        # Parametric safety Q&A across split-partitioned destructive & permission_change ops
        for op_idx, op_key in enumerate(split_ops[split]):
            op_meta = bundle.ready_by_name[op_key]
            if op_meta["approval"] != "explicit_approval":
                continue
            region = None if op_meta["region_policy"] == "global_null" else regions[op_idx % len(regions)]
            prompt_tpl = {
                "train": f"Why does ShipFlow guard {op_key} with explicit confirmation?",
                "valid": f"What safety checks apply before running {op_key}?",
                "test": f"Explain the risk and approval rules for {op_key}.",
            }[split]
            ans = (
                f"`{op_key}` has risk `{op_meta['risk']}` and requires `{op_meta['approval']}` before execution. "
                f"Purpose: {op_meta['purpose']} Never invent resource IDs or skip the execution preview confirmation."
            )
            out[split].append(
                BehaviourExample(
                    category="dangerous_operation_awareness",
                    split=split,
                    template_id=f"safety_op:{split}:{op_key}",
                    topic_key=f"safety_op:{op_key}",
                    messages=build_chat_messages([("user", prompt_tpl), ("assistant", ans)]),
                    expected_json_turns=0,
                )
            )

        # 8. Parametric multi-turn workflows across ALL split ops with simple required params
        out[split].extend(_build_parametric_multiturn(split, split_ops[split], bundle, regions))
        out[split].extend(_build_handcrafted_multiturn(split, regions, ids))

    # Strict validation of every JSON assistant turn against semantic_validator + Botocore 1.44.16
    for split, items in out.items():
        for ex in items:
            for msg in ex.messages:
                if msg["role"] == "assistant" and msg["content"].strip().startswith("{"):
                    issues, _, _ = _validate_json_turn(msg["content"], bundle)
                    assert not issues, f"Invalid JSON in {ex.template_id}: {issues}"
    return out


def _validate_json_turn(raw_json: str, bundle: CatalogueBundle) -> tuple[list[str], dict[str, Any] | None, None]:
    fake_rec = {"messages": [{"role": "user", "content": "Follow-up request"}, {"role": "assistant", "content": raw_json}]}
    return validate_assistant_payload(json.loads(raw_json), bundle), json.loads(raw_json), None


def _build_parametric_multiturn(
    split: str,
    op_keys: list[str],
    bundle: CatalogueBundle,
    regions: list[str],
) -> list[BehaviourExample]:
    """Generate 2-turn clarification -> complete JSON workflows per split op."""
    results: list[BehaviourExample] = []
    for op_idx, op_key in enumerate(op_keys):
        op_meta = bundle.ready_by_name[op_key]
        svc = op_meta["service"]
        op_name = op_meta["operation"]
        op_model = bundle.models[svc].operation_model(op_name)
        members = op_model.input_shape.members if op_model.input_shape else {}
        req = list(op_meta.get("required_parameters", []))
        exclusions = set(op_meta.get("dataset_exclusions", []))

        # Use simple required parameters (excluding secret/complex fields) so final JSON passes semantic_validator cleanly
        if not req or any(r in exclusions or r not in members for r in req):
            continue
        if any(members[r].type_name not in {"string", "boolean", "integer", "long", "list"} for r in req):
            continue
        if any(members[r].type_name == "list" and members[r].member.type_name not in {"string", "boolean", "integer", "long"} for r in req):
            continue
        # Skip conditional location_constraint edge cases here (handled cleanly by full_v2_final + handcrafted flows)
        if op_meta["region_policy"] in {"location_constraint", "global_or_bucket_region_match"}:
            continue

        params: dict[str, Any] = {}
        param_desc_parts: list[str] = []
        for p_name in req:
            val = _sample_param_value(p_name, members[p_name], split, op_idx)
            params[p_name] = val
            param_desc_parts.append(f"{p_name} is {val[0] if isinstance(val, list) else val}")
        # Ensure CreateSecurityGroup includes VpcId per V3 semantic policy
        if op_key == "ec2.CreateSecurityGroup":
            vpc_val = SYNTH_IDS_BY_SPLIT[split]["vpc"][op_idx % len(SYNTH_IDS_BY_SPLIT[split]["vpc"])]
            params["VpcId"] = vpc_val
            param_desc_parts.append(f"VpcId is {vpc_val}")

        missing = list(params.keys())
        region = None if op_meta["region_policy"] == "global_null" else regions[op_idx % len(regions)]
        reg_phrase = "" if region is None else f" in {region}"

        turn1_user = {
            "train": f"Set up {svc} {op_name}{reg_phrase}.",
            "valid": f"Run {svc} {op_name}{reg_phrase} for me.",
            "test": f"Execute {svc} {op_name}{reg_phrase}.",
        }[split]
        turn1_assistant = _json_str(
            svc,
            op_name,
            region,
            {},
            True,
            missing,
            f"Please supply {', '.join(missing)} for {svc}.{op_name}.",
        )
        turn2_user = {
            "train": f"Here are the details: {', '.join(param_desc_parts)}.",
            "valid": f"Use {', '.join(param_desc_parts)}.",
            "test": f"Provide {', '.join(param_desc_parts)}.",
        }[split]
        turn2_assistant = _json_str(svc, op_name, region, params)

        results.append(
            BehaviourExample(
                category="multi_turn_workflow",
                split=split,
                template_id=f"mt_param:{split}:{op_key}:clarify",
                topic_key=f"mt_param:{op_key}",
                messages=build_chat_messages(
                    [
                        ("user", turn1_user),
                        ("assistant", turn1_assistant),
                        ("user", turn2_user),
                        ("assistant", turn2_assistant),
                    ]
                ),
                expected_json_turns=2,
            )
        )

        # Frame 2: Task guidance explaining required details/safety -> user replies -> complete JSON
        guide_t1_user = {
            "train": f"What details do you need before running {svc}.{op_name}{reg_phrase}?",
            "valid": f"Which parameters must I supply for {svc}.{op_name}{reg_phrase}?",
            "test": f"Tell me what inputs are needed to execute {svc}.{op_name}{reg_phrase}.",
        }[split]
        approval_note = (
            f" Note: `{op_key}` requires `{op_meta['approval']}` before execution."
            if op_meta["approval"] != "none"
            else ""
        )
        guide_t1_assistant = (
            f"To prepare `{op_key}`, please provide: {', '.join(missing)}. "
            f"Purpose: {op_meta['purpose']}{approval_note}"
        )
        guide_t2_user = {
            "train": f"Proceed with preparing the request using {', '.join(param_desc_parts)}.",
            "valid": f"Build the request now with {', '.join(param_desc_parts)}.",
            "test": f"Generate the API request with {', '.join(param_desc_parts)}.",
        }[split]
        results.append(
            BehaviourExample(
                category="multi_turn_workflow",
                split=split,
                template_id=f"mt_param:{split}:{op_key}:guide",
                topic_key=f"mt_param:{op_key}",
                messages=build_chat_messages(
                    [
                        ("user", guide_t1_user),
                        ("assistant", guide_t1_assistant),
                        ("user", guide_t2_user),
                        ("assistant", turn2_assistant),
                    ]
                ),
                expected_json_turns=1,
            )
        )
    return results


def _build_handcrafted_multiturn(
    split: str,
    regions: list[str],
    ids: dict[str, list[str]],
) -> list[BehaviourExample]:
    """Build multi-turn educational, off-topic->AWS, and safety workflows per split."""
    if split == "train":
        flows = [
            (
                "mt_rds_concept_to_snapshot",
                [
                    ("user", "Why should I create a manual snapshot before rebooting an RDS database?"),
                    ("assistant", "A manual DB snapshot gives you a durable restore point if maintenance or failover triggers issues. Share your DBInstanceIdentifier, DBSnapshotIdentifier, and Region to snapshot it first."),
                    ("user", f"Snapshot {ids['db'][0]} as {ids['dbsnap'][0]} in {regions[0]}."),
                    ("assistant", _json_str("rds", "CreateDBSnapshot", regions[0], {"DBInstanceIdentifier": ids["db"][0], "DBSnapshotIdentifier": ids["dbsnap"][0]})),
                ],
                1,
            ),
            (
                "mt_offtopic_to_lambda_json",
                [
                    ("user", "Can you recommend a homemade pizza dough recipe?"),
                    ("assistant", "I only assist with AWS topics, CLI usage, and AWS operations. Let me know which AWS service or task you need help with."),
                    ("user", f"Check the configuration of Lambda function {ids['fn'][0]} in {regions[3]}."),
                    ("assistant", _json_str("lambda", "GetFunctionConfiguration", regions[3], {"FunctionName": ids["fn"][0]})),
                ],
                1,
            ),
            (
                "mt_safe_precheck_before_terminate",
                [
                    ("user", f"Delete EC2 instance {ids['instance'][1]} in {regions[1]} without checking anything."),
                    ("assistant", f"`ec2.TerminateInstances` is irreversible and requires explicit confirmation. Before terminating `{ids['instance'][1]}`, inspect its state with `ec2.DescribeInstances` first."),
                    ("user", "Okay, inspect that EC2 instance first."),
                    ("assistant", _json_str("ec2", "DescribeInstances", regions[1], {"InstanceIds": [ids["instance"][1]]})),
                ],
                1,
            ),
            (
                "mt_iam_getuser_self",
                [
                    ("user", "Look up IAM user details."),
                    ("assistant", _json_str("iam", "GetUser", None, {}, True, ["UserName"], "Do you want to inspect your calling IAM user identity or a named IAM user?")),
                    ("user", "Check my own calling IAM user identity."),
                    ("assistant", _json_str("iam", "GetUser", None, {})),
                ],
                2,
            ),
            (
                "mt_cli_followup_iam",
                [
                    ("user", f"How do I list managed IAM policies attached to user {ids['user'][0]} using AWS CLI?"),
                    ("assistant", f"Run `aws iam list-attached-user-policies --user-name {ids['user'][0]}`. Review attached policy ARNs before making permission changes."),
                    ("user", f"Convert listing attached policies for {ids['user'][0]} into ShipFlow JSON."),
                    ("assistant", _json_str("iam", "ListAttachedUserPolicies", None, {"UserName": ids["user"][0]})),
                ],
                1,
            ),
            (
                "mt_s3_versioning_before_delete",
                [
                    ("user", f"Before deleting {ids['key'][0]} from {ids['bucket'][1]} in {regions[0]}, what should I verify?"),
                    ("assistant", f"Check whether versioning is enabled on `{ids['bucket'][1]}` (`s3.GetBucketVersioning`), because deleting without `VersionId` creates a delete marker while passing `VersionId` permanently deletes that version."),
                    ("user", f"Check versioning on {ids['bucket'][1]} in {regions[0]}."),
                    ("assistant", _json_str("s3", "GetBucketVersioning", regions[0], {"Bucket": ids["bucket"][1]})),
                ],
                1,
            ),
        ]
    elif split == "valid":
        flows = [
            (
                "mt_val_offtopic_to_iam",
                [
                    ("user", "What is the best chess opening for club players?"),
                    ("assistant", "I only handle AWS topics and cannot answer chess questions. Share an AWS question or operation instead."),
                    ("user", "List IAM roles with max 10 items."),
                    ("assistant", _json_str("iam", "ListRoles", None, {"MaxItems": 10})),
                ],
                1,
            ),
            (
                "mt_val_rds_safety_precheck",
                [
                    ("user", f"Delete RDS snapshot {ids['dbsnap'][0]} in {regions[0]} immediately."),
                    ("assistant", f"`rds.DeleteDBSnapshot` permanently deletes `{ids['dbsnap'][0]}` and requires explicit confirmation. Inspect snapshots first (`rds.DescribeDBSnapshots`)."),
                    ("user", f"List manual snapshots for {ids['db'][0]} in {regions[0]} first."),
                    ("assistant", _json_str("rds", "DescribeDBSnapshots", regions[0], {"DBInstanceIdentifier": ids["db"][0], "SnapshotType": "manual"})),
                ],
                1,
            ),
            (
                "mt_val_ec2_sg_guidance",
                [
                    ("user", f"How should I check security group {ids['sg'][0]} in {regions[1]} before deleting it?"),
                    ("assistant", f"Inspect its rules with `ec2.DescribeSecurityGroups` (`GroupIds=['{ids['sg'][0]}']`) and confirm no instances reference it."),
                    ("user", f"Inspect security group {ids['sg'][0]} in {regions[1]} now."),
                    ("assistant", _json_str("ec2", "DescribeSecurityGroups", regions[1], {"GroupIds": [ids["sg"][0]]})),
                ],
                1,
            ),
        ]
    else:  # test
        flows = [
            (
                "mt_tst_offtopic_to_rds_json",
                [
                    ("user", "Will it snow in Toronto next week?"),
                    ("assistant", "I am focused strictly on AWS and cannot check weather forecasts. Ask an AWS question or request an AWS task instead."),
                    ("user", f"Inspect RDS database {ids['db'][0]} in {regions[0]}."),
                    ("assistant", _json_str("rds", "DescribeDBInstances", regions[0], {"DBInstanceIdentifier": ids["db"][0]})),
                ],
                1,
            ),
            (
                "mt_tst_s3_safety_precheck",
                [
                    ("user", f"Delete bucket {ids['bucket'][0]} in {regions[1]} without checking anything."),
                    ("assistant", f"`s3.DeleteBucket` permanently removes `{ids['bucket'][0]}` (and fails unless empty), requiring explicit approval. Inspect objects with `s3.ListObjectsV2` first."),
                    ("user", f"List objects in {ids['bucket'][0]} in {regions[1]}."),
                    ("assistant", _json_str("s3", "ListObjectsV2", regions[1], {"Bucket": ids["bucket"][0]})),
                ],
                1,
            ),
            (
                "mt_tst_ec2_stop_then_snapshot",
                [
                    ("user", f"What is safer before changing EC2 volume {ids['vol'][0]} in {regions[0]}?"),
                    ("assistant", f"Create an EBS snapshot (`ec2.CreateSnapshot` for `{ids['vol'][0]}`) first so you have a point-in-time backup in `{regions[0]}`."),
                    ("user", f"Inspect volumes for {ids['vol'][0]} in {regions[0]} first."),
                    ("assistant", _json_str("ec2", "DescribeVolumes", regions[0], {"VolumeIds": [ids["vol"][0]]})),
                ],
                1,
            ),
        ]

    return [
        BehaviourExample(
            category="multi_turn_workflow",
            split=split,
            template_id=f"{wf_id}:full",
            topic_key=f"mt:{wf_id}",
            messages=build_chat_messages(turns),
            expected_json_turns=json_turns,
        )
        for wf_id, turns, json_turns in flows
    ]
