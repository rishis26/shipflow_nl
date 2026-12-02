import argparse
import json
import os
import random
from collections import Counter

import botocore
import botocore.session

SERVICES = ["ec2", "s3", "lambda", "rds", "iam"]
REGIONS = ["us-east-1", "us-west-2", "eu-west-1", "ap-south-1", "ap-southeast-1"]
PREFIXES = ["", "", "please ", "can you ", "I want to "]
INCOMPLETE_SHARE = 0.2
SEED = 42

rng = random.Random(SEED)
session = botocore.session.get_session()
MODELS = {svc: session.get_service_model(svc) for svc in SERVICES}

LABELS = {
    "InstanceIds": "EC2 instance ID",
    "Bucket": "S3 bucket name",
    "FunctionName": "Lambda function name",
    "DBInstanceIdentifier": "database identifier",
    "UserName": "IAM user name",
    "RoleName": "IAM role name",
}


def hexid(n):
    return "".join(rng.choices("0123456789abcdef", k=n))


MAKERS = {
    "InstanceIds": lambda: "i-" + hexid(17),
    "Bucket": lambda: f"{rng.choice(['logs', 'backups', 'app-assets', 'reports'])}-{rng.choice(['prod', 'dev', 'staging'])}-{rng.randint(100, 999)}",
    "FunctionName": lambda: f"{rng.choice(['resize-images', 'send-report', 'auth-hook', 'orders-sync'])}-{rng.randint(1, 99)}",
    "DBInstanceIdentifier": lambda: f"{rng.choice(['orders-db', 'users-db', 'reports-db'])}-{rng.randint(1, 99)}",
    "UserName": lambda: f"{rng.choice(['alice', 'bob', 'deploy-bot', 'ci-runner', 'priya'])}{rng.randint(1, 99)}",
    "RoleName": lambda: f"{rng.choice(['LambdaExecRole', 'AppServerRole', 'CIRole'])}{rng.randint(1, 99)}",
}

# Each operation: AWS service, exact API operation name, required parameter (if any),
# phrasings for training ("train"), phrasings for the test set ("test"),
# and incomplete-request phrasings for each set ("vague", "vague_test").
OPS = [
    {"service": "ec2", "operation": "DescribeInstances", "required": [],
     "train": ["show my EC2 instances in {region}", "list my EC2 servers in {region}"],
     "test": ["what EC2 machines are running in {region}", "display the virtual servers in {region}"]},
    {"service": "ec2", "operation": "StopInstances", "required": ["InstanceIds"],
     "train": ["stop EC2 instance {v0} in {region}", "shut down server {v0} in {region}"],
     "test": ["power off machine {v0} in {region}", "halt the instance {v0} in {region}"],
     "vague": ["stop an EC2 instance in {region}"], "vague_test": ["turn off one of my servers in {region}"]},
    {"service": "ec2", "operation": "StartInstances", "required": ["InstanceIds"],
     "train": ["start EC2 instance {v0} in {region}", "turn on server {v0} in {region}"],
     "test": ["boot up machine {v0} in {region}", "bring instance {v0} back online in {region}"],
     "vague": ["start an EC2 instance in {region}"], "vague_test": ["turn on one of my servers in {region}"]},
    {"service": "ec2", "operation": "TerminateInstances", "required": ["InstanceIds"],
     "train": ["terminate EC2 instance {v0} in {region}", "destroy server {v0} in {region}"],
     "test": ["permanently delete machine {v0} in {region}", "remove the instance {v0} in {region}"],
     "vague": ["terminate an EC2 instance in {region}"], "vague_test": ["get rid of one of my servers in {region}"]},
    {"service": "ec2", "operation": "RebootInstances", "required": ["InstanceIds"],
     "train": ["reboot EC2 instance {v0} in {region}", "restart server {v0} in {region}"],
     "test": ["cycle machine {v0} in {region}", "restart the instance {v0} in {region}"],
     "vague": ["reboot an EC2 instance in {region}"], "vague_test": ["restart one of my servers in {region}"]},
    {"service": "s3", "operation": "ListBuckets", "required": [],
     "train": ["list my S3 buckets in {region}", "show all buckets in {region}"],
     "test": ["what storage buckets do I have in {region}", "display my S3 buckets for {region}"]},
    {"service": "s3", "operation": "ListObjectsV2", "required": ["Bucket"],
     "train": ["list objects in bucket {v0} in {region}", "show files in S3 bucket {v0} in {region}"],
     "test": ["what is stored in {v0} in {region}", "display contents of bucket {v0} in {region}"],
     "vague": ["list objects in an S3 bucket in {region}"], "vague_test": ["show the files in one of my buckets in {region}"]},
    {"service": "s3", "operation": "CreateBucket", "required": ["Bucket"],
     "train": ["create S3 bucket {v0} in {region}", "make a new bucket called {v0} in {region}"],
     "test": ["set up storage bucket {v0} in {region}", "provision a bucket named {v0} in {region}"],
     "vague": ["create an S3 bucket in {region}"], "vague_test": ["make a new storage bucket in {region}"]},
    {"service": "s3", "operation": "DeleteBucket", "required": ["Bucket"],
     "train": ["delete S3 bucket {v0} in {region}", "remove bucket {v0} in {region}"],
     "test": ["erase bucket {v0} in {region}", "get rid of bucket {v0} in {region}"],
     "vague": ["delete an S3 bucket in {region}"], "vague_test": ["remove one of my buckets in {region}"]},
    {"service": "s3", "operation": "GetBucketVersioning", "required": ["Bucket"],
     "train": ["check versioning on bucket {v0} in {region}", "is versioning enabled for {v0} in {region}"],
     "test": ["show version settings of {v0} in {region}", "does bucket {v0} keep old versions in {region}"],
     "vague": ["check versioning on a bucket in {region}"], "vague_test": ["are old versions kept in one of my buckets in {region}"]},
    {"service": "lambda", "operation": "ListFunctions", "required": [],
     "train": ["list lambda functions in {region}", "show my serverless functions in {region}"],
     "test": ["what lambdas do I have in {region}", "display all Lambda functions in {region}"]},
    {"service": "lambda", "operation": "GetFunction", "required": ["FunctionName"],
     "train": ["show lambda function {v0} in {region}", "get details of function {v0} in {region}"],
     "test": ["describe the Lambda named {v0} in {region}", "what is the configuration of {v0} in {region}"],
     "vague": ["show one of my lambda functions in {region}"], "vague_test": ["inspect a serverless function in {region}"]},
    {"service": "lambda", "operation": "Invoke", "required": ["FunctionName"],
     "train": ["run lambda function {v0} in {region}", "invoke function {v0} in {region}"],
     "test": ["trigger the Lambda {v0} in {region}", "execute function {v0} in {region}"],
     "vague": ["run a lambda function in {region}"], "vague_test": ["trigger one of my functions in {region}"]},
    {"service": "lambda", "operation": "DeleteFunction", "required": ["FunctionName"],
     "train": ["delete lambda function {v0} in {region}", "remove function {v0} in {region}"],
     "test": ["erase the Lambda {v0} in {region}", "get rid of function {v0} in {region}"],
     "vague": ["delete a lambda function in {region}"], "vague_test": ["remove one serverless function in {region}"]},
    {"service": "rds", "operation": "DescribeDBInstances", "required": [],
     "train": ["show RDS databases in {region}", "list my database instances in {region}"],
     "test": ["what databases are running in {region}", "display all RDS instances in {region}"]},
    {"service": "rds", "operation": "StopDBInstance", "required": ["DBInstanceIdentifier"],
     "train": ["stop database {v0} in {region}", "pause RDS instance {v0} in {region}"],
     "test": ["shut down the database {v0} in {region}", "halt RDS instance {v0} in {region}"],
     "vague": ["stop a database in {region}"], "vague_test": ["pause one of my databases in {region}"]},
    {"service": "rds", "operation": "StartDBInstance", "required": ["DBInstanceIdentifier"],
     "train": ["start database {v0} in {region}", "resume RDS instance {v0} in {region}"],
     "test": ["bring up the database {v0} in {region}", "wake RDS instance {v0} in {region}"],
     "vague": ["start a database in {region}"], "vague_test": ["resume one of my databases in {region}"]},
    {"service": "rds", "operation": "RebootDBInstance", "required": ["DBInstanceIdentifier"],
     "train": ["reboot database {v0} in {region}", "restart RDS instance {v0} in {region}"],
     "test": ["cycle the database {v0} in {region}", "restart the database {v0} in {region}"],
     "vague": ["reboot a database in {region}"], "vague_test": ["restart one of my databases in {region}"]},
    {"service": "iam", "operation": "ListUsers", "required": [],
     "train": ["list IAM users in {region}", "show all IAM users in {region}"],
     "test": ["who are the AWS users in {region}", "display IAM accounts in {region}"]},
    {"service": "iam", "operation": "CreateUser", "required": ["UserName"],
     "train": ["create IAM user {v0} in {region}", "add a new IAM user named {v0} in {region}"],
     "test": ["make an AWS user called {v0} in {region}", "set up IAM account {v0} in {region}"],
     "vague": ["create an IAM user in {region}"], "vague_test": ["add a new AWS user in {region}"]},
    {"service": "iam", "operation": "DeleteUser", "required": ["UserName"],
     "train": ["delete IAM user {v0} in {region}", "remove IAM user {v0} in {region}"],
     "test": ["erase the AWS user {v0} in {region}", "get rid of IAM account {v0} in {region}"],
     "vague": ["remove an IAM user in {region}"], "vague_test": ["delete one AWS user in {region}"]},
    {"service": "iam", "operation": "ListAttachedUserPolicies", "required": ["UserName"],
     "train": ["show policies attached to IAM user {v0} in {region}", "list permissions of user {v0} in {region}"],
     "test": ["what policies does {v0} have in {region}", "which access rules apply to {v0} in {region}"],
     "vague": ["show policies attached to an IAM user in {region}"], "vague_test": ["which permissions does one user have in {region}"]},
    {"service": "iam", "operation": "GetRole", "required": ["RoleName"],
     "train": ["show IAM role {v0} in {region}", "get details of role {v0} in {region}"],
     "test": ["describe the role {v0} in {region}", "what is role {v0} configured as in {region}"],
     "vague": ["show an IAM role in {region}"], "vague_test": ["inspect one of my roles in {region}"]},
]


def is_list_param(op, key):
    shape = MODELS[op["service"]].operation_model(op["operation"]).input_shape
    return shape.members[key].type_name == "list"


def make_item(op, phrase_set):
    region = rng.choice(REGIONS)
    prefix = rng.choice(PREFIXES)
    required = op["required"]

    if required and rng.random() < INCOMPLETE_SHARE:
        vague_key = "vague" if phrase_set == "train" else "vague_test"
        text = prefix + rng.choice(op[vague_key]).format(region=region)
        answer = {
            "service": op["service"], "operation": op["operation"], "region": region,
            "params": {}, "needs_clarification": True, "missing_fields": list(required),
            "clarification_question": f"Which {LABELS[required[0]]} do you want to use?",
        }
        return {"text": text, "answer": answer}

    v0 = MAKERS[required[0]]() if required else ""
    text = prefix + rng.choice(op[phrase_set]).format(region=region, v0=v0)
    params = {}
    if required:
        key = required[0]
        params[key] = [v0] if is_list_param(op, key) else v0
    answer = {
        "service": op["service"], "operation": op["operation"], "region": region,
        "params": params, "needs_clarification": False, "missing_fields": [],
        "clarification_question": None,
    }
    return {"text": text, "answer": answer}


def validate(answer):
    if answer["service"] not in SERVICES:
        return False
    model = MODELS[answer["service"]]
    if answer["operation"] not in model.operation_names:
        return False
    shape = model.operation_model(answer["operation"]).input_shape
    members = shape.members if shape else {}
    required = list(shape.required_members) if shape else []

    for key, value in answer["params"].items():
        if key not in members:
            return False
        kind = members[key].type_name
        if kind == "list" and not isinstance(value, list):
            return False
        if kind == "string" and not isinstance(value, str):
            return False

    missing_now = [r for r in required if r not in answer["params"]]
    if answer["needs_clarification"]:
        return (sorted(answer["missing_fields"]) == sorted(missing_now)
                and bool(missing_now) and bool(answer["clarification_question"]))
    return not missing_now and not answer["missing_fields"] and answer["clarification_question"] is None


def generate(count, phrase_set, seen):
    items, rejected, attempts = [], 0, 0
    while len(items) < count and attempts < count * 50:
        attempts += 1
        op = rng.choice(OPS)
        item = make_item(op, phrase_set)
        if not validate(item["answer"]):
            rejected += 1
            continue
        if item["text"] in seen:
            continue
        seen.add(item["text"])
        items.append(item)
    return items, rejected


def to_record(item):
    return {"messages": [
        {"role": "user", "content": item["text"]},
        {"role": "assistant", "content": json.dumps(item["answer"])},
    ]}


def write_jsonl(path, items):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(to_record(item)) + "\n")


def summary(items):
    return {
        "rows": len(items),
        "services": dict(Counter(i["answer"]["service"] for i in items)),
        "clarification_rows": sum(1 for i in items if i["answer"]["needs_clarification"]),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=30000, help="train + valid rows")
    parser.add_argument("--pilot", action="store_true", help="write pilot files instead of final files")
    args = parser.parse_args()

    seen = set()
    pool, rejected_train = generate(args.size, "train", seen)
    test_size = max(10, args.size // 10)
    test, rejected_test = generate(test_size, "test", seen)

    rng.shuffle(pool)
    cut = int(len(pool) * 0.7)
    train, valid = pool[:cut], pool[cut:]

    if args.pilot:
        paths = {
            "train": "data/processed/pilot_train.jsonl",
            "valid": "data/processed/pilot_valid.jsonl",
            "test": "data/test/pilot_unseen_test.jsonl",
        }
    else:
        paths = {
            "train": "data/processed/train.jsonl",
            "valid": "data/processed/valid.jsonl",
            "test": "data/test/unseen_test.jsonl",
        }
    write_jsonl(paths["train"], train)
    write_jsonl(paths["valid"], valid)
    write_jsonl(paths["test"], test)

    report = {
        "mode": "pilot" if args.pilot else "final",
        "requested_train_valid_rows": args.size,
        "botocore_version": botocore.__version__,
        "seed": SEED,
        "split_percent": {"train": 70, "valid": 30},
        "train": summary(train),
        "valid": summary(valid),
        "test": summary(test),
        "rejected_by_validation": {"train_pool": rejected_train, "test_pool": rejected_test},
        "outputs": paths,
    }
    os.makedirs("reports", exist_ok=True)
    report_path = "reports/pilot_quality_report.json" if args.pilot else "reports/dataset_quality_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("Train:", len(train), "| Valid:", len(valid), "| Test:", len(test))
    print("Rejected by validation:", rejected_train + rejected_test)
    print("Clarification rows (train):", report["train"]["clarification_rows"])
    print("Services (train):", report["train"]["services"])
    print("Report saved to:", report_path)


if __name__ == "__main__":
    main()
