import json
import os
import random
import re

import botocore.session

TARGET_ROWS = 30000
SEED = 42
SERVICES = ["ec2", "s3", "lambda", "rds", "iam", "sts", "dynamodb", "sqs", "sns"]
REGIONS = ["us-east-1", "us-west-2", "eu-west-1", "ap-south-1", "ap-southeast-1"]
PREFIXES = ["", "please ", "can you ", "I want to ", "help me ", "go ahead and "]
SUPPORTED = {"string", "boolean", "integer", "long"}

VERB_WORDS = {
    "Describe": ["describe", "show", "list"],
    "List": ["list", "show", "get"],
    "Get": ["get", "show", "fetch"],
    "Create": ["create", "make", "add"],
    "Delete": ["delete", "remove"],
    "Stop": ["stop", "shut down"],
    "Start": ["start", "turn on"],
    "Terminate": ["terminate", "destroy"],
    "Update": ["update", "change"],
    "Put": ["put", "set", "store"],
    "Run": ["run", "launch"],
    "Reboot": ["reboot", "restart"],
}

rng = random.Random(SEED)
session = botocore.session.get_session()
models = {svc: session.get_service_model(svc) for svc in SERVICES}


def make_string(name):
    low = name.lower()
    if "instance" in low:
        return "i-" + "".join(rng.choices("0123456789abcdef", k=17))
    if "bucket" in low:
        return rng.choice(["logs-prod", "backups-2026", "my-app-assets", f"site-{rng.randint(1, 99)}"])
    if "function" in low:
        return rng.choice(["resize-images", "send-report", "auth-hook"])
    if "queue" in low:
        return rng.choice(["orders", "emails", "jobs"])
    if "table" in low:
        return rng.choice(["users", "orders", "sessions"])
    if "topic" in low:
        return rng.choice(["alerts", "signups"])
    return f"{low}-{rng.randint(1, 999)}"


def is_eligible(op):
    if op.input_shape is None:
        return True
    for member in op.input_shape.required_members:
        shape = op.input_shape.members[member]
        if shape.type_name == "list" and shape.member.type_name == "string":
            continue
        if shape.type_name in SUPPORTED:
            continue
        return False
    return True


def make_params(op):
    params = {}
    if op.input_shape is None:
        return params
    for member in op.input_shape.required_members:
        shape = op.input_shape.members[member]
        if shape.type_name == "list":
            params[member] = [make_string(member)]
        elif shape.type_name == "string":
            params[member] = make_string(member)
        elif shape.type_name in ("integer", "long"):
            params[member] = rng.randint(1, 10)
        else:
            params[member] = rng.choice([True, False])
    return params


def make_row(svc, op_name, op):
    words = re.findall(r"[A-Z][a-z0-9]*", op_name)
    if not words:
        return None
    verbs = VERB_WORDS.get(words[0], [words[0].lower()])
    noun = " ".join(w.lower() for w in words[1:])
    params = make_params(op)
    region = rng.choice(REGIONS)

    parts = [rng.choice(verbs)]
    if noun:
        parts.append(noun)
    for value in params.values():
        if isinstance(value, str):
            parts.append(value)
        elif isinstance(value, list):
            parts.extend(value)
    parts.append(f"in {region}")
    user = rng.choice(PREFIXES) + " ".join(parts)

    answer = {"service": svc, "operation": op_name, "params": params, "region": region}
    return {"messages": [
        {"role": "user", "content": user},
        {"role": "assistant", "content": json.dumps(answer)},
    ]}


# Build the pool of usable operations from the spec
pool = []
for svc in SERVICES:
    for op_name in models[svc].operation_names:
        op = models[svc].operation_model(op_name)
        if is_eligible(op):
            pool.append((svc, op_name, op))
print("Eligible operations:", len(pool))

# Generate unique rows
rows, seen = [], set()
attempts = 0
while len(rows) < TARGET_ROWS and attempts < TARGET_ROWS * 20:
    attempts += 1
    svc, op_name, op = rng.choice(pool)
    row = make_row(svc, op_name, op)
    if row is None:
        continue
    text = row["messages"][0]["content"]
    if text in seen:
        continue
    seen.add(text)
    rows.append(row)
print("Generated rows:", len(rows))

# Validate every answer against the spec
errors = 0
for row in rows:
    answer = json.loads(row["messages"][1]["content"])
    model = models[answer["service"]]
    if answer["operation"] not in model.operation_names:
        errors += 1
        continue
    op = model.operation_model(answer["operation"])
    members = op.input_shape.members if op.input_shape else {}
    required = op.input_shape.required_members if op.input_shape else []
    if any(p not in members for p in answer["params"]) or any(r not in answer["params"] for r in required):
        errors += 1
print("Validation errors:", errors)

# Shuffle, split 90/10, and write files
rng.shuffle(rows)
split = int(len(rows) * 0.9)
os.makedirs("data", exist_ok=True)
for name, part in [("train", rows[:split]), ("valid", rows[split:])]:
    with open(f"data/{name}.jsonl", "w") as f:
        for row in part:
            f.write(json.dumps(row) + "\n")
print("Train:", split, "Valid:", len(rows) - split)
