from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

DEFAULT_PILOT_DIR = Path("data/processed/full_v2_final")
REQUIRED_ASSISTANT_KEYS = {
    "service",
    "operation",
    "region",
    "params",
    "needs_clarification",
    "missing_fields",
    "clarification_question",
}


def inspect_dataset(name: str, path: Path) -> bool:
    total = 0
    clarification = 0
    complete = 0
    invalid = 0
    services: Counter[str] = Counter()
    operations: Counter[str] = Counter()

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, 1):
            try:
                record = json.loads(line)
                messages = record["messages"]
                next(m["content"] for m in messages if m["role"] == "user")
                assistant_message = next(m["content"] for m in messages if m["role"] == "assistant")
                output = json.loads(assistant_message)

                if set(output.keys()) != REQUIRED_ASSISTANT_KEYS:
                    raise ValueError("Incorrect output schema")
                if not isinstance(output["params"], dict):
                    raise ValueError("params must be an object")
                if not isinstance(output["needs_clarification"], bool):
                    raise ValueError("Invalid clarification flag")
                if not isinstance(output["missing_fields"], list):
                    raise ValueError("missing_fields must be a list")

                total += 1
                if output["needs_clarification"]:
                    if not output["missing_fields"] or not output["clarification_question"]:
                        raise ValueError("Clarification row missing fields or question")
                    clarification += 1
                else:
                    if output["missing_fields"] or output["clarification_question"] is not None:
                        raise ValueError("Complete row has non-empty clarification metadata")
                    complete += 1

                services[output["service"]] += 1
                operations[f"{output['service']}.{output['operation']}"] += 1
            except Exception as error:
                invalid += 1
                print(f"{name} line {line_number}: {error}")

    print(f"\n--- {name.upper()} ({path}) ---")
    print("Total records:", total)
    print("Complete requests:", complete)
    print("Clarification requests:", clarification)
    print("Invalid records:", invalid)
    print("Services:", dict(sorted(services.items())))
    print("Distinct operations:", len(operations))
    return invalid == 0 and total > 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect ShipFlow NL dataset JSONL outputs.")
    parser.add_argument("--dir", type=Path, default=DEFAULT_PILOT_DIR)
    parser.add_argument("--train", type=Path, default=None)
    parser.add_argument("--valid", type=Path, default=None)
    parser.add_argument("--test", type=Path, default=None)
    args = parser.parse_args()

    files = {
        "train": args.train or (args.dir / "train.jsonl"),
        "valid": args.valid or (args.dir / "valid.jsonl"),
        "test": args.test or (args.dir / "test.jsonl"),
    }

    ok = True
    for name, path in files.items():
        if not path.exists():
            print(f"\nMissing file: {path}")
            ok = False
            continue
        if not inspect_dataset(name, path):
            ok = False

    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
