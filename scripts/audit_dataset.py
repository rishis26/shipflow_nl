from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from catalogue_loader import DEFAULT_V3_CATALOGUE_PATH, load_v3_catalogue
from semantic_validator import validate_record

DEFAULT_DATASET_DIR = Path("data/processed/full_v2_final")
DEFAULT_REPORT_PATH = Path("reports/dataset/full_v2_final_dataset_audit.json")
SAMPLES_PER_ISSUE = 20


def add_issue(report: dict[str, Any], name: str, split: str, line_no: int) -> None:
    entry = report["issues"][name]
    entry["count"] += 1
    if len(entry["samples"]) < SAMPLES_PER_ISSUE:
        entry["samples"].append({"split": split, "line": line_no})


def audit_splits(
    split_files: dict[str, Path],
    catalogue_path: Path,
) -> dict[str, Any]:
    bundle = load_v3_catalogue(catalogue_path)

    report: dict[str, Any] = {
        "files": {k: str(v) for k, v in split_files.items()},
        "catalogue_source": str(bundle.path),
        "botocore_version": bundle.botocore_version,
        "counts": {},
        "service_distribution": {},
        "operation_distribution": {},
        "complete_vs_clarification": {},
        "issues": defaultdict(lambda: {"count": 0, "samples": []}),
        "overlap": {},
        "split_ratio": {},
        "passed": False,
    }

    utterances: dict[str, set[str]] = {}
    missing_files: list[str] = []

    for split, path in split_files.items():
        if not path.exists():
            missing_files.append(str(path))
            continue

        service_counts: Counter[str] = Counter()
        operation_counts: Counter[str] = Counter()
        seen: Counter[str] = Counter()
        total = 0
        clar_count = 0

        with path.open("r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                total += 1
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    add_issue(report, "invalid_json_line", split, line_no)
                    continue

                issues, answer, user_text = validate_record(record, bundle)
                for issue in issues:
                    add_issue(report, issue, split, line_no)

                if user_text is not None:
                    seen[user_text] += 1
                if answer is not None and isinstance(answer.get("service"), str):
                    service_counts[answer["service"]] += 1
                    if isinstance(answer.get("operation"), str):
                        operation_counts[f"{answer['service']}.{answer['operation']}"] += 1
                    if answer.get("needs_clarification") is True:
                        clar_count += 1

        report["counts"][split] = total
        report["counts"][f"{split}_duplicate_utterances"] = sum(c - 1 for c in seen.values() if c > 1)
        report["service_distribution"][split] = dict(sorted(service_counts.items()))
        report["operation_distribution"][split] = dict(sorted(operation_counts.items()))
        report["complete_vs_clarification"][split] = {
            "complete": total - clar_count,
            "clarification": clar_count,
        }
        utterances[split] = set(seen)

    if missing_files:
        report["missing_files"] = missing_files

    split_names = [sp for sp in ("train", "valid", "test") if sp in utterances]
    for i, a in enumerate(split_names):
        for b in split_names[i + 1 :]:
            report["overlap"][f"{a}_{b}_exact_overlap"] = len(utterances[a] & utterances[b])

    total_rows = sum(report["counts"].get(sp, 0) for sp in split_names)
    if total_rows > 0:
        report["split_ratio"] = {
            f"{sp}_percent": round(100 * report["counts"].get(sp, 0) / total_rows, 1)
            for sp in split_names
        }

    total_issues = sum(d["count"] for d in report["issues"].values())
    total_dupes = sum(report["counts"].get(f"{sp}_duplicate_utterances", 0) for sp in split_names)
    total_overlap = sum(report["overlap"].values())

    report["passed"] = (
        not missing_files
        and total_rows > 0
        and total_issues == 0
        and total_dupes == 0
        and total_overlap == 0
    )
    report["issues"] = dict(report["issues"])
    return report


def write_markdown_summary(report: dict[str, Any], md_path: Path) -> None:
    lines = [
        "# ShipFlow NL — Dataset Audit Report",
        "",
        f"- **Catalogue Source:** `{report['catalogue_source']}` (Botocore `{report['botocore_version']}`)",
        f"- **Passed:** `{report['passed']}`",
        f"- **Counts:** {report['counts']}",
        f"- **Split Ratio:** {report['split_ratio']}",
        f"- **Complete vs Clarification:** {report['complete_vs_clarification']}",
        f"- **Exact Overlap:** {report['overlap']}",
        f"- **Issues Found:** {len(report['issues'])}",
        "",
        "## Service Distribution",
        "",
    ]
    for sp, dist in report["service_distribution"].items():
        lines.append(f"- **`{sp}`:** {dist}")
    lines += [
        "",
        "## Issues",
        "",
    ]
    if not report["issues"]:
        lines.append("No structural, Botocore, semantic, safety, duplicate, or exact-overlap issues detected.")
    else:
        for name, data in report["issues"].items():
            lines.append(f"- **`{name}`**: {data['count']} occurrences (samples: {data['samples'][:5]})")
    lines.append("")
    md_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = md_path.with_suffix(md_path.suffix + ".tmp")
    tmp_path.write_text("\n".join(lines), encoding="utf-8")
    tmp_path.replace(md_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="V3 Semantic Audit for ShipFlow NL datasets.")
    parser.add_argument("--dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--train", type=Path, default=None)
    parser.add_argument("--valid", type=Path, default=None)
    parser.add_argument("--test", type=Path, default=None)
    parser.add_argument("--catalogue", type=Path, default=DEFAULT_V3_CATALOGUE_PATH)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--md-report", type=Path, default=None)
    args = parser.parse_args()

    split_files = {
        "train": args.train or (args.dir / "train.jsonl"),
        "valid": args.valid or (args.dir / "valid.jsonl"),
        "test": args.test or (args.dir / "test.jsonl"),
    }
    report = audit_splits(split_files, args.catalogue)

    args.report.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = args.report.with_suffix(args.report.suffix + ".tmp")
    tmp_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    tmp_path.replace(args.report)

    if args.md_report is not None:
        write_markdown_summary(report, args.md_report)

    print("Counts:", report["counts"])
    print("Split ratio:", report["split_ratio"])
    print("Exact overlap:", report["overlap"])
    print("Issues found:", len(report["issues"]))
    for name, data in report["issues"].items():
        print(f"  {name}: {data['count']}")
    print("Passed:", report["passed"])
    print("Report saved to:", args.report)
    sys.exit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
