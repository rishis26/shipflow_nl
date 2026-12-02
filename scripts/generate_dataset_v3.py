from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from catalogue_loader import (
    DEFAULT_V3_CATALOGUE_PATH,
    CatalogueBundle,
    load_v3_catalogue,
)
from example_templates import (
    GeneratedExample,
    generate_examples_for_op,
    verify_all_ready_ops_covered,
)
from semantic_validator import validate_assistant_payload, validate_record

DEFAULT_SEED = 42
PILOT_DIR = Path("data/archive/full_v2_pilot")
PILOT_REPORT_JSON = Path("reports/dataset/full_v2_pilot_quality_report.json")
PILOT_REPORT_MD = Path("reports/dataset/full_v2_pilot_quality_report.md")

FINAL_DIR = Path("data/processed/full_v2_final")
FINAL_QUALITY_JSON = Path("reports/dataset/full_v2_final_quality_report.json")
FINAL_QUALITY_MD = Path("reports/dataset/full_v2_final_quality_report.md")
FINAL_DISTRIBUTION_JSON = Path("reports/dataset/full_v2_final_distribution.json")
FINAL_LEAKAGE_JSON = Path("reports/dataset/full_v2_final_leakage_report.json")

# Exact integer split of V3 catalogue suggested_examples (300 or 120, both multiples of 60):
# 70% train (210 / 84), 20% valid (60 / 24), 10% test (30 / 12) => 9,492 + 2,712 + 1,356 = 13,560.
FINAL_SPLIT_RATIOS = {"train": 0.70, "valid": 0.20, "test": 0.10}
EXPECTED_FINAL_TOTAL = 13560

_PH_PATTERN = re.compile(
    r"(?:i|vol|sg|vpc|subnet|ami|snap)-example-[a-z]+-\d+"
    r"|example-(?:bucket|fn|db|dbsnap|user|role|sg)-[a-z]+-\d+"
    r"|rds:example-db-[a-z]+-\d+-\d{4}-\d{2}-\d{2}"
    r"|arn:aws:sqs:[a-z0-9-]+:000000000000:example-queue-[a-z]+-\d+"
    r"|logs/example-[a-z]+-\d+\.json"
    r"|example-ver-[a-z]+-\d+"
    r"|MFA-EXAMPLE-\d+\s+\d+"
    r"|/(?:teams|dept|eng|orgs|apps|workloads|platform|services|policies|custom|boundaries)/[a-z]+-\d+/"
    r"|\b(?:us|eu|ap)-[a-z]+-\d\b"
    r"|\b\d+\b"
)


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(text, encoding="utf-8")
    tmp_path.replace(path)


def atomic_write_jsonl(path: Path, examples: list[GeneratedExample]) -> None:
    lines = []
    for ex in examples:
        rec = {
            "messages": [
                {"role": "user", "content": ex.user_text},
                {"role": "assistant", "content": json.dumps(ex.answer, ensure_ascii=False)},
            ]
        }
        lines.append(json.dumps(rec, ensure_ascii=False))
    atomic_write_text(path, "\n".join(lines) + ("\n" if lines else ""))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _skeletonize(text: str) -> str:
    s = _PH_PATTERN.sub("<PH>", text.lower())
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _fourgrams(text: str) -> set[tuple[str, ...]]:
    toks = _skeletonize(text).split()
    if len(toks) < 4:
        return {tuple(toks)} if toks else set()
    return {tuple(toks[i : i + 4]) for i in range(len(toks) - 3)}


def _word_tokens(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]+", _skeletonize(text)) if w != "ph" and len(w) > 2}


def compute_leakage_metrics(
    by_split: dict[str, list[GeneratedExample]],
) -> dict[str, Any]:
    texts = {sp: {ex.user_text for ex in exs} for sp, exs in by_split.items()}
    tpls = {sp: {ex.template_id for ex in exs} for sp, exs in by_split.items()}
    skels = {sp: {_skeletonize(ex.user_text) for ex in exs} for sp, exs in by_split.items()}
    grams = {
        sp: set().union(*(_fourgrams(ex.user_text) for ex in exs)) if exs else set()
        for sp, exs in by_split.items()
    }
    vocab = {
        sp: set().union(*(_word_tokens(ex.user_text) for ex in exs)) if exs else set()
        for sp, exs in by_split.items()
    }

    def jaccard(a: set[Any], b: set[Any]) -> float:
        if not a and not b:
            return 0.0
        return round(len(a & b) / len(a | b), 4)

    return {
        "exact_utterance_overlap": {
            "train_valid": len(texts["train"] & texts["valid"]),
            "train_test": len(texts["train"] & texts["test"]),
            "valid_test": len(texts["valid"] & texts["test"]),
        },
        "template_id_overlap": {
            "train_valid": len(tpls["train"] & tpls["valid"]),
            "train_test": len(tpls["train"] & tpls["test"]),
            "valid_test": len(tpls["valid"] & tpls["test"]),
        },
        "normalized_skeleton_overlap": {
            "train_valid": len(skels["train"] & skels["valid"]),
            "train_test": len(skels["train"] & skels["test"]),
            "valid_test": len(skels["valid"] & skels["test"]),
        },
        "skeleton_4gram_jaccard": {
            "train_valid": jaccard(grams["train"], grams["valid"]),
            "train_test": jaccard(grams["train"], grams["test"]),
            "valid_test": jaccard(grams["valid"], grams["test"]),
        },
        "domain_vocab_jaccard": {
            "train_valid": jaccard(vocab["train"], vocab["valid"]),
            "train_test": jaccard(vocab["train"], vocab["test"]),
            "valid_test": jaccard(vocab["valid"], vocab["test"]),
        },
    }


def summarize_split(examples: list[GeneratedExample]) -> dict[str, Any]:
    svc_counts = Counter(ex.answer["service"] for ex in examples)
    op_counts = Counter(ex.operation_key for ex in examples)
    clar_count = sum(1 for ex in examples if ex.answer["needs_clarification"])
    return {
        "rows": len(examples),
        "complete_rows": len(examples) - clar_count,
        "clarification_rows": clar_count,
        "distinct_operations": len(op_counts),
        "distinct_templates": len({ex.template_id for ex in examples}),
        "services": dict(sorted(svc_counts.items())),
        "operations": dict(sorted(op_counts.items())),
    }


def validate_written_files(
    paths: dict[str, Path],
    bundle: CatalogueBundle,
) -> dict[str, Any]:
    failures: list[dict[str, Any]] = []
    rows_checked = 0
    for split, path in paths.items():
        with path.open("r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                rows_checked += 1
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError as exc:
                    failures.append({"split": split, "line": line_no, "issues": [f"json_error:{exc}"]})
                    continue
                issues, _, _ = validate_record(rec, bundle)
                if issues:
                    failures.append({"split": split, "line": line_no, "issues": issues})
    return {
        "rows_checked": rows_checked,
        "failure_count": len(failures),
        "failures": failures[:50],
        "passed": len(failures) == 0,
    }


def compute_final_per_op_targets(bundle: CatalogueBundle) -> dict[str, dict[str, int]]:
    targets: dict[str, dict[str, int]] = {"train": {}, "valid": {}, "test": {}}
    total_sum = 0
    for op in bundle.ready_operations:
        op_key = f"{op['service']}.{op['operation']}"
        sugg = op["suggested_examples"]
        tr = round(sugg * FINAL_SPLIT_RATIOS["train"])
        va = round(sugg * FINAL_SPLIT_RATIOS["valid"])
        te = sugg - tr - va
        assert tr + va + te == sugg, f"Split rounding error on {op_key}"
        targets["train"][op_key] = tr
        targets["valid"][op_key] = va
        targets["test"][op_key] = te
        total_sum += sugg
    if total_sum != EXPECTED_FINAL_TOTAL:
        raise RuntimeError(f"Expected ready suggested_examples total {EXPECTED_FINAL_TOTAL}, got {total_sum}")
    return targets


def generate_dataset(
    *,
    bundle: CatalogueBundle,
    seed: int,
    targets_by_split: dict[str, dict[str, int]],
    out_dir: Path,
) -> tuple[dict[str, list[GeneratedExample]], dict[str, Path], list[dict[str, Any]]]:
    rng = random.Random(seed)
    seen_utterances: set[str] = set()
    by_split: dict[str, list[GeneratedExample]] = {"train": [], "valid": [], "test": []}
    rejected: list[dict[str, Any]] = []

    for split in ("train", "valid", "test"):
        for op_meta in bundle.ready_operations:
            op_key = f"{op_meta['service']}.{op_meta['operation']}"
            target = targets_by_split[split][op_key]
            candidates = generate_examples_for_op(op_meta, split, target, rng, seen_utterances)
            accepted_for_op = 0
            for ex in candidates:
                issues = validate_assistant_payload(ex.answer, bundle, user_text=ex.user_text)
                if issues:
                    rejected.append(
                        {
                            "split": split,
                            "operation": op_key,
                            "template_id": ex.template_id,
                            "issues": issues,
                        }
                    )
                    continue
                by_split[split].append(ex)
                accepted_for_op += 1
            if accepted_for_op < target:
                rejected.append(
                    {
                        "split": split,
                        "operation": op_key,
                        "template_id": "<shortfall>",
                        "issues": [f"generated_{accepted_for_op}_lt_target_{target}"],
                    }
                )
        rng.shuffle(by_split[split])

    paths = {
        "train": out_dir / "train.jsonl",
        "valid": out_dir / "valid.jsonl",
        "test": out_dir / "test.jsonl",
    }
    for split, path in paths.items():
        atomic_write_jsonl(path, by_split[split])

    return by_split, paths, rejected


def write_quality_markdown(report: dict[str, Any], md_path: Path, title: str) -> None:
    t = report["totals"]
    leak = report["leakage_checks"]
    val = report["file_validation"]
    lines = [
        f"# {title}",
        "",
        f"- **Catalogue Source:** `{report['catalogue_source']}` (Botocore `{report['botocore_version']}`, Python `{report['python_version']}`)",
        f"- **Seed:** `{report['seed']}`",
        f"- **Ready Operations Covered:** {t['ready_operations_covered']} / {t['ready_operations_expected']} (Deferred excluded: {t['deferred_operations_excluded']})",
        f"- **Total Examples Generated:** **{t['total_examples']}** (`train`: {report['splits']['train']['rows']}, `valid`: {report['splits']['valid']['rows']}, `test`: {report['splits']['test']['rows']})",
        f"- **Complete vs Clarification:** **{t['complete_examples']}** complete / **{t['clarification_examples']}** clarification",
        f"- **Validation Passed:** `{report['passed']}` ({val['rows_checked']} rows checked, {val['failure_count']} file errors, {len(report['rejected_during_generation'])} generation rejections)",
        "",
        "## SHA-256 Checksums",
        "",
    ]
    for sp, digest in report.get("sha256", {}).items():
        lines.append(f"- `{sp}` (`{report['outputs'][sp]}`): `{digest}`")
    lines += [
        "",
        "## Split Summary",
        "",
        "| Split | Rows | Complete | Clarification | Distinct Ops | Distinct Templates |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for sp in ("train", "valid", "test"):
        s = report["splits"][sp]
        lines.append(
            f"| `{sp}` | {s['rows']} | {s['complete_rows']} | {s['clarification_rows']} | {s['distinct_operations']} | {s['distinct_templates']} |"
        )
    lines += [
        "",
        "## Leakage Checks",
        "",
        f"- **Exact Utterance Overlap:** {leak['exact_utterance_overlap']}",
        f"- **Template ID Overlap:** {leak['template_id_overlap']}",
        f"- **Normalized Skeleton Overlap:** {leak['normalized_skeleton_overlap']}",
        f"- **Skeleton 4-gram Jaccard:** {leak['skeleton_4gram_jaccard']}",
        f"- **Domain Vocab Jaccard:** {leak['domain_vocab_jaccard']}",
        "",
        "## Service Distribution",
        "",
    ]
    for sp in ("train", "valid", "test"):
        lines.append(f"- **`{sp}`:** {report['splits'][sp]['services']}")
    lines += [
        "",
        "## Per-Operation Coverage",
        "",
        "| Operation | Train | Valid | Test | Total |",
        "|---|---:|---:|---:|---:|",
    ]
    for op_key in sorted(report["per_operation_totals"]):
        tr = report["splits"]["train"]["operations"].get(op_key, 0)
        va = report["splits"]["valid"]["operations"].get(op_key, 0)
        te = report["splits"]["test"]["operations"].get(op_key, 0)
        lines.append(f"| `{op_key}` | {tr} | {va} | {te} | {tr + va + te} |")
    lines.append("")
    atomic_write_text(md_path, "\n".join(lines))


def run_generation(
    *,
    mode: str,
    catalogue_path: Path,
    out_dir: Path,
    seed: int,
    targets_by_split: dict[str, dict[str, int]],
    expected_total: int,
    write_reports: bool = True,
) -> dict[str, Any]:
    bundle = load_v3_catalogue(catalogue_path)
    verify_all_ready_ops_covered(bundle)

    by_split, paths, rejected = generate_dataset(
        bundle=bundle,
        seed=seed,
        targets_by_split=targets_by_split,
        out_dir=out_dir,
    )
    file_val = validate_written_files(paths, bundle)
    leakage = compute_leakage_metrics(by_split)
    checksums = {sp: sha256_file(p) for sp, p in paths.items()}

    split_summaries = {sp: summarize_split(exs) for sp, exs in by_split.items()}
    per_op_totals = {
        f"{op['service']}.{op['operation']}": sum(
            split_summaries[sp]["operations"].get(f"{op['service']}.{op['operation']}", 0)
            for sp in ("train", "valid", "test")
        )
        for op in bundle.ready_operations
    }

    total_rows = sum(s["rows"] for s in split_summaries.values())
    total_clar = sum(s["clarification_rows"] for s in split_summaries.values())
    total_comp = sum(s["complete_rows"] for s in split_summaries.values())

    all_ready_covered = all(
        all(split_summaries[sp]["operations"].get(k, 0) == targets_by_split[sp][k] for sp in ("train", "valid", "test"))
        for k in bundle.ready_by_name
    )
    zero_exact_overlap = all(v == 0 for v in leakage["exact_utterance_overlap"].values())
    zero_tpl_overlap = all(v == 0 for v in leakage["template_id_overlap"].values())
    zero_skel_overlap = all(v == 0 for v in leakage["normalized_skeleton_overlap"].values())
    passed = (
        file_val["passed"]
        and len(rejected) == 0
        and total_rows == expected_total
        and all_ready_covered
        and zero_exact_overlap
        and zero_tpl_overlap
        and zero_skel_overlap
    )

    report = {
        "mode": mode,
        "passed": passed,
        "catalogue_source": str(bundle.path),
        "botocore_version": bundle.botocore_version,
        "python_version": platform.python_version(),
        "seed": seed,
        "split_policy": FINAL_SPLIT_RATIOS if mode == "final" else "fixed_pilot",
        "outputs": {k: str(v) for k, v in paths.items()},
        "sha256": checksums,
        "totals": {
            "total_examples": total_rows,
            "expected_examples": expected_total,
            "complete_examples": total_comp,
            "clarification_examples": total_clar,
            "ready_operations_expected": len(bundle.ready_operations),
            "ready_operations_covered": sum(1 for v in per_op_totals.values() if v > 0),
            "deferred_operations_excluded": len(bundle.deferred_operations),
            "all_ready_targets_met": all_ready_covered,
        },
        "splits": split_summaries,
        "per_operation_totals": per_op_totals,
        "leakage_checks": leakage,
        "rejected_during_generation": rejected,
        "file_validation": file_val,
    }

    if write_reports:
        if mode == "pilot":
            atomic_write_text(PILOT_REPORT_JSON, json.dumps(report, indent=2) + "\n")
            write_quality_markdown(report, PILOT_REPORT_MD, "ShipFlow NL — Full v2 Pilot Dataset Quality Report")
        else:
            atomic_write_text(FINAL_QUALITY_JSON, json.dumps(report, indent=2) + "\n")
            write_quality_markdown(report, FINAL_QUALITY_MD, "ShipFlow NL — Full v2 Final Dataset Quality Report")
            dist_payload = {
                "catalogue_source": str(bundle.path),
                "botocore_version": bundle.botocore_version,
                "seed": seed,
                "split_policy": FINAL_SPLIT_RATIOS,
                "total_examples": total_rows,
                "complete_examples": total_comp,
                "clarification_examples": total_clar,
                "splits": {
                    sp: {
                        "rows": split_summaries[sp]["rows"],
                        "share_percent": round(100.0 * split_summaries[sp]["rows"] / total_rows, 2),
                        "complete_rows": split_summaries[sp]["complete_rows"],
                        "clarification_rows": split_summaries[sp]["clarification_rows"],
                        "services": split_summaries[sp]["services"],
                        "operations": split_summaries[sp]["operations"],
                    }
                    for sp in ("train", "valid", "test")
                },
                "per_operation_totals": per_op_totals,
            }
            atomic_write_text(FINAL_DISTRIBUTION_JSON, json.dumps(dist_payload, indent=2) + "\n")
            leak_payload = {
                "catalogue_source": str(bundle.path),
                "seed": seed,
                "outputs": report["outputs"],
                "leakage_checks": leakage,
                "distinct_templates_per_split": {sp: split_summaries[sp]["distinct_templates"] for sp in ("train", "valid", "test")},
                "passed": zero_exact_overlap and zero_tpl_overlap and zero_skel_overlap,
            }
            atomic_write_text(FINAL_LEAKAGE_JSON, json.dumps(leak_payload, indent=2) + "\n")

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="ShipFlow NL V3 Catalogue-Driven Dataset Generator")
    parser.add_argument("--catalogue", type=Path, default=DEFAULT_V3_CATALOGUE_PATH)
    parser.add_argument("--pilot", action="store_true", help="Generate pilot dataset under data/archive/full_v2_pilot/")
    parser.add_argument("--full", action="store_true", help="Generate full 13,560-example dataset under data/processed/full_v2_final/")
    parser.add_argument("--confirm-full", action="store_true", help="Explicit confirmation flag required for full generation.")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--train-per-op", type=int, default=8)
    parser.add_argument("--valid-per-op", type=int, default=3)
    parser.add_argument("--test-per-op", type=int, default=2)
    parser.add_argument("--no-reports", action="store_true", help="Skip writing reports/ files (useful for staging determinism tests).")
    args = parser.parse_args()

    bundle = load_v3_catalogue(args.catalogue)

    if args.pilot:
        out_dir = args.out_dir or PILOT_DIR
        targets = {
            "train": {f"{o['service']}.{o['operation']}": args.train_per_op for o in bundle.ready_operations},
            "valid": {f"{o['service']}.{o['operation']}": args.valid_per_op for o in bundle.ready_operations},
            "test": {f"{o['service']}.{o['operation']}": args.test_per_op for o in bundle.ready_operations},
        }
        exp = 50 * (args.train_per_op + args.valid_per_op + args.test_per_op)
        report = run_generation(
            mode="pilot",
            catalogue_path=args.catalogue,
            out_dir=out_dir,
            seed=args.seed,
            targets_by_split=targets,
            expected_total=exp,
            write_reports=not args.no_reports,
        )
    elif args.full:
        if not args.confirm_full:
            print("Refusing full generation without --confirm-full.", file=sys.stderr)
            sys.exit(2)
        out_dir = args.out_dir or FINAL_DIR
        targets = compute_final_per_op_targets(bundle)
        report = run_generation(
            mode="final",
            catalogue_path=args.catalogue,
            out_dir=out_dir,
            seed=args.seed,
            targets_by_split=targets,
            expected_total=EXPECTED_FINAL_TOTAL,
            write_reports=not args.no_reports,
        )
    else:
        print("Specify either --pilot or --full --confirm-full.", file=sys.stderr)
        sys.exit(2)

    print(
        f"Generated ({report['mode']}): {report['totals']['total_examples']}/{report['totals']['expected_examples']} rows "
        f"(train={report['splits']['train']['rows']}, valid={report['splits']['valid']['rows']}, test={report['splits']['test']['rows']})"
    )
    print(
        f"Complete={report['totals']['complete_examples']} | Clarification={report['totals']['clarification_examples']} | "
        f"Ready ops={report['totals']['ready_operations_covered']}/50"
    )
    print(f"Rejections={len(report['rejected_during_generation'])} | File failures={report['file_validation']['failure_count']} | Passed={report['passed']}")
    sys.exit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
