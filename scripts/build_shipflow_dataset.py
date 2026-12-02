"""Build the complete, balanced ShipFlow NL training dataset (shipflow_v3_1).

Preserves all 13,560 records from data/processed/full_v2_final/ unmodified in
their original splits while adding canonical SHIPFLOW_SYSTEM_PROMPT conditioning
and split-disjoint behavioural, educational, CLI, guidance, refusal, ambiguity,
multi-turn, and safety examples.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

from catalogue_loader import DEFAULT_V3_CATALOGUE_PATH, load_v3_catalogue
from semantic_validator import validate_assistant_payload
from shipflow_behaviours import BehaviourExample, build_behavioural_examples
from shipflow_prompts import (
    SHIPFLOW_PROMPT_VERSION,
    SHIPFLOW_SYSTEM_PROMPT,
    parse_json_assistant_output,
    prepend_system_prompt,
)

SOURCE_FINAL_DIR = Path("data/processed/full_v2_final")
TARGET_DATASET_DIR = Path("data/processed/shipflow_v3_1")
MODEL_ID = "mlx-community/Qwen2.5-1.5B-Instruct-4bit"
MAX_SEQ_LENGTH = 512

_NORM_RE = re.compile(
    r"(?:i|vol|sg|vpc|subnet|ami|snap)-example-[a-z]+-\d+"
    r"|example-(?:bucket|fn|db|dbsnap|user|role|sg|pol)-[a-z]+-\d+"
    r"|arn:aws:[a-z0-9-]+:[a-z0-9-]*:\d{12}:[^\s'\"]+"
    r"|logs/example-[a-z]+-\d+\.json"
    r"|\b(?:us|eu|ap|ca)-[a-z]+-\d\b"
    r"|\b\d+\b"
)


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", _NORM_RE.sub("<VAR>", text.lower())).strip()


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_dataset(
    source_dir: Path = SOURCE_FINAL_DIR,
    target_dir: Path = TARGET_DATASET_DIR,
    catalogue_path: Path = DEFAULT_V3_CATALOGUE_PATH,
    seed: int = 42,
) -> dict[str, Any]:
    bundle = load_v3_catalogue(catalogue_path)
    behaviours_by_split = build_behavioural_examples(bundle, seed=seed)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)

    splits = ("train", "valid", "test")
    rng = random.Random(seed)

    rows_by_split: dict[str, list[dict[str, Any]]] = {}
    meta_by_split: dict[str, list[dict[str, Any]]] = {}

    user_sets: dict[str, set[str]] = {s: set() for s in splits}
    conv_sets: dict[str, set[str]] = {s: set() for s in splits}
    beh_topic_sets: dict[str, set[str]] = {s: set() for s in splits}
    beh_template_sets: dict[str, set[str]] = {s: set() for s in splits}
    beh_skel_sets: dict[str, set[str]] = {s: set() for s in splits}

    token_lengths: list[int] = []
    mask_mismatches = 0
    over_max_seq = 0
    json_turns_validated = 0

    for split in splits:
        src_file = source_dir / f"{split}.jsonl"
        combined: list[tuple[dict[str, Any], dict[str, Any]]] = []

        # 1. Load preserved full_v2_final rows read-only and prepend canonical system prompt
        with src_file.open("r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                rec = json.loads(line)
                msgs = prepend_system_prompt(rec["messages"])
                ans_obj = parse_json_assistant_output(msgs[-1]["content"])
                assert ans_obj is not None, f"Expected JSON in {src_file} line {idx + 1}"
                issues = validate_assistant_payload(ans_obj, bundle)
                assert not issues, f"Source semantic error in {src_file} line {idx + 1}: {issues}"
                cat = "nl_to_json_clarification" if ans_obj["needs_clarification"] else "nl_to_json_complete"
                item_meta = {
                    "category": cat,
                    "source": "full_v2_final",
                    "service": ans_obj["service"],
                    "operation": ans_obj["operation"],
                    "is_multiturn": False,
                }
                combined.append(({"messages": msgs}, item_meta))

        # 2. Add new split-disjoint behavioural + multi-turn examples
        b_list: list[BehaviourExample] = behaviours_by_split[split]
        for b in b_list:
            beh_topic_sets[split].add(b.topic_key)
            beh_template_sets[split].add(b.template_id)
            beh_skel_sets[split].add(" || ".join(_normalize_text(m["content"]) for m in b.messages if m["role"] == "user"))
            combined.append(
                (
                    {"messages": b.messages},
                    {
                        "category": b.category,
                        "source": "shipflow_behaviours",
                        "template_id": b.template_id,
                        "topic_key": b.topic_key,
                        "is_multiturn": len([m for m in b.messages if m["role"] == "user"]) > 1,
                        "expected_json_turns": b.expected_json_turns,
                    },
                )
            )

        rng.shuffle(combined)
        rows_by_split[split] = [pair[0] for pair in combined]
        meta_by_split[split] = [pair[1] for pair in combined]

        # 3. Validate every assembled row: structure, Botocore JSON turns, tokens, mask_prompt
        for r_idx, rec in enumerate(rows_by_split[split]):
            msgs = rec["messages"]
            assert msgs[0]["role"] == "system" and msgs[0]["content"] == SHIPFLOW_SYSTEM_PROMPT
            assert msgs[-1]["role"] == "assistant"
            roles = [m["role"] for m in msgs[1:]]
            assert len(roles) >= 2 and len(roles) % 2 == 0
            for t_i, role in enumerate(roles):
                expected_role = "user" if t_i % 2 == 0 else "assistant"
                assert role == expected_role, f"Bad turn ordering in {split}[{r_idx}]: {roles}"
                assert msgs[1 + t_i]["content"].strip(), f"Empty content in {split}[{r_idx}]"

            for m in msgs:
                if m["role"] == "assistant":
                    parsed = parse_json_assistant_output(m["content"])
                    if parsed is not None:
                        issues = validate_assistant_payload(parsed, bundle)
                        assert not issues, f"Validation failed in {split}[{r_idx}]: {issues}"
                        json_turns_validated += 1

            user_concat = " || ".join(m["content"] for m in msgs if m["role"] == "user")
            conv_canon = json.dumps(msgs[1:], sort_keys=True, ensure_ascii=False)
            user_sets[split].add(user_concat)
            conv_sets[split].add(conv_canon)

            full_ids = tokenizer.apply_chat_template(msgs, return_dict=False)
            prefix_ids = tokenizer.apply_chat_template(msgs[:-1], add_generation_prompt=True, return_dict=False)
            token_lengths.append(len(full_ids))
            if len(full_ids) > MAX_SEQ_LENGTH:
                over_max_seq += 1
            if full_ids[: len(prefix_ids)] != prefix_ids:
                mask_mismatches += 1

    # 4. Cross-split leakage assertions
    leakage = {}
    for a, b in (("train", "valid"), ("train", "test"), ("valid", "test")):
        u_ov = len(user_sets[a] & user_sets[b])
        c_ov = len(conv_sets[a] & conv_sets[b])
        t_ov = len(beh_template_sets[a] & beh_template_sets[b])
        k_ov = len(beh_topic_sets[a] & beh_topic_sets[b])
        s_ov = len(beh_skel_sets[a] & beh_skel_sets[b])
        leakage[f"{a}_{b}"] = {
            "exact_user_overlap": u_ov,
            "exact_conversation_overlap": c_ov,
            "behaviour_template_id_overlap": t_ov,
            "behaviour_topic_overlap": k_ov,
            "behaviour_normalized_skeleton_overlap": s_ov,
        }
        assert u_ov == 0 and c_ov == 0 and t_ov == 0 and k_ov == 0 and s_ov == 0, (
            f"Leakage detected between {a} and {b}: {leakage[f'{a}_{b}']}"
        )

    assert over_max_seq == 0, f"{over_max_seq} examples exceed max_seq_length={MAX_SEQ_LENGTH}"
    assert mask_mismatches == 0, f"{mask_mismatches} mask_prompt prefix alignment mismatches"

    # 5. Write splits & sidecar manifest
    target_dir.mkdir(parents=True, exist_ok=True)
    outputs_info: dict[str, Any] = {}
    cat_counts_total: Counter[str] = Counter()
    cat_counts_by_split: dict[str, dict[str, int]] = {}

    for split in splits:
        out_path = target_dir / f"{split}.jsonl"
        lines = [json.dumps(rec, ensure_ascii=False) for rec in rows_by_split[split]]
        _atomic_write_text(out_path, "\n".join(lines) + "\n")
        c = Counter(m["category"] for m in meta_by_split[split])
        cat_counts_total.update(c)
        cat_counts_by_split[split] = dict(sorted(c.items()))
        outputs_info[split] = {
            "path": str(out_path),
            "rows": len(lines),
            "size_bytes": out_path.stat().st_size,
            "sha256": _sha256(out_path),
        }

    total_rows = sum(info["rows"] for info in outputs_info.values())
    sorted_lens = sorted(token_lengths)
    token_stats = {
        "measured_across_examples": len(sorted_lens),
        "min_tokens": sorted_lens[0],
        "median_tokens": sorted_lens[len(sorted_lens) // 2],
        "p95_tokens": sorted_lens[int(0.95 * (len(sorted_lens) - 1))],
        "p99_tokens": sorted_lens[int(0.99 * (len(sorted_lens) - 1))],
        "max_tokens": sorted_lens[-1],
        "examples_exceeding_512_tokens": over_max_seq,
        "mask_prompt_prefix_mismatches": mask_mismatches,
    }

    manifest = {
        "dataset_version": "shipflow_v3_1",
        "prompt_version": SHIPFLOW_PROMPT_VERSION,
        "system_prompt_sha256": hashlib.sha256(SHIPFLOW_SYSTEM_PROMPT.encode("utf-8")).hexdigest(),
        "source_final_dir": str(source_dir),
        "catalogue_source": str(catalogue_path),
        "botocore_version": bundle.botocore_version,
        "seed": seed,
        "totals": {
            "total_examples": total_rows,
            "original_preserved_examples": 13560,
            "new_behavioural_examples": total_rows - 13560,
            "json_turns_validated": json_turns_validated,
        },
        "category_counts_total": dict(sorted(cat_counts_total.items())),
        "category_counts_by_split": cat_counts_by_split,
        "outputs": outputs_info,
        "leakage_checks": leakage,
        "token_stats": token_stats,
        "test_metadata": meta_by_split["test"],
    }
    _atomic_write_text(target_dir / "manifest.json", json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build ShipFlow NL v3.1 complete training dataset.")
    parser.add_argument("--source-dir", type=Path, default=SOURCE_FINAL_DIR)
    parser.add_argument("--target-dir", type=Path, default=TARGET_DATASET_DIR)
    parser.add_argument("--catalogue", type=Path, default=DEFAULT_V3_CATALOGUE_PATH)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    manifest = build_dataset(
        source_dir=args.source_dir,
        target_dir=args.target_dir,
        catalogue_path=args.catalogue,
        seed=args.seed,
    )
    print("Built dataset:", manifest["dataset_version"])
    print("Totals:", manifest["totals"])
    print("Categories total:", manifest["category_counts_total"])
    print("Outputs:", {k: v["rows"] for k, v in manifest["outputs"].items()})
    print("Token stats:", manifest["token_stats"])
    print("Leakage checks passed:", all(v == 0 for d in manifest["leakage_checks"].values() for v in d.values()))


if __name__ == "__main__":
    main()
