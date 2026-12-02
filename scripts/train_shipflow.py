"""Reproducible MLX-LM training launcher for ShipFlow NL.

Validates the YAML configuration against MLX-LM 0.32.2 fields, verifies
dataset system-prompt parity and split integrity, resolves checkpoint
resumption, and runs or dry-runs `python -m mlx_lm lora` with log capture.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from shipflow_prompts import SHIPFLOW_SYSTEM_PROMPT

DEFAULT_CONFIG_PATH = Path("configs/lora_shipflow_v1.yaml")
DEFAULT_LOG_DIR = Path("logs")

# Exact keys from mlx_lm/lora.py CONFIG_DEFAULTS (v0.32.2)
SUPPORTED_MLX_LM_KEYS = {
    "model",
    "train",
    "fine_tune_type",
    "optimizer",
    "optimizer_config",
    "data",
    "seed",
    "num_layers",
    "batch_size",
    "iters",
    "val_batches",
    "learning_rate",
    "steps_per_report",
    "steps_per_eval",
    "resume_adapter_file",
    "adapter_path",
    "save_every",
    "test",
    "test_batches",
    "max_seq_length",
    "config",
    "grad_checkpoint",
    "grad_accumulation_steps",
    "clear_cache_threshold",
    "lr_schedule",
    "lora_parameters",
    "mask_prompt",
    "report_to",
    "project_name",
    "trust_remote_code",
}

_CKPT_RE = re.compile(r"^(\d+)_adapters\.safetensors$")


def load_yaml_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"Training config {path} must be a YAML mapping")
    unknown = sorted(set(cfg.keys()) - SUPPORTED_MLX_LM_KEYS)
    if unknown:
        raise ValueError(f"Unsupported MLX-LM YAML keys in {path}: {unknown}")
    return cfg


def verify_dataset_preflight(data_dir: Path) -> dict[str, int]:
    if not data_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")
    counts: dict[str, int] = {}
    for split in ("train", "valid", "test"):
        fp = data_dir / f"{split}.jsonl"
        if not fp.exists():
            raise FileNotFoundError(f"Missing dataset split: {fp}")
        n = 0
        with fp.open("r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                rec = json.loads(line)
                msgs = rec.get("messages")
                if not isinstance(msgs, list) or len(msgs) < 3:
                    raise ValueError(f"Invalid messages list in {fp}:{line_no}")
                if msgs[0].get("role") != "system" or msgs[0].get("content") != SHIPFLOW_SYSTEM_PROMPT:
                    raise ValueError(f"Canonical system prompt mismatch in {fp}:{line_no}")
                n += 1
        counts[split] = n
    return counts


def find_latest_checkpoint(adapter_dir: Path) -> Path | None:
    if not adapter_dir.exists():
        return None
    numbered: list[tuple[int, Path]] = []
    for item in adapter_dir.iterdir():
        m = _CKPT_RE.match(item.name)
        if m:
            numbered.append((int(m.group(1)), item))
    if numbered:
        numbered.sort(key=lambda pair: pair[0])
        return numbered[-1][1]
    final_file = adapter_dir / "adapters.safetensors"
    return final_file if final_file.exists() else None


def build_command(
    config_path: Path,
    cfg: dict[str, Any],
    resume_file: Path | None = None,
    smoke_test: bool = False,
    iters_override: int | None = None,
) -> list[str]:
    cmd = [sys.executable, "-m", "mlx_lm", "lora", "-c", str(config_path)]
    if resume_file is not None:
        cmd.extend(["--resume-adapter-file", str(resume_file)])
    if smoke_test:
        cmd.extend(["--iters", "10", "--steps-per-report", "1", "--steps-per-eval", "10", "--save-every", "10"])
    elif iters_override is not None:
        cmd.extend(["--iters", str(iters_override)])
    return cmd


def main() -> None:
    parser = argparse.ArgumentParser(description="ShipFlow NL reproducible MLX-LM LoRA training launcher.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--resume-latest", action="store_true", help="Resume from highest numbered *_adapters.safetensors checkpoint.")
    parser.add_argument("--resume-file", type=Path, default=None, help="Explicit adapter checkpoint path to resume from.")
    parser.add_argument("--iters", type=int, default=None, help="Override iteration count.")
    parser.add_argument("--smoke-test", action="store_true", help="Run a short 10-step smoke training check.")
    parser.add_argument("--log-dir", type=Path, default=DEFAULT_LOG_DIR)
    parser.add_argument("--execute", action="store_true", help="Execute training (defaults to preflight dry-run if omitted).")
    args = parser.parse_args()

    cfg = load_yaml_config(args.config)
    data_dir = Path(cfg["data"])
    adapter_dir = Path(cfg["adapter_path"])
    adapter_dir.mkdir(parents=True, exist_ok=True)
    args.log_dir.mkdir(parents=True, exist_ok=True)

    counts = verify_dataset_preflight(data_dir)

    resume_file = args.resume_file
    if args.resume_latest and resume_file is None:
        resume_file = find_latest_checkpoint(adapter_dir)
    if resume_file is not None and not resume_file.exists():
        raise FileNotFoundError(f"Requested resume checkpoint does not exist: {resume_file}")

    cmd = build_command(
        config_path=args.config,
        cfg=cfg,
        resume_file=resume_file,
        smoke_test=args.smoke_test,
        iters_override=args.iters,
    )

    preflight = {
        "config": str(args.config),
        "model": cfg["model"],
        "data_dir": str(data_dir),
        "split_counts": counts,
        "adapter_path": str(adapter_dir),
        "resume_adapter_file": str(resume_file) if resume_file else None,
        "command": cmd,
        "mode": "execute" if args.execute else "dry_run",
    }
    print(json.dumps(preflight, indent=2))

    if not args.execute:
        return

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    log_file = args.log_dir / f"shipflow_train_{ts}.log"
    env = os.environ.copy()
    env.setdefault("TOKENIZERS_PARALLELISM", "true")

    with log_file.open("w", encoding="utf-8") as lf:
        lf.write(f"# Command: {' '.join(cmd)}\n")
        lf.write(f"# Started: {ts}\n\n")
        lf.flush()
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            lf.write(line)
        rc = proc.wait()

    print(f"Training finished with exit code {rc}. Log saved to {log_file}")
    sys.exit(rc)


if __name__ == "__main__":
    main()
