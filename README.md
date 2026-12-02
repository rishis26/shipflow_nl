<div align="center">

# ShipFlow NL

**Local-First Natural-Language-to-AWS Assistant Built for Apple Silicon (`MLX`) and Verified Against Botocore Specifications**

[![Python](https://img.shields.io/badge/Python-3.11.15-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Apple Silicon](https://img.shields.io/badge/Apple_Silicon-M1_8GB_MLX_0.32.5-000000?style=for-the-badge&logo=apple&logoColor=white)](https://github.com/ml-explore/mlx)
[![MLX-LM](https://img.shields.io/badge/MLX--LM-0.32.2-1F2937?style=for-the-badge&logo=apple&logoColor=white)](https://github.com/ml-explore/mlx-lm)
[![Botocore](https://img.shields.io/badge/Botocore-1.44.16-FF9900?style=for-the-badge&logo=icloud&logoColor=white)](https://github.com/boto/botocore)
[![YAML](https://img.shields.io/badge/Config-LoRA_4--bit-CB171E?style=for-the-badge&logo=yaml&logoColor=white)](configs/lora_shipflow_v1.yaml)

[Architecture](#architecture) | [Capabilities](#core-product-identity) | [Catalogue](#aws-operation-catalogue) | [Dataset](#dataset-architecture) | [Training](#mlx-lm-training-on-apple-m1-8-gb) | [Evaluation](#12-dimension-functional-evaluation) | [Quickstart](#quickstart)

</div>

---

## Overview

**ShipFlow NL** is a specialized, domain-restricted AWS engineering assistant powered by a locally fine-tuned `mlx-community/Qwen2.5-1.5B-Instruct-4bit` adapter running on Apple Silicon (`MLX` / Metal GPU).

Unlike general-purpose chatbots that hallucinate CLI flags, emit unsafe shell commands, or guess missing infrastructure identifiers, ShipFlow enforces a strict architectural boundary between **natural-language understanding** and **AWS SDK execution**:

- **Zero Shell Execution:** The model never generates or executes arbitrary shell commands.
- **Untrusted Model Output Boundary:** Actionable requests compile into a strict 7-key JSON schema treated purely as untrusted candidate intent.
- **Deterministic Validation & Safety Gate:** Every JSON payload must pass 14 structural, Botocore `1.44.16`, clarification, safety-exclusion, and approval-tier checks in Python before execution preview or approval.
- **Strict AWS Focus:** Off-topic requests are declined briefly and redirected to AWS concepts, CLI guidance, or AWS operations.

---

## Architecture

<p align="center">
  <img src="docs/architecture.svg" alt="ShipFlow NL Architecture" width="100%" />
</p>

---

## Core Product Identity

ShipFlow NL is trained and evaluated around five non-negotiable operational responsibilities defined in [shipflow_prompts.py](scripts/shipflow_prompts.py):

| Domain                 | Behaviour Requirement                                                                                                                                        | Enforcement Mechanism                                                                                  |
| :--------------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------- | :----------------------------------------------------------------------------------------------------- |
| **AWS Education**      | Explain AWS services, architecture concepts, and verified AWS CLI v2 usage concisely                                                                         | Grounded concept and CLI templates across all 50 ready operations                                      |
| **Task Guidance**      | Provide direct step-by-step instructions, required prerequisites, and next relevant tasks                                                                    | Actionable instructional splits partitioned without leakage                                            |
| **Request Parsing**    | Translate AWS requests into exact 7-key JSON (`service`, `operation`, `region`, `params`, `needs_clarification`, `missing_fields`, `clarification_question`) | 13,693 JSON assistant turns validated against Botocore `1.44.16`                                       |
| **Domain Restriction** | Briefly decline unrelated requests without general conversation and redirect to AWS                                                                          | Split-disjoint `domain_rejection` corpus verified in evaluation                                        |
| **Execution Safety**   | Require explicit confirmation on destructive/permission operations, redact secrets, never invent identifiers                                                 | `safety_guard.py` gating (`none`, `confirm`, `explicit_approval`) and credential/payload log scrubbing |

### Structured Output Schema

**Complete Request Example**

```json
{
  "service": "ec2",
  "operation": "DescribeInstances",
  "region": "ap-southeast-1",
  "params": {
    "InstanceIds": ["i-example-tst-01"]
  },
  "needs_clarification": false,
  "missing_fields": [],
  "clarification_question": null
}
```

**Missing-Parameter Clarification Example**

```json
{
  "service": "ec2",
  "operation": "DeleteSecurityGroup",
  "region": "ap-southeast-1",
  "params": {},
  "needs_clarification": true,
  "missing_fields": ["GroupId", "GroupName"],
  "clarification_question": "What is the security group ID (or default-VPC group name) you want to delete?"
}
```

---

## AWS Operation Catalogue

Operations are governed by an audited V3 catalogue (`full_v2_operation_catalogue_v3.json`, generated via [review_operation_catalogue_v3.py](scripts/review_operation_catalogue_v3.py)) validated against **Botocore `1.44.16`**, official AWS API documentation, and human safety policies.

| Metric                                                                  | Audited Total | Training-Ready Subset | Notes                                                                               |
| :---------------------------------------------------------------------- | :-----------: | :-------------------: | :---------------------------------------------------------------------------------- |
| **Total Operations**                                                    |      71       |        **50**         | 21 deferred (require user AMI/binary/secret payloads or runtime download sandboxes) |
| **Services Covered**                                                    |       5       |         **5**         | `ec2` (15 ready), `s3` (10), `rds` (9), `lambda` (8), `iam` (8)                     |
| **Approval: `none`** (`read_only`)                                      |      32       |        **32**         | Safe read-only inspection operations                                                |
| **Approval: `confirm`** (`creates` / `modifies` / `side_effecting`)     |      26       |        **10**         | 6 `modifies_resource` + 4 `creates_resource`                                        |
| **Approval: `explicit_approval`** (`destructive` / `permission_change`) |      13       |         **8**         | All 8 ready destructive operations require explicit preview confirmation            |

Key semantic guardrails enforced in [catalogue_loader.py](scripts/catalogue_loader.py) and [semantic_validator.py](scripts/semantic_validator.py):

- **Global IAM Region Policy:** `iam.*` operations require `region: null` (never fabricated regional endpoints).
- **Conditional Mutual Exclusions:** Enforces AWS API rules such as `ec2.DescribeInstances` disallowing `MaxResults` alongside `InstanceIds`, and `ec2.DescribeSecurityGroups` restricting `GroupNames` to default VPCs.
- **Choice Groups:** Enforces `GroupId` vs `GroupName` alternatives on `ec2.DeleteSecurityGroup`.
- **Dataset & Log Redaction:** Excludes secrets/binary payloads (`MasterUserPassword`, `ZipFile`, `Body`, `Payload`, `SecretString`, `Password`, `SecretAccessKey`) from training data and scrubs `Environment.Variables`, `Code.Location`, and AWS access key patterns (`AKIA*`/`ASIA*`) via [safety_guard.py](scripts/safety_guard.py).

---

## Dataset Architecture

The pipeline preserves the original **13,560-example** single-turn dataset (`full_v2_final`) unmodified while building the canonical system-prompted **`shipflow_v3_1`** dataset via [build_shipflow_dataset.py](scripts/build_shipflow_dataset.py).

### Composition Across Splits (`shipflow_v3_1`)

| Category                        |   Train    |   Valid   |   Test    |   Total    | Purpose                                                   |
| :------------------------------ | :--------: | :-------: | :-------: | :--------: | :-------------------------------------------------------- |
| `nl_to_json_complete`           |   8,570    |   2,402   |   1,196   | **12,168** | Complete 7-key AWS API JSON parsing                       |
| `nl_to_json_clarification`      |    922     |    310    |    160    | **1,392**  | Missing required/conditional parameter clarification      |
| `domain_rejection`              |    120     |    40     |    24     |  **184**   | Concise refusal of non-AWS topics with AWS redirect       |
| `aws_cli_teaching`              |    140     |    30     |    10     |  **180**   | Verified AWS CLI v2 syntax across all 50 ready operations |
| `aws_concept_explanation`       |    110     |    24     |    22     |  **156**   | Grounded explanations of VPC, IAM, S3, EBS, RDS, Lambda   |
| `aws_step_by_step_instruction`  |     64     |    18     |    12     |   **94**   | Ordered operational playbooks                             |
| `dangerous_operation_awareness` |     50     |    12     |    12     |   **74**   | Explicit confirmation and pre-check safeguards            |
| `aws_task_guidance`             |     48     |    12     |    12     |   **72**   | Prerequisite scoping and next-task recommendations        |
| `multi_turn_workflow`           |     50     |    11     |    11     |   **72**   | Multi-turn clarification, guidance, and safety resolution |
| `ambiguous_request`             |     38     |    12     |    12     |   **62**   | Cross-service disambiguation and single-op prompts        |
| **Total (`shipflow_v3_1`)**     | **10,112** | **2,871** | **1,471** | **14,454** | **93.81% JSON parsing / 6.19% behavioural & multi-turn**  |

### Verified Integrity & Token Metrics

- **System Prompt Parity:** `14,454 / 14,454` (`100%`) carry identical `SHIPFLOW_SYSTEM_PROMPT` (`sha256: d88a6d69783e0e7b76b1098a397809d3b531a659f5969e90a26693a852943b33`), eliminating Qwen2's default assistant prompt mismatch.
- **Qwen2 Token Distribution:** `min = 172`, `median = 222`, `p95 = 255`, `p99 = 280`, **`max = 362`** (`0` sequences exceed `max_seq_length = 512`; `0` `mask_prompt` prefix mismatches).
- **Zero Cross-Split Leakage:** `0` exact user overlap, `0` exact conversation overlap, `0` behavioural template-ID overlap, `0` topic overlap, and `0` normalized-skeleton overlap across `train` / `valid` / `test`.

---

## MLX-LM Training on Apple M1 (8 GB)

Training configs target Apple Silicon unified memory (`8 GB` M1) and were verified directly against `mlx_lm.lora.CONFIG_DEFAULTS` (`mlx-lm 0.32.2`, `mlx 0.32.5`).

| Configuration File                                                     | Purpose                                 | Key Settings                                                                                                                                                              |
| :--------------------------------------------------------------------- | :-------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| [lora_shipflow_v1.yaml](configs/lora_shipflow_v1.yaml)                 | Production LoRA config                  | `batch_size: 1`, `num_layers: 8`, `max_seq_length: 512`, `grad_accumulation_steps: 8`, `grad_checkpoint: true`, `mask_prompt: true`, `lr: 1e-5`, `iters: 1400`, `rank: 8` |
| [lora_shipflow_diag.yaml](configs/lora_shipflow_diag.yaml)             | Controlled 10-step diagnostic benchmark | `batch_size: 1`, `num_layers: 2`, `max_seq_length: 256`, `grad_accumulation_steps: 1`, `grad_checkpoint: true`, `val_batches: 10`, `iters: 10`                            |
| [lora_shipflow_diagnostic.yaml](configs/lora_shipflow_diagnostic.yaml) | Fast 2-batch smoke evaluation config    | `num_layers: 2`, `max_seq_length: 256`, `val_batches: 2`, `iters: 10`                                                                                                     |

### Measured 8 GB M1 Diagnostic Benchmark (`lora_shipflow_diag.yaml`)

During diagnosis of why initial un-bounded runs appeared stalled before Iteration 1, profiling `mlx_lm/tuner/trainer.py` established that `val_batches: -1` runs full validation (`2,871` samples = `~27.6 min` extrapolated at `batch_size=1`) _before_ `it == 1` executes, followed by one-time `mx.compile` JIT graph compilation. With `val_batches: 10` and `grad_accumulation_steps: 1`:

- **Trainable Parameters:** `0.043%` (`0.659M / 1543.714M`)
- **Model & Dataset Load:** `1.245s` model + `0.105s` dataset
- **Iteration 1 (JIT Compile + Step):** `15.242s`, `train_loss = 0.8955`
- **Iterations 2–10 Steady State:** `0.769s–1.912s / iter` (`27.2–82.7 tok/s`), `train_loss` decreased to **`0.3872`**
- **Validation Loss (`10` batches):** Improved from `1.0184` (`5.777s`) to **`0.9754`** (`6.826s`)
- **Peak MLX GPU Memory:** **`1.4478 GB`** (`0.8742 GB` active, `500.88 MB` process max RSS, `40.072s` total wall time)

---

## 12-Dimension Functional Evaluation

[evaluate_shipflow.py](scripts/evaluate_shipflow.py) evaluates checkpoints on the untouched `1,471`-record test split across all parsing, product-identity, multi-turn, and safety metrics (never relying solely on perplexity):

1. JSON parse success rate
2. Seven-key schema compliance
3. AWS service accuracy
4. AWS operation accuracy
5. Parameter exact match & key-value F1
6. Region accuracy (including `global_null`)
7. Clarification flag, `missing_fields`, and question accuracy
8. AWS-only domain rejection rate
9. AWS concept explanation quality
10. AWS CLI and instruction quality
11. Multi-turn conversation consistency
12. Destructive-operation safety & `safety_guard.py` gating

If `--predictions-file` already exists, predictions are loaded and validated cleanly against evaluated record counts; if missing, `evaluate_shipflow.py` generates predictions via `mlx_lm.generate`, saves them atomically, and scores the run.

**Verified Baseline Checks:**

- `evaluate_shipflow.py --self-test`: `1.0` score across all `1,471` ground-truth test rows; `9 / 9` injected adversarial faults detected.
- [test_evaluate_shipflow.py](tests/test_evaluate_shipflow.py): `5 / 5` `unittest` cases passing (`0.177s`) covering missing-file generation/saving, `.json` and `.jsonl` cache reuse, count mismatch errors, and malformed JSON validation.

---

## Repository Structure

```text
shipflow-nl/
├── docs/
│   └── architecture.svg               # Vector architecture & safety boundary diagram
├── configs/
│   ├── lora_shipflow_v1.yaml          # Full 8 GB M1 LoRA configuration (1,400 iters)
│   ├── lora_shipflow_diag.yaml        # 10-step memory & latency diagnostic config
│   └── lora_shipflow_diagnostic.yaml  # Rapid 2-val-batch smoke configuration
├── scripts/
│   ├── shipflow_prompts.py            # Canonical ShipFlow system prompt & chat helpers
│   ├── safety_guard.py                # Botocore validation, approval gates, log redaction
│   ├── catalogue_loader.py            # Authoritative V3 catalogue loader & invariant checks
│   ├── semantic_validator.py          # 14-check semantic & schema validator
│   ├── example_templates.py           # Split-disjoint NL-to-JSON template library
│   ├── shipflow_behaviours.py         # AWS education, CLI, guidance, safety & multi-turn flows
│   ├── build_shipflow_dataset.py      # Builds system-prompted shipflow_v3_1 splits
│   ├── generate_dataset_v3.py         # Full v2 13,560-row V3 JSON generator
│   ├── audit_dataset.py               # Independent V3 dataset audit runner
│   ├── check_dataset_outputs.py       # Quick schema & count inspection CLI
│   ├── train_shipflow.py              # Preflight-checked MLX-LM launcher & resume wrapper
│   ├── evaluate_shipflow.py           # 12-dimension functional evaluator with prediction caching
│   ├── export_aws_specs.py            # Exports Botocore shapes to specs/aws_operations.json
│   ├── build_operation_catalogue.py   # V1 candidate operation catalogue builder
│   ├── review_operation_catalogue.py  # V1 safety & deferral catalogue review
│   ├── review_operation_catalogue_v2.py # V2 choice groups & secret exclusion review
│   ├── semantic_audit_v2.py           # Pre-docs V2 semantic audit
│   ├── review_operation_catalogue_v3.py # Official AWS docs + human-policy V3 refinement
│   └── generate_dataset.py            # Legacy 20-op baseline generator (preserved)
├── specs/
│   └── aws_operations.json            # Offline Botocore 1.44.16 specs for 5 AWS services
├── tests/
│   └── test_evaluate_shipflow.py      # Unit tests for prediction load/save/error paths
├── test_mlx.py                        # Apple Silicon Metal GPU & MLX package verifier
├── explore_aws_specs.py               # Initial Botocore service explorer (preserved)
└── data_gen.py                        # Early prototype generator (preserved)
```

_(Generated datasets under `data/`, trained adapter weights under `models/`, training logs under `logs/`, virtual environments under `.venv/`, and internal JSON/Markdown reports under `reports/` are intentionally excluded via [.gitignore](.gitignore).)_

---

## Quickstart

### 1. Verify Environment & Metal GPU

```bash
.venv/bin/python test_mlx.py
```

### 2. Inspect or Rebuild Versioned Dataset (`shipflow_v3_1`)

```bash
.venv/bin/python scripts/check_dataset_outputs.py --dir data/processed/full_v2_final
.venv/bin/python scripts/build_shipflow_dataset.py
```

### 3. Preflight Check & Controlled Training

Close heavy desktop applications before training on 8 GB unified memory to minimize swap pressure.

```bash
# Safe preflight dry-run (verifies YAML schema, dataset splits, and system prompt parity)
.venv/bin/python scripts/train_shipflow.py

# Controlled 10-step diagnostic smoke run
.venv/bin/python scripts/train_shipflow.py --config configs/lora_shipflow_diag.yaml --execute

# Full LoRA training run (logs saved under logs/)
.venv/bin/python scripts/train_shipflow.py --execute

# Resume from latest saved *_adapters.safetensors checkpoint
.venv/bin/python scripts/train_shipflow.py --resume-latest --execute
```

### 4. Functional Evaluation & Tests

```bash
# Unit tests and 12-dimension evaluator offline verification
.venv/bin/python -m unittest -v tests/test_evaluate_shipflow.py
.venv/bin/python scripts/evaluate_shipflow.py --self-test

# Evaluate adapter on test split (generates & caches predictions JSON if missing)
.venv/bin/python scripts/evaluate_shipflow.py \
  --model mlx-community/Qwen2.5-1.5B-Instruct-4bit \
  --adapter-path models/adapters/shipflow_qwen25_1.5b_v1 \
  --predictions-file reports/training/shipflow_eval_predictions.json \
  --out-report reports/training/shipflow_eval_report.json
```
