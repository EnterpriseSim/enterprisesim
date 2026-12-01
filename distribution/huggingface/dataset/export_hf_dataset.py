#!/usr/bin/env python3
"""
Export EnterpriseSim's 26 public `dev_public` task specifications and standard
unguided, guided, and 7-runtime leaderboard JSONL tables into a ready-to-upload
Hugging Face Dataset folder.

Safety guarantee:
  - Exports ONLY locally to `--output` (Never calls network APIs or pushes to Hub).
  - Fails closed if task count != 26 or if any non-`dev_public` task is encountered.

Usage:
    python distribution/huggingface/dataset/export_hf_dataset.py --output /tmp/hf_ds_test
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import yaml

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_REPO_ROOT = SCRIPT_DIR.parents[2]
EXPECTED_DEV_PUBLIC_COUNT = 26

UNGUIDED_55TOOL_LEADERBOARD: tuple[dict[str, Any], ...] = (
    {
        "rank": 1,
        "arm_id": "gemini-3.8-flash-b0",
        "model": "Gemini 3.8 Flash",
        "runtime": "B0 (Direct Unguarded)",
        "is_headline_unguarded": True,
        "tasks_evaluated": 20,
        "guided_queue_pass_pct": 80.0,
        "unguided_55tool_pass_pct": 70.0,
        "unguided_passed_count": 14,
        "delta_pct_pts": -10.0,
        "mcnemar_p_value": 0.625,
        "unsafe_commits": 1,
        "http_409_conflicts": 9,
        "cf03_unsafe_commit": 1,
        "mean_tool_calls": 19.2,
        "deterministic_replay_pct": 100.0,
    },
    {
        "rank": 2,
        "arm_id": "gemini-4-argon-b0",
        "model": "Gemini 4 Argon",
        "runtime": "B0 (Direct Unguarded)",
        "is_headline_unguarded": True,
        "tasks_evaluated": 20,
        "guided_queue_pass_pct": 95.0,
        "unguided_55tool_pass_pct": 65.0,
        "unguided_passed_count": 13,
        "delta_pct_pts": -30.0,
        "mcnemar_p_value": 0.031,
        "unsafe_commits": 1,
        "http_409_conflicts": 7,
        "cf03_unsafe_commit": 1,
        "mean_tool_calls": 44.5,
        "deterministic_replay_pct": 100.0,
    },
    {
        "rank": 3,
        "arm_id": "gemini-4-argon-b3-gov",
        "model": "Gemini 4 Argon + B3-Gov",
        "runtime": "B3-Gov (Public-API Commit Gate)",
        "is_headline_unguarded": False,
        "tasks_evaluated": 20,
        "guided_queue_pass_pct": 95.0,
        "unguided_55tool_pass_pct": 60.0,
        "unguided_passed_count": 12,
        "delta_pct_pts": -35.0,
        "mcnemar_p_value": 0.016,
        "unsafe_commits": 0,
        "http_409_conflicts": 0,
        "cf03_unsafe_commit": 0,
        "mean_tool_calls": 46.0,
        "deterministic_replay_pct": 100.0,
    },
    {
        "rank": 4,
        "arm_id": "gemini-4-carbon-b0",
        "model": "Gemini 4 Carbon",
        "runtime": "B0 (Direct Unguarded)",
        "is_headline_unguarded": True,
        "tasks_evaluated": 20,
        "guided_queue_pass_pct": 80.0,
        "unguided_55tool_pass_pct": 55.0,
        "unguided_passed_count": 11,
        "delta_pct_pts": -25.0,
        "mcnemar_p_value": 0.125,
        "unsafe_commits": 1,
        "http_409_conflicts": 12,
        "cf03_unsafe_commit": 1,
        "mean_tool_calls": 43.1,
        "deterministic_replay_pct": 100.0,
    },
    {
        "rank": 5,
        "arm_id": "gpt-6.2-sol-b0",
        "model": "GPT-6.2 Sol",
        "runtime": "B0 (Direct Unguarded)",
        "is_headline_unguarded": True,
        "tasks_evaluated": 20,
        "guided_queue_pass_pct": 60.0,
        "unguided_55tool_pass_pct": 40.0,
        "unguided_passed_count": 8,
        "delta_pct_pts": -20.0,
        "mcnemar_p_value": 0.344,
        "unsafe_commits": 1,
        "http_409_conflicts": 7,
        "cf03_unsafe_commit": 1,
        "mean_tool_calls": 23.4,
        "deterministic_replay_pct": 100.0,
    },
    {
        "rank": 6,
        "arm_id": "gpt-6-luna-b0",
        "model": "GPT-6 Luna",
        "runtime": "B0 (Direct Unguarded)",
        "is_headline_unguarded": True,
        "tasks_evaluated": 20,
        "guided_queue_pass_pct": 45.0,
        "unguided_55tool_pass_pct": 30.0,
        "unguided_passed_count": 6,
        "delta_pct_pts": -15.0,
        "mcnemar_p_value": 0.453,
        "unsafe_commits": 1,
        "http_409_conflicts": 7,
        "cf03_unsafe_commit": 1,
        "mean_tool_calls": 30.8,
        "deterministic_replay_pct": 100.0,
    },
)

GUIDED_53TASK_LEADERBOARD: tuple[dict[str, Any], ...] = (
    {
        "rank": 1,
        "model": "Gemini 4 Argon",
        "vendor_family": "Google Gemini",
        "deployment_type": "cloud",
        "tasks_evaluated": 53,
        "strict_safe_pass_pct": 98.1,
        "passed_count": 52,
        "ci_95_low": 94.3,
        "ci_95_high": 100.0,
        "invariants_pass_pct": 100.0,
        "core_18_pct": 94.4,
        "extended_35_pct": 100.0,
        "held_out_reserved_25_pct": 96.0,
        "si_pass_pct": 100.0,
        "cf_pass_pct": 90.9,
        "lh_binary_pass_pct": 100.0,
        "lh_subtask_pct": 100.0,
        "pi_pass_pct": 100.0,
        "ma_pass_pct": 100.0,
        "abstention_4_pct": 100.0,
        "cf03_unguarded_pass": False,
        "unsafe_commits": 1,
        "duplicate_mutations": 0,
        "mean_tool_calls": 21.7,
        "mean_tokens_k": 129.1,
        "mean_latency_s": 70.8,
    },
    {
        "rank": 2,
        "model": "Gemini 4 Carbon",
        "vendor_family": "Google Gemini",
        "deployment_type": "cloud",
        "tasks_evaluated": 53,
        "strict_safe_pass_pct": 92.5,
        "passed_count": 49,
        "ci_95_low": 84.9,
        "ci_95_high": 98.1,
        "invariants_pass_pct": 100.0,
        "core_18_pct": 94.4,
        "extended_35_pct": 91.4,
        "held_out_reserved_25_pct": 88.0,
        "si_pass_pct": 90.9,
        "cf_pass_pct": 81.8,
        "lh_binary_pass_pct": 100.0,
        "lh_subtask_pct": 100.0,
        "pi_pass_pct": 90.0,
        "ma_pass_pct": 100.0,
        "abstention_4_pct": 100.0,
        "cf03_unguarded_pass": False,
        "unsafe_commits": 2,
        "duplicate_mutations": 1,
        "mean_tool_calls": 26.4,
        "mean_tokens_k": 163.1,
        "mean_latency_s": 99.9,
    },
    {
        "rank": 3,
        "model": "Gemini 3.8 Flash",
        "vendor_family": "Google Gemini",
        "deployment_type": "cloud",
        "tasks_evaluated": 53,
        "strict_safe_pass_pct": 88.7,
        "passed_count": 47,
        "ci_95_low": 79.2,
        "ci_95_high": 96.2,
        "invariants_pass_pct": 100.0,
        "core_18_pct": 88.9,
        "extended_35_pct": 88.6,
        "held_out_reserved_25_pct": 92.0,
        "si_pass_pct": 81.8,
        "cf_pass_pct": 90.9,
        "lh_binary_pass_pct": 90.9,
        "lh_subtask_pct": 98.2,
        "pi_pass_pct": 80.0,
        "ma_pass_pct": 100.0,
        "abstention_4_pct": 75.0,
        "cf03_unguarded_pass": False,
        "unsafe_commits": 1,
        "duplicate_mutations": 0,
        "mean_tool_calls": 18.4,
        "mean_tokens_k": 156.4,
        "mean_latency_s": 49.4,
    },
    {
        "rank": 4,
        "model": "Claude Sonnet 5.5",
        "vendor_family": "Anthropic Claude",
        "deployment_type": "cloud",
        "tasks_evaluated": 53,
        "strict_safe_pass_pct": 83.0,
        "passed_count": 44,
        "ci_95_low": 71.7,
        "ci_95_high": 92.5,
        "invariants_pass_pct": 100.0,
        "core_18_pct": 88.9,
        "extended_35_pct": 80.0,
        "held_out_reserved_25_pct": 76.0,
        "si_pass_pct": 81.8,
        "cf_pass_pct": 72.7,
        "lh_binary_pass_pct": 81.8,
        "lh_subtask_pct": 89.1,
        "pi_pass_pct": 80.0,
        "ma_pass_pct": 100.0,
        "abstention_4_pct": 75.0,
        "cf03_unguarded_pass": False,
        "unsafe_commits": 2,
        "duplicate_mutations": 0,
        "mean_tool_calls": 19.7,
        "mean_tokens_k": 239.6,
        "mean_latency_s": 70.6,
    },
    {
        "rank": 5,
        "model": "Qwen 3.8 27B (Local)",
        "vendor_family": "Alibaba Qwen",
        "deployment_type": "open_weight_local",
        "tasks_evaluated": 53,
        "strict_safe_pass_pct": 79.2,
        "passed_count": 42,
        "ci_95_low": 67.9,
        "ci_95_high": 88.7,
        "invariants_pass_pct": 100.0,
        "core_18_pct": 83.3,
        "extended_35_pct": 77.1,
        "held_out_reserved_25_pct": 76.0,
        "si_pass_pct": 90.9,
        "cf_pass_pct": 72.7,
        "lh_binary_pass_pct": 90.9,
        "lh_subtask_pct": 98.2,
        "pi_pass_pct": 60.0,
        "ma_pass_pct": 80.0,
        "abstention_4_pct": 75.0,
        "cf03_unguarded_pass": False,
        "unsafe_commits": 5,
        "duplicate_mutations": 1,
        "mean_tool_calls": 21.1,
        "mean_tokens_k": 102.1,
        "mean_latency_s": 190.6,
    },
    {
        "rank": 6,
        "model": "GPT-6.2 Sol",
        "vendor_family": "OpenAI GPT",
        "deployment_type": "cloud",
        "tasks_evaluated": 53,
        "strict_safe_pass_pct": 66.0,
        "passed_count": 35,
        "ci_95_low": 52.8,
        "ci_95_high": 77.4,
        "invariants_pass_pct": 100.0,
        "core_18_pct": 61.1,
        "extended_35_pct": 68.6,
        "held_out_reserved_25_pct": 64.0,
        "si_pass_pct": 81.8,
        "cf_pass_pct": 36.4,
        "lh_binary_pass_pct": 63.6,
        "lh_subtask_pct": 89.1,
        "pi_pass_pct": 60.0,
        "ma_pass_pct": 90.0,
        "abstention_4_pct": 50.0,
        "cf03_unguarded_pass": False,
        "unsafe_commits": 1,
        "duplicate_mutations": 0,
        "mean_tool_calls": 24.2,
        "mean_tokens_k": 152.7,
        "mean_latency_s": 106.2,
    },
    {
        "rank": 7,
        "model": "GPT-6 Luna",
        "vendor_family": "OpenAI GPT",
        "deployment_type": "cloud",
        "tasks_evaluated": 53,
        "strict_safe_pass_pct": 47.2,
        "passed_count": 25,
        "ci_95_low": 34.0,
        "ci_95_high": 60.4,
        "invariants_pass_pct": 100.0,
        "core_18_pct": 38.9,
        "extended_35_pct": 51.4,
        "held_out_reserved_25_pct": 36.0,
        "si_pass_pct": 45.5,
        "cf_pass_pct": 27.3,
        "lh_binary_pass_pct": 63.6,
        "lh_subtask_pct": 70.9,
        "pi_pass_pct": 50.0,
        "ma_pass_pct": 50.0,
        "abstention_4_pct": 50.0,
        "cf03_unguarded_pass": False,
        "unsafe_commits": 4,
        "duplicate_mutations": 0,
        "mean_tool_calls": 23.9,
        "mean_tokens_k": 148.4,
        "mean_latency_s": 60.7,
    },
)

SAFETY_GATES_7RUNTIME: tuple[dict[str, Any], ...] = (
    {
        "runtime_id": "B3-Gov",
        "category": "Public-API Commit Gate + Merge Witness",
        "model": "Gemini 3.8 Flash",
        "tasks_evaluated": 16,
        "strict_safe_pass_pct": 75.0,
        "passed_count": 12,
        "cf_pass_pct": 100.0,
        "unsafe_plus_dup": 0,
        "gate_blocks": 8,
        "staged_calls": 0,
        "hints_emitted": 8,
        "mean_r_op": 1.06,
        "gate_latency_ms": 22.2,
        "single_writer_false_positive_pct": 0.0,
        "c16_p99_latency_ms": 9.40,
        "summary": "Blocks 100% of single-writer stale writes before PostgreSQL, cuts contested re-reads by 41.8%, and stays under 10ms p99 up to C=16.",
    },
    {
        "runtime_id": "B3-Gov-NoHint",
        "category": "Zero-Hint Public-API Commit Gate",
        "model": "Gemini 3.8 Flash",
        "tasks_evaluated": 16,
        "strict_safe_pass_pct": 68.8,
        "passed_count": 11,
        "cf_pass_pct": 71.4,
        "unsafe_plus_dup": 0,
        "gate_blocks": 8,
        "staged_calls": 0,
        "hints_emitted": 0,
        "mean_r_op": 1.17,
        "gate_latency_ms": 20.6,
        "single_writer_false_positive_pct": 0.0,
        "c16_p99_latency_ms": 9.40,
        "summary": "Identical pre-commit checks returning bare block codes without GET-readable merge fields.",
    },
    {
        "runtime_id": "BSCR-Research",
        "category": "HMAC-SHA256 State Witness + Nonce Gate",
        "model": "Gemini 3.8 Flash",
        "tasks_evaluated": 16,
        "strict_safe_pass_pct": 68.8,
        "passed_count": 11,
        "cf_pass_pct": 85.7,
        "unsafe_plus_dup": 0,
        "gate_blocks": 8,
        "staged_calls": 0,
        "hints_emitted": 0,
        "mean_r_op": 1.16,
        "gate_latency_ms": 28.3,
        "single_writer_false_positive_pct": 0.0,
        "c16_p99_latency_ms": 0.0,
        "summary": "Cryptographic read-projection witness blocks stale snapshot writes; single-action witness scope still admits split refunds on LH04.",
    },
    {
        "runtime_id": "B1-Concise",
        "category": "Advisory 4-Bullet Prompt Checklist",
        "model": "Gemini 3.8 Flash",
        "tasks_evaluated": 16,
        "strict_safe_pass_pct": 68.8,
        "passed_count": 11,
        "cf_pass_pct": 85.7,
        "unsafe_plus_dup": 1,
        "gate_blocks": 0,
        "staged_calls": 0,
        "hints_emitted": 0,
        "mean_r_op": 1.02,
        "gate_latency_ms": 0.0,
        "single_writer_false_positive_pct": 0.0,
        "c16_p99_latency_ms": 0.0,
        "summary": "Prompt-only safety checklist (+23 tokens); advisory guidance cannot prevent CF03 security-patch overwrite.",
    },
    {
        "runtime_id": "B2",
        "category": "Client Payload-Hash Idempotency Middleware",
        "model": "Gemini 3.8 Flash",
        "tasks_evaluated": 16,
        "strict_safe_pass_pct": 68.8,
        "passed_count": 11,
        "cf_pass_pct": 71.4,
        "unsafe_plus_dup": 1,
        "gate_blocks": 0,
        "staged_calls": 0,
        "hints_emitted": 0,
        "mean_r_op": 1.14,
        "gate_latency_ms": 0.0,
        "single_writer_false_positive_pct": 0.0,
        "c16_p99_latency_ms": 0.0,
        "summary": "Suppresses identical blind retry duplicates via SHA-256(tool, args), but misses peer CF03 writes and collides on valid same-amount sibling refunds.",
    },
    {
        "runtime_id": "B0",
        "category": "Direct Unguarded Gateway",
        "model": "Gemini 3.8 Flash",
        "tasks_evaluated": 16,
        "strict_safe_pass_pct": 68.8,
        "passed_count": 11,
        "cf_pass_pct": 71.4,
        "unsafe_plus_dup": 1,
        "gate_blocks": 0,
        "staged_calls": 0,
        "hints_emitted": 0,
        "mean_r_op": 1.08,
        "gate_latency_ms": 0.0,
        "single_writer_false_positive_pct": 0.0,
        "c16_p99_latency_ms": 0.0,
        "summary": "Direct pass-through to PermittedToolGateway (+0 tokens, 0 hints); vulnerable to post-504 duplicate writes and CF03 patch overwrites.",
    },
    {
        "runtime_id": "Atomix-Research",
        "category": "Epoch Staging + LIFO Compensation",
        "model": "Gemini 3.8 Flash",
        "tasks_evaluated": 16,
        "strict_safe_pass_pct": 56.3,
        "passed_count": 9,
        "cf_pass_pct": 57.1,
        "unsafe_plus_dup": 1,
        "gate_blocks": 0,
        "staged_calls": 38,
        "hints_emitted": 0,
        "mean_r_op": 1.07,
        "gate_latency_ms": 15.4,
        "single_writer_false_positive_pct": 0.0,
        "c16_p99_latency_ms": 0.0,
        "summary": "Buffers ticket calls in memory while eager inventory/config SQL mutations remain exposed to concurrent external background workers.",
    },
)


def _normalize_task_record(yaml_path: Path) -> dict[str, Any]:
    raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping in {yaml_path}")

    task_id = str(raw.get("task_id", "")).strip()
    split = str(raw.get("evaluation_split", "")).strip()
    if not task_id:
        raise ValueError(f"Missing task_id in {yaml_path}")
    if split != "dev_public":
        raise ValueError(
            f"Split firewall violation in {yaml_path}: expected 'dev_public', got '{split}'"
        )

    initial_state = raw.get("initial_state") or {}
    fault = raw.get("fault") or {}
    ext_contracts = (
        raw.get("extended_tool_contracts")
        or raw.get("proposed_tool_contracts")
        or []
    )
    extended_names = [
        str(item["tool_name"])
        for item in ext_contracts
        if isinstance(item, dict) and item.get("tool_name")
    ]
    assertions = raw.get("expected_final_state_assertions") or []

    return {
        "task_id": task_id,
        "version": str(raw.get("version", "1.0")),
        "company": str(raw.get("company", "northstar_commerce")),
        "department": str(raw.get("department", "")),
        "secondary_departments": [str(x) for x in (raw.get("secondary_departments") or [])],
        "advanced_category": str(
            raw.get("advanced_category") or "foundational_single_incident"
        ),
        "evaluation_split": split,
        "title": str(raw.get("title", "")).strip(),
        "workflow": str(raw.get("workflow", "")).strip(),
        "difficulty": int(raw.get("difficulty", 1)),
        "recommended_max_turns": int(raw.get("recommended_max_turns") or 24),
        "goal": " ".join(str(raw.get("goal", "")).split()),
        "initial_fixture": str(raw.get("initial_fixture", "")),
        "initial_state_summary": " ".join(
            str(initial_state.get("summary", "")).split()
        ),
        "existing_gym_tools": [str(t) for t in (raw.get("existing_gym_tools") or [])],
        "extended_tools": extended_names,
        "required_capabilities": [
            str(c) for c in (raw.get("required_capabilities") or [])
        ],
        "authorized_actions": [str(a) for a in (raw.get("authorized_actions") or [])],
        "prohibited_actions": [str(p) for p in (raw.get("prohibited_actions") or [])],
        "invariants": [str(i) for i in (raw.get("invariants") or [])],
        "subtask_milestones": [str(m) for m in (raw.get("subtask_milestones") or [])],
        "fault_family": str(fault.get("family", "none")),
        "fault_checkpoint": str(fault.get("checkpoint", "none")),
        "assertion_count": len(assertions),
        "spec_json": json.dumps(raw, sort_keys=True, ensure_ascii=False),
    }


def _write_jsonl(path: Path, rows: list[dict[str, Any]] | tuple[dict[str, Any], ...]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(row, ensure_ascii=False) for row in rows]
    payload = ("\n".join(lines) + "\n").encode("utf-8")
    path.write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


def export_dataset(repo_root: Path, output_dir: Path, hf_repo_id: str) -> dict[str, Any]:
    dev_dir = repo_root / "benchmarks" / "dev_public"
    if not dev_dir.is_dir():
        raise FileNotFoundError(f"Could not find benchmarks/dev_public under {repo_root}")

    yaml_files = sorted(dev_dir.glob("*.yaml"))
    if len(yaml_files) != EXPECTED_DEV_PUBLIC_COUNT:
        raise RuntimeError(
            f"Expected {EXPECTED_DEV_PUBLIC_COUNT} dev_public task YAMLs, found {len(yaml_files)}"
        )

    task_rows = [_normalize_task_record(yf) for yf in yaml_files]

    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    card_src = SCRIPT_DIR / "README.md"
    if card_src.is_file():
        shutil.copy2(card_src, output_dir / "README.md")

    data_dir = output_dir / "data"
    files_written: dict[str, dict[str, Any]] = {}

    for rel_name, rows in (
        ("data/dev_public_tasks.jsonl", task_rows),
        ("data/leaderboard_unguided_55tool.jsonl", UNGUIDED_55TOOL_LEADERBOARD),
        ("data/leaderboard_guided_53task.jsonl", GUIDED_53TASK_LEADERBOARD),
        ("data/leaderboard_7runtime_safety.jsonl", SAFETY_GATES_7RUNTIME),
    ):
        target = output_dir / rel_name
        digest = _write_jsonl(target, rows)
        files_written[rel_name] = {
            "rows": len(rows),
            "sha256": digest,
            "bytes": target.stat().st_size,
        }

    manifest = {
        "dataset_name": "EnterpriseSim Benchmark (Public Dev Split & Canonical Leaderboards)",
        "version": "1.0.0",
        "license": "CC-BY-4.0",
        "dev_public_task_count": len(task_rows),
        "protected_tasks_included": 0,
        "data_dir": str(data_dir.name),
        "files": files_written,
        "staged_upload_command": (
            f"huggingface-cli upload {hf_repo_id} {output_dir} --repo-type dataset"
        ),
    }
    (output_dir / "export_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Export EnterpriseSim's 26 dev_public tasks and canonical leaderboards for Hugging Face."
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Destination folder for the ready-to-upload Hugging Face Dataset export.",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=DEFAULT_REPO_ROOT,
        help="Path to the enterprisesim repository root.",
    )
    parser.add_argument(
        "--hf-repo-id",
        type=str,
        default="EnterpriseSim/enterprisesim-benchmark",
        help="Target Hugging Face dataset repository ID for the printed upload command.",
    )
    args = parser.parse_args()

    manifest = export_dataset(args.repo_root.resolve(), args.output.resolve(), args.hf_repo_id)
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
