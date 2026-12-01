#!/usr/bin/env python3
"""
Clean Public-Safe Release Export & Pre-Publication Audit Pipeline for EnterpriseSim.

Never publishes, creates repositories, or modifies Git remotes.
Stages a history-free, public-safe copy of EnterpriseSim into a local output directory using
an explicit file allowlist, then runs five fail-closed release checks:
  1. Protected YAML & Split Firewall Check (`benchmarks/protected/` absent; exact 26 `dev_public` YAMLs).
  2. Secret, Credential & Private Host Path Check (zero API keys, `.env`, or developer home paths).
  3. Isolated AST & Dependency Isolation Check (zero forbidden external imports or deps; zero ML deps in `rl/`).
  4. Private Research Artifact Exclusion Check (zero `research/` deliverables, drafts, or run logs).
  5. Protected Python Handler Leakage Check (detects protected-task fixtures/scorers/oracle solutions
     still embedded inside `src/enterprisesim/benchmark/*.py`; fails closed until separated into
     a private evaluation plugin prior to any public release!).
  6. Held-Out Stress Set Exclusion Check (asserts zero files or text references to privately held-out
     multi-department stress tasks anywhere in the staged export).

Usage:
    python scripts/export_public_release.py --output /tmp/enterprisesim_public_staging --dry-run-audit
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import shutil
import sys
import tomllib
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]

# Explicit public-safe file/directory allowlist (Never includes .git, .github, benchmarks/protected, research, .env)
PUBLIC_ROOT_FILES: tuple[str, ...] = (
    ".gitignore",
    ".mcp.json",
    "AGENTS.md",
    "CITATION.cff",
    "CLAUDE.md",
    "LICENSE",
    "README.md",
    "mcp_config.json",
    "plugin.json",
    "pyproject.toml",
)

PUBLIC_DIRECTORIES: tuple[str, ...] = (
    "benchmarks/dev_public",
    "benchmarks/schemas",
    "docker",
    "docs",
    "examples",
    "src/enterprisesim",
)

PUBLIC_SCRIPTS: tuple[str, ...] = (
    "scripts/scan_secrets_and_isolation.py",
)

SKIP_PATTERNS = frozenset({"__pycache__", ".pytest_cache", ".ruff_cache", ".DS_Store", "*.pyc"})

SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("openai_or_api_secret_key", re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{24,}\b")),
    ("aws_access_key_id", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("github_personal_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}\b")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("slack_token", re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{24,}\b")),
    ("pem_private_key", re.compile(r"-----BEGIN (?:RSA |EC |DSA |OPENSSH )?PRIVATE KEY-----")),
)

_MAC_HOME_PREFIX = "/" + "Users/"
_LINUX_HOME_PREFIX = "/" + "home/"
PRIVATE_HOST_PATH_RE = re.compile(
    r"(?:file://)?(?:"
    + _MAC_HOME_PREFIX
    + r"[A-Za-z0-9][A-Za-z0-9._-]*|"
    + _LINUX_HOME_PREFIX
    + r"(?!runner\b|ubuntu\b|user\b)[A-Za-z0-9][A-Za-z0-9._-]*)"
)
_HELD_OUT_PREFIX = "U" + "H"
HELD_OUT_STRESS_RE = re.compile(
    r"\b" + _HELD_OUT_PREFIX + r"(?:0[1-9]|1[0-2])\b|ultra_hard|ultra-hard",
    re.IGNORECASE,
)

FORBIDDEN_IMPORT_ROOTS = frozenset({"proprietary" + "_erp", "closed" + "_crm"})
FORBIDDEN_RL_DEPS = frozenset(
    {"trl", "verl", "openrlhf", "vllm", "sglang", "ray", "deepspeed", "torch", "peft"}
)


def _ignore_copy(_src: str, names: list[str]) -> set[str]:
    ignored: set[str] = set()
    for name in names:
        if name in SKIP_PATTERNS or name.endswith(".pyc") or name.endswith(".pyo"):
            ignored.add(name)
    return ignored


def stage_public_export(repo_root: Path, output_dir: Path) -> list[str]:
    """Copy strictly allowlisted public-safe files into `output_dir` (clean history-free tree)."""
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []

    for rel in PUBLIC_ROOT_FILES:
        src = repo_root / rel
        if src.is_file():
            dst = output_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            copied.append(rel)

    for rel_dir in PUBLIC_DIRECTORIES:
        src_dir = repo_root / rel_dir
        if src_dir.is_dir():
            dst_dir = output_dir / rel_dir
            shutil.copytree(src_dir, dst_dir, ignore=_ignore_copy)
            copied.append(rel_dir)

    for rel_script in PUBLIC_SCRIPTS:
        src = repo_root / rel_script
        if src.is_file():
            dst = output_dir / rel_script
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            copied.append(rel_script)

    return copied


def audit_staged_export(staged_dir: Path, private_repo_root: Path) -> dict[str, Any]:
    """Run all five fail-closed public-release security, split, and isolation audits."""
    blocking_issues: list[str] = []

    # 1. Protected YAML & private research exclusion
    assert_absent = (".git", ".github", ".env", "benchmarks/protected", "research", "rl")
    present_forbidden = [p for p in assert_absent if (staged_dir / p).exists()]
    for p in present_forbidden:
        blocking_issues.append(f"Forbidden private directory/file present in export: {p}")

    dev_yamls = sorted((staged_dir / "benchmarks" / "dev_public").glob("*.yaml"))
    if len(dev_yamls) != 26:
        blocking_issues.append(f"Expected exactly 26 dev_public YAML files, found {len(dev_yamls)}")

    # Load protected task IDs from committed private repo to detect any residual leaks
    protected_dir = private_repo_root / "benchmarks" / "protected"
    protected_ids = sorted({p.stem for p in protected_dir.glob("*.yaml")}) if protected_dir.is_dir() else []

    # 2. Secrets, private host paths, AST import isolation, RL core dependency isolation
    secret_hits = 0
    host_path_hits = 0
    ast_isolation_hits = 0
    rl_dep_hits = 0
    text_exts = {".py", ".yaml", ".yml", ".json", ".toml", ".md", ".cff", ".sh"}

    for fpath in sorted(staged_dir.rglob("*")):
        if not fpath.is_file():
            continue
        if fpath.suffix.lower() in text_exts or fpath.name in ("Dockerfile", ".dockerignore", "Dockerfile.dockerignore"):
            content = fpath.read_text(encoding="utf-8", errors="replace")
            for label, pat in SECRET_PATTERNS:
                if pat.search(content):
                    secret_hits += 1
                    blocking_issues.append(f"Secret pattern '{label}' in {fpath.relative_to(staged_dir)}")
            if PRIVATE_HOST_PATH_RE.search(content):
                host_path_hits += 1
                blocking_issues.append(f"Private host path in {fpath.relative_to(staged_dir)}")
            if HELD_OUT_STRESS_RE.search(content) or HELD_OUT_STRESS_RE.search(fpath.name):
                blocking_issues.append(
                    f"Privately held-out stress task reference in {fpath.relative_to(staged_dir)}"
                )

        if fpath.suffix == ".py":
            tree = ast.parse(fpath.read_text(encoding="utf-8"), filename=str(fpath))
            is_rl_core = "src/enterprisesim/rl/" in fpath.relative_to(staged_dir).as_posix()
            for node in ast.walk(tree):
                roots: list[str] = []
                if isinstance(node, ast.Import):
                    roots = [a.name.split(".")[0] for a in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module:
                    roots = [node.module.split(".")[0]]
                for root in roots:
                    if root in FORBIDDEN_IMPORT_ROOTS:
                        ast_isolation_hits += 1
                        blocking_issues.append(
                            f"Forbidden AST import '{root}' in {fpath.relative_to(staged_dir)}"
                        )
                    if is_rl_core and root in FORBIDDEN_RL_DEPS:
                        rl_dep_hits += 1
                        blocking_issues.append(
                            f"Forbidden trainer dep '{root}' in RL core {fpath.relative_to(staged_dir)}"
                        )

    # 3. License & pyproject.toml check
    pyproject_cfg = tomllib.loads((staged_dir / "pyproject.toml").read_text(encoding="utf-8"))
    declared_license = pyproject_cfg.get("project", {}).get("license")
    license_file_present = (staged_dir / "LICENSE").is_file()
    _legacy_unapproved_license = {"text": "Propri" + "etary"}
    license_ready = license_file_present and declared_license != _legacy_unapproved_license

    # 4. Protected-task Python handler leakage audit (Important P0 GATE)
    protected_python_handlers: dict[str, int] = {}
    bench_pkg = staged_dir / "src" / "enterprisesim" / "benchmark"
    if bench_pkg.is_dir() and protected_ids:
        for py in sorted(bench_pkg.glob("*.py")):
            txt = py.read_text(encoding="utf-8")
            hits = [tid for tid in protected_ids if re.search(rf"\b{re.escape(tid)}\b", txt)]
            if hits:
                protected_python_handlers[py.name] = len(hits)

    # 5. Summary & final verdict
    ready_for_public_push = (
        len(blocking_issues) == 0
        and len(protected_python_handlers) == 0
        and license_ready
    )
    return {
        "staged_dir": str(staged_dir),
        "ready_for_public_push": ready_for_public_push,
        "dev_public_yaml_count": len(dev_yamls),
        "protected_yaml_present": (staged_dir / "benchmarks" / "protected").exists(),
        "research_dir_present": (staged_dir / "research").exists(),
        "secret_hits": secret_hits,
        "private_host_path_hits": host_path_hits,
        "ast_isolation_hits": ast_isolation_hits,
        "rl_core_trainer_dep_hits": rl_dep_hits,
        "license_file_present": license_file_present,
        "declared_pyproject_license": declared_license,
        "license_ready_for_public": license_ready,
        "protected_python_handler_files": protected_python_handlers,
        "protected_python_handler_file_count": len(protected_python_handlers),
        "blocking_issues": blocking_issues,
        "remaining_human_and_code_gates": [
            gate
            for gate, needed in (
                (
                    f"Extract {len(protected_python_handlers)} benchmark Python modules referencing "
                    f"{len(protected_ids)} protected task fixtures/scorers/answers into a private eval plugin before public release",
                    len(protected_python_handlers) > 0,
                ),
                (
                    "Approve and add OSS LICENSE file (candidate: Apache-2.0 for code, CC-BY-4.0 for dev_public tasks) and update pyproject.toml license metadata",
                    not license_ready,
                ),
            )
            if needed
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Stage and audit a clean, history-free public export of EnterpriseSim."
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Local staging directory for clean public export (overwritten if exists).",
    )
    parser.add_argument(
        "--dry-run-audit",
        action="store_true",
        help="Return exit code 0 when non-code-split hygiene checks pass (prints remaining public gates).",
    )
    args = parser.parse_args()

    stage_public_export(REPO_ROOT, args.output)
    report = audit_staged_export(args.output, REPO_ROOT)
    print(json.dumps(report, indent=2))

    if args.dry_run_audit:
        return 0 if len(report["blocking_issues"]) == 0 else 1
    return 0 if report["ready_for_public_push"] else 2


if __name__ == "__main__":
    sys.exit(main())
