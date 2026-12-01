#!/usr/bin/env python3
"""
Automated Secret, Private-Path, Real-PII, and Isolated Isolation Scanner for EnterpriseSim.

Scans `enterprisesim` (`src/`, `tests/`, `scripts/`, `examples/`, `docs/`, root configs)
and sibling `enterprisesim-bench-design` (`schemas/`, `tasks/`, `*.md`) for:
1. Hardcoded API keys, cloud credentials, private keys, or tracked `.env` files.
2. Private developer host filesystem paths (macOS/Linux developer home paths)
   outside isolated unit-test fixtures.
3. Non-synthetic email domains outside the approved RFC/benchmark synthetic allowlist.
4. AST import or `pyproject.toml` dependency coupling to forbidden external projects, plus
   plain-text references across documentation, scripts, examples, configs, and YAML task specs.

Exits with code 0 ONLY when `issue_count == 0`.
"""

from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path

FORBIDDEN_IMPORT_ROOTS = frozenset({"proprietary" + "_erp", "closed" + "_crm"})
FORBIDDEN_TEXT_RE = re.compile(
    r"\b(" + "|".join(sorted(FORBIDDEN_IMPORT_ROOTS)) + r")\b",
    re.IGNORECASE,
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

SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("openai_or_api_secret_key", re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{24,}\b")),
    ("aws_access_key_id", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("github_personal_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}\b")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("slack_token", re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{24,}\b")),
    (
        "pem_private_key",
        re.compile(r"-----BEGIN (?:RSA |EC |DSA |OPENSSH )?PRIVATE KEY-----"),
    ),
)

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@([A-Za-z0-9.-]+\.[A-Za-z]{2,})\b")

APPROVED_SYNTHETIC_EMAIL_SUFFIXES: tuple[str, ...] = (
    ".example",
    "example.com",
    "example.org",
    "example.net",
    "test.com",
    "northstar.internal",
    "enterprisesim.local",
    "localhost",
)

TEXT_EXTENSIONS = frozenset({".py", ".yaml", ".yml", ".json", ".toml", ".md", ".cff", ".sh"})
SKIP_DIRS = frozenset(
    {".git", ".venv", "__pycache__", ".pytest_cache", ".ruff_cache", "benchmark_runs", "dist", "build"}
)


def _is_approved_synthetic_domain(domain: str) -> bool:
    d = domain.strip().lower()
    return any(d == suf or d.endswith(suf) for suf in APPROVED_SYNTHETIC_EMAIL_SUFFIXES)


def _iter_repo_files(repo_root: Path) -> list[Path]:
    files: list[Path] = []
    for p in sorted(repo_root.rglob("*")):
        if any(part in SKIP_DIRS for part in p.parts):
            continue
        if p.is_file() and (
            p.suffix.lower() in TEXT_EXTENSIONS
            or p.name in ("Dockerfile", ".dockerignore", "Dockerfile.dockerignore")
        ):
            files.append(p)
    return files


def _check_python_ast_isolation(py_path: Path) -> list[str]:
    issues: list[str] = []
    try:
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    except SyntaxError as exc:
        return [f"{py_path}:{exc.lineno}: SyntaxError: {exc}"]

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0].strip()
                if root in FORBIDDEN_IMPORT_ROOTS and py_path.name != "test_isolation.py":
                    issues.append(f"{py_path}:{node.lineno}: forbidden import '{alias.name}'")
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".")[0].strip()
            if root in FORBIDDEN_IMPORT_ROOTS and py_path.name != "test_isolation.py":
                issues.append(f"{py_path}:{node.lineno}: forbidden import from '{node.module}'")
    return issues


def scan_repositories(gym_root: Path, bench_root: Path | None) -> dict[str, object]:
    issues: list[str] = []
    scanned_files = 0
    secret_hits = 0
    private_host_path_hits = 0
    non_synthetic_email_hits = 0
    ast_isolation_hits = 0
    forbidden_reference_hits = 0

    # 1. Check git-tracked .env files across both repositories
    roots = [gym_root] + ([bench_root] if bench_root and bench_root.is_dir() else [])
    for r_root in roots:
        proc = subprocess.run(
            ["git", "ls-files", ".env", ".env.*", "**/.env"],
            cwd=r_root,
            capture_output=True,
            text=True,
            check=False,
        )
        for line in proc.stdout.splitlines():
            if line.strip() and not line.strip().endswith(".example"):
                secret_hits += 1
                issues.append(f"{r_root.name}: tracked .env file detected in git: {line.strip()}")

    # 2. Check pyproject.toml dependencies
    pyproject_path = gym_root / "pyproject.toml"
    if pyproject_path.is_file():
        cfg = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
        deps = list(cfg.get("project", {}).get("dependencies", []))
        for extra_list in cfg.get("project", {}).get("optional-dependencies", {}).values():
            deps.extend(extra_list)
        for dep in deps:
            pkg = re.split(r"[><=~!\[\s]", dep, maxsplit=1)[0].strip().lower()
            if pkg in FORBIDDEN_IMPORT_ROOTS:
                ast_isolation_hits += 1
                issues.append(f"pyproject.toml: forbidden dependency '{dep}'")

    for r_root in roots:
        for fpath in _iter_repo_files(r_root):
            scanned_files += 1
            text = fpath.read_text(encoding="utf-8", errors="replace")
            rel_parts = fpath.relative_to(r_root).parts
            in_tests = "tests" in rel_parts
            in_frozen_src = "src" in rel_parts

            # Secret regex checks across every file
            for label, pat in SECRET_PATTERNS:
                for match in pat.finditer(text):
                    secret_hits += 1
                    issues.append(f"{fpath}: matched secret pattern '{label}' ({match.group(0)[:12]}...)")

            # Private host filesystem path check across all non-test files
            if not in_tests:
                for m_path in PRIVATE_HOST_PATH_RE.finditer(text):
                    private_host_path_hits += 1
                    issues.append(
                        f"{fpath}: private host path detected '{m_path.group(0)}'"
                    )

            # Plain-text isolated isolation check across docs, scripts, examples, configs, schemas, and YAML specs
            # Allow neutral organizational attribution in README.md / CITATION.cff while keeping AST/dependency
            # isolation 100% strict everywhere.
            is_public_attribution_doc = fpath.name in ("README.md", "CITATION.cff")
            if (
                not in_tests
                and not in_frozen_src
                and fpath.name != "scan_secrets_and_isolation.py"
                and not is_public_attribution_doc
            ):
                for m_forb in FORBIDDEN_TEXT_RE.finditer(text):
                    forbidden_reference_hits += 1
                    issues.append(
                        f"{fpath}: forbidden external project reference '{m_forb.group(0)}'"
                    )

            # Email domain synthetic hygiene check on source, fixtures, examples, and YAML specs
            if fpath.suffix.lower() in (".py", ".yaml", ".yml") and not in_tests:
                for m_em in EMAIL_RE.finditer(text):
                    dom = m_em.group(1)
                    if not _is_approved_synthetic_domain(dom):
                        non_synthetic_email_hits += 1
                        issues.append(
                            f"{fpath}: non-synthetic email domain '{dom}' in '{m_em.group(0)}'"
                        )

            # AST isolation check on Python files
            if fpath.suffix == ".py":
                ast_errs = _check_python_ast_isolation(fpath)
                ast_isolation_hits += len(ast_errs)
                issues.extend(ast_errs)

    return {
        "ok": len(issues) == 0,
        "scanned_files": scanned_files,
        "secret_hits": secret_hits,
        "private_host_path_hits": private_host_path_hits,
        "non_synthetic_email_hits": non_synthetic_email_hits,
        "ast_isolation_hits": ast_isolation_hits,
        "forbidden_reference_hits": forbidden_reference_hits,
        "issue_count": len(issues),
        "issues": issues,
    }


def main() -> int:
    gym_root = Path(__file__).resolve().parents[1]
    cand_bench = gym_root.parent / "enterprisesim-bench-design"
    bench_root = cand_bench if cand_bench.is_dir() else None
    report = scan_repositories(gym_root, bench_root)
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
