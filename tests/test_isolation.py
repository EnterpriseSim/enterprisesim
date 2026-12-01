"""
Isolated Isolation Guard for EnterpriseSim.

This test suite statically analyzes all source code and test files using Python's
Abstract Syntax Tree (AST) parser to ensure that EnterpriseSim maintains 100%
architectural, runtime, and packaging isolation from forbidden external packages.
"""

from __future__ import annotations

import ast
import sys
import tomllib
from pathlib import Path

_FORBIDDEN_A = "proprietary" + "_erp"
_FORBIDDEN_B = "closed" + "_crm"
FORBIDDEN_ROOTS = {_FORBIDDEN_A, _FORBIDDEN_B}


class IsolationVisitor(ast.NodeVisitor):
    """AST visitor that checks for any forbidden imports or module references."""

    def __init__(self, file_path: Path):
        self.file_path = file_path
        self.violations: list[str] = []

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            root_module = alias.name.split(".")[0].strip()
            if root_module in FORBIDDEN_ROOTS:
                self.violations.append(
                    f"{self.file_path}:{node.lineno}:{node.col_offset}: "
                    f"Forbidden import '{alias.name}' detected"
                )
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.module:
            root_module = node.module.split(".")[0].strip()
            if root_module in FORBIDDEN_ROOTS:
                self.violations.append(
                    f"{self.file_path}:{node.lineno}:{node.col_offset}: "
                    f"Forbidden import from '{node.module}' detected"
                )
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        # Detect dynamic __import__(...) of forbidden roots
        if isinstance(node.func, ast.Name) and node.func.id == "__import__":
            if (
                node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
            ):
                root = node.args[0].value.split(".")[0].strip()
                if root in FORBIDDEN_ROOTS:
                    self.violations.append(
                        f"{self.file_path}:{node.lineno}:{node.col_offset}: "
                        f"Forbidden dynamic import __import__('{node.args[0].value}') detected"
                    )

        # Detect importlib.import_module(...) of forbidden roots
        elif (
            isinstance(node.func, ast.Attribute)
            and node.func.attr == "import_module"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            root = node.args[0].value.split(".")[0].strip()
            if root in FORBIDDEN_ROOTS:
                self.violations.append(
                    f"{self.file_path}:{node.lineno}:{node.col_offset}: "
                    f"Forbidden dynamic import import_module('{node.args[0].value}') detected"
                )

        self.generic_visit(node)


def find_project_root() -> Path:
    """Locate the enterprisesim project root directory."""
    current = Path(__file__).resolve().parent
    while current != current.parent:
        if (current / "pyproject.toml").exists():
            return current
        current = current.parent
    raise RuntimeError("Could not find project root containing pyproject.toml")


def test_ast_import_isolation():
    """Static AST check verifying zero forbidden external imports across src/ and tests/."""
    root = find_project_root()
    src_dir = root / "src"
    tests_dir = root / "tests"

    assert src_dir.is_dir(), f"src directory not found at {src_dir}"
    assert tests_dir.is_dir(), f"tests directory not found at {tests_dir}"

    py_files = list(src_dir.rglob("*.py")) + list(tests_dir.rglob("*.py"))
    assert len(py_files) >= 2, f"Expected at least 2 python files, found {len(py_files)}"

    all_violations: list[str] = []

    for file_path in py_files:
        try:
            tree = ast.parse(file_path.read_text(encoding="utf-8"), filename=str(file_path))
        except SyntaxError as e:
            all_violations.append(f"{file_path}:{e.lineno}: SyntaxError while parsing AST: {e}")
            continue

        visitor = IsolationVisitor(file_path)
        visitor.visit(tree)
        all_violations.extend(visitor.violations)

    assert not all_violations, (
        f"Isolation violation! Found {len(all_violations)} forbidden external import references:\n"
        + "\n".join(all_violations)
    )


def test_pyproject_dependencies_isolation():
    """Verify that pyproject.toml has zero forbidden external dependencies."""
    root = find_project_root()
    pyproject_path = root / "pyproject.toml"
    assert pyproject_path.exists(), f"pyproject.toml missing at {pyproject_path}"

    with open(pyproject_path, "rb") as f:
        config = tomllib.load(f)

    deps = list(config.get("project", {}).get("dependencies", []))
    for group in config.get("project", {}).get("optional-dependencies", {}).values():
        deps.extend(group)

    violations: list[str] = []
    for dep in deps:
        pkg_name = (
            dep.split(">=")[0]
            .split("==")[0]
            .split("<")[0]
            .split("~=")[0]
            .split("[")[0]
            .strip()
            .lower()
        )
        if pkg_name in FORBIDDEN_ROOTS:
            violations.append(f"Forbidden dependency in pyproject.toml: {dep}")

    assert not violations, "\n".join(violations)


def test_runtime_sys_modules_isolation():
    """Verify that no forbidden external package is loaded in sys.modules during execution."""
    violations = [
        mod
        for mod in sys.modules
        if any(mod == f or mod.startswith(f"{f}.") for f in FORBIDDEN_ROOTS)
    ]
    assert not violations, f"Forbidden modules found loaded in sys.modules: {violations}"


def test_isolation_guard_detects_violations():
    """Meta-test verifying that IsolationVisitor properly detects negative cases."""
    bad_code = (
        f"import {_FORBIDDEN_A}\n"
        f"from {_FORBIDDEN_B}.client import Client\n"
        f"__import__('{_FORBIDDEN_A}.service')\n"
        f"importlib.import_module('{_FORBIDDEN_B}')\n"
    )
    tree = ast.parse(bad_code)
    visitor = IsolationVisitor(Path("dummy_test.py"))
    visitor.visit(tree)
    assert len(visitor.violations) == 4, (
        f"Expected 4 violations, detected {len(visitor.violations)}"
    )
