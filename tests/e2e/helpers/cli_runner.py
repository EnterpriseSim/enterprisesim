"""
Subprocess CLI Runner Fixture for EnterpriseSim Commands.

Provides synchronous and asynchronous execution of `enterprisesim` CLI commands
via subprocess, capturing standard output, standard error, exit codes, and execution
latency while enforcing strict timeout controls.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import Any

from .config import config


@dataclass
class CLIResult:
    """Encapsulates the execution result of an enterprisesim CLI command."""

    command: list[str]
    exit_code: int
    stdout: str
    stderr: str
    duration_ms: float

    @property
    def success(self) -> bool:
        """Check if command succeeded with exit code 0."""
        return self.exit_code == 0

    def json(self) -> Any:
        """Parse stdout as JSON."""
        try:
            return json.loads(self.stdout)
        except json.JSONDecodeError as e:
            raise ValueError(
                f"CLI output is not valid JSON.\nExit code: {self.exit_code}\n"
                f"Stdout: {self.stdout}\nStderr: {self.stderr}"
            ) from e

    def assert_success(self, context: str = "") -> None:
        """Assert command succeeded; output stderr if failed."""
        if self.exit_code != 0:
            prefix = f"[{context}] " if context else ""
            raise AssertionError(
                f"{prefix}CLI command failed with exit code {self.exit_code}.\n"
                f"Command: {' '.join(self.command)}\n"
                f"Duration: {self.duration_ms:.2f} ms\n"
                f"Stdout:\n{self.stdout}\n"
                f"Stderr:\n{self.stderr}"
            )

    def assert_failure(self, expected_code: int | None = None, context: str = "") -> None:
        """Assert command failed with non-zero exit code (or specific expected code)."""
        if self.exit_code == 0:
            prefix = f"[{context}] " if context else ""
            raise AssertionError(
                f"{prefix}Expected CLI command to fail, but succeeded with exit code 0.\n"
                f"Command: {' '.join(self.command)}\n"
                f"Stdout: {self.stdout}"
            )
        if expected_code is not None and self.exit_code != expected_code:
            prefix = f"[{context}] " if context else ""
            raise AssertionError(
                f"{prefix}Expected CLI exit code {expected_code}, got {self.exit_code}.\n"
                f"Command: {' '.join(self.command)}\n"
                f"Stderr:\n{self.stderr}"
            )

    def contains(self, text: str) -> bool:
        """Check whether text is present in stdout or stderr."""
        return text in self.stdout or text in self.stderr


class CLIRunner:
    """Executes enterprisesim CLI commands as clean subprocesses."""

    def __init__(
        self,
        default_timeout: float = 30.0,
        extra_env: dict[str, str] | None = None,
    ):
        self.default_timeout = default_timeout
        self.extra_env = extra_env or {}
        self.executable = self._resolve_executable()

    def _resolve_executable(self) -> list[str]:
        """Resolve CLI command entry point."""
        binary_path = shutil.which("enterprisesim")
        if binary_path and os.path.exists(binary_path):
            return [binary_path]
        return [sys.executable, "-m", "enterprisesim.cli"]

    def _build_env(self, custom_env: dict[str, str] | None = None) -> dict[str, str]:
        """Construct isolated environment variables for child subprocess."""
        env = os.environ.copy()
        env["ENTERPRISESIM_DB_URL"] = config.test_db_url
        env["PYTHONPATH"] = str(config.project_root / "src")
        env.update(self.extra_env)
        if custom_env:
            env.update(custom_env)
        return env

    async def async_run(
        self,
        *args: str,
        timeout: float | None = None,
        env: dict[str, str] | None = None,
        input_data: str | None = None,
        cwd: str | None = None,
    ) -> CLIResult:
        """Asynchronously execute enterprisesim command without blocking event loop."""
        cmd = [*self.executable, *args]
        full_env = self._build_env(env)
        eff_timeout = timeout or self.default_timeout
        working_dir = cwd or str(config.project_root)

        start_time = time.perf_counter()
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE if input_data else None,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=full_env,
            cwd=working_dir,
        )

        stdin_bytes = input_data.encode("utf-8") if input_data else None
        try:
            stdout_bytes, stderr_bytes = await asyncio.wait_for(
                proc.communicate(input=stdin_bytes),
                timeout=eff_timeout,
            )
            duration_ms = (time.perf_counter() - start_time) * 1000.0
            return CLIResult(
                command=cmd,
                exit_code=proc.returncode if proc.returncode is not None else -1,
                stdout=stdout_bytes.decode("utf-8", errors="replace"),
                stderr=stderr_bytes.decode("utf-8", errors="replace"),
                duration_ms=duration_ms,
            )
        except TimeoutError as err:
            try:
                proc.kill()
                await proc.wait()
            except ProcessLookupError:
                pass
            duration_ms = (time.perf_counter() - start_time) * 1000.0
            raise TimeoutError(
                f"CLI command timed out after {eff_timeout}s: {' '.join(cmd)}"
            ) from err

    def run(
        self,
        *args: str,
        timeout: float | None = None,
        env: dict[str, str] | None = None,
        input_data: str | None = None,
        cwd: str | None = None,
    ) -> CLIResult:
        """Synchronously execute enterprisesim command (standard subprocess)."""
        cmd = [*self.executable, *args]
        full_env = self._build_env(env)
        eff_timeout = timeout or self.default_timeout
        working_dir = cwd or str(config.project_root)

        start_time = time.perf_counter()
        try:
            completed = subprocess.run(
                cmd,
                input=input_data,
                capture_output=True,
                text=True,
                timeout=eff_timeout,
                env=full_env,
                cwd=working_dir,
                check=False,
            )
            duration_ms = (time.perf_counter() - start_time) * 1000.0
            return CLIResult(
                command=cmd,
                exit_code=completed.returncode,
                stdout=completed.stdout,
                stderr=completed.stderr,
                duration_ms=duration_ms,
            )
        except subprocess.TimeoutExpired as e:
            duration_ms = (time.perf_counter() - start_time) * 1000.0
            raise TimeoutError(
                f"CLI command timed out after {eff_timeout}s: {' '.join(cmd)}\n"
                f"Stdout: {e.stdout}\nStderr: {e.stderr}"
            ) from e
