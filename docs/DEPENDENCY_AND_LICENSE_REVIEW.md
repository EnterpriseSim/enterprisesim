# Dependency & Open-Source License Review

EnterpriseSim v1.0.0 is released under a dual-artifact open-source license: **Apache License 2.0** (`Apache-2.0`) for all software source code, harnesses, adapters, Dockerfiles, examples, and JSON schemas, and **Creative Commons Attribution 4.0 International** (`CC-BY-4.0`) for bundled benchmark task YAML specifications (`benchmarks/dev_public/`) and documentation (`docs/`, `README.md`).

---

## 1. Dual-Artifact Licensing Summary

| Repository / Artifact Class | License | Rationale |
|---|---|---|
| **`enterprisesim` Source Code, Harnesses, Dockerfiles, Examples, Schemas** | **Apache License 2.0** | Permissive OSI license with explicit patent grant and contributor protection; compatible with all external Python dependencies in `uv.lock`. |
| **Bundled `benchmarks/dev_public/*.yaml` Task Specs & Documentation** | **CC-BY-4.0** | Ensures scholarly citation and attribution when benchmark task subsets or rubrics are redistributed or adapted. |

---

## 2. Direct Runtime & Development Dependency Audit (`pyproject.toml` / `uv.lock`)

All **14 direct runtime dependencies**, **4 direct dev dependencies**, and **80 total external distributions** locked in `uv.lock` were audited via package metadata (`importlib.metadata`). **Zero (`0`) GPL, AGPL, LGPL, SSPL, or commercial/closed-source third-party packages are present.**

### 2.1 Runtime Dependencies (`[project.dependencies]`)

| Package | Constraint (`pyproject.toml`) | Locked Version (`uv.lock`) | SPDX License | Apache-2.0 Compatible |
|---|---|---|---|---|
| `fastapi` | `>=0.115.0` | `0.162.4` | `MIT` | Yes |
| `uvicorn[standard]` | `>=0.30.0` | `0.54.0` | `BSD-3-Clause` | Yes |
| `pydantic` | `>=2.8.0` | `2.14.3` | `MIT` | Yes |
| `pydantic-settings` | `>=2.4.0` | `2.16.2` | `MIT` | Yes |
| `asyncpg` | `>=0.29.0` | `0.32.0` | `Apache-2.0` | Yes |
| `sqlalchemy[asyncio]` | `>=2.0.30` | `2.1.8` | `MIT` | Yes |
| `mcp` | `>=1.3.0` | `2.3.0` | `MIT` | Yes |
| `fastmcp` | `>=2.0.0` | `4.1.8` | `Apache-2.0` | Yes |
| `typer` | `>=0.12.0` | `0.29.1` | `MIT` | Yes |
| `rich` | `>=13.7.0` | `15.0.0` | `MIT` | Yes |
| `httpx` | `>=0.27.0` | `0.28.1` | `BSD-3-Clause` | Yes |
| `python-dotenv` | `>=1.0.0` | `1.2.4` | `BSD-3-Clause` | Yes |
| `pyyaml` | `>=6.0.1` | `6.0.3` | `MIT` | Yes |
| `jsonschema` | `>=4.21.0` | `4.26.0` | `MIT` | Yes |

### 2.2 Development & Verification Dependencies (`[project.optional-dependencies.dev]`)

| Package | Constraint (`pyproject.toml`) | Locked Version (`uv.lock`) | SPDX License | Apache-2.0 Compatible |
|---|---|---|---|---|
| `pytest` | `>=8.0.0` | `9.2.0` | `MIT` | Yes |
| `pytest-asyncio` | `>=0.23.0` | `1.4.1.post1` | `Apache-2.0` | Yes |
| `pytest-cov` | `>=5.0.0` | `7.1.0` | `MIT` | Yes |
| `ruff` | `>=0.6.0` | `0.17.4` | `MIT` | Yes |

### 2.3 Container Base Images (`docker/Dockerfile` & `docker/docker-compose.yml`)

| Image | Role | Upstream License | Notes |
|---|---|---|---|
| `python:3.12-slim` | Runner base image | PSF-2.0 / Debian DFSG | Standard official Python image |
| `ghcr.io/astral-sh/uv:0.6.6` | Build-time package installer | `Apache-2.0` / `MIT` | Dual-licensed by Astral |
| `postgres:16-alpine` | Isolated relational database | PostgreSQL License (BSD/MIT-style) | Permissive OSI license |

---

## 3. Package Independence & Synthetic Data

1. **Zero Proprietary SDK Coupling:** Verified via `tests/test_isolation.py` and `scripts/scan_secrets_and_isolation.py` - zero imports, references, or runtime calls to external closed-source codebases.
2. **100% Synthetic Data:** All generated customers, employees, orders, invoices, tickets, and prompt-injection payloads use synthetic domains (`@northstar.example`, `@northstar-client.example`, `@acmecorp.example`, `@globalcorp.example`, `@example.org`) and RFC-reserved `555` phone numbers.
