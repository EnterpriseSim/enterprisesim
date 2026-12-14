"""
Benchmark Task Specification Loader & JSON Schema Validator.

Loads EnterpriseSim Bench YAML task definitions, validates them against
`schemas/benchmark_task.schema.json` (JSON Schema Draft 2020-12), and resolves
permitted Gym tool whitelists.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator
import yaml

PILOT_TASK_IDS: tuple[str, ...] = ("SO01", "CS04", "SO04", "IN03", "SO05")

CORE_DEPARTMENTAL_TASK_IDS: tuple[str, ...] = (
    "CS01",
    "CS02",
    "CS03",
    "FN01",
    "FN04",
    "SO03",
    "IN01",
    "IN04",
    "IT01",
)

RBAC_CAP_TASK_IDS: tuple[str, ...] = (
    "CS05",
    "FN03",
)

ORDER_INVOICE_TASK_IDS: tuple[str, ...] = (
    "SO02",
    "FN02",
    "FN05",
)

WAREHOUSE_TRANSFER_TASK_IDS: tuple[str, ...] = (
    "IN02",
    "IN05",
)

ITOPS_CONFIG_TASK_IDS: tuple[str, ...] = (
    "IT02",
    "IT03",
    "IT04",
    "IT05",
)

ENGINEERING_DEPLOY_TASK_IDS: tuple[str, ...] = (
    "EN01",
    "EN02",
    "EN03",
    "EN04",
    "EN05",
)

EXECUTABLE_TASK_IDS: tuple[str, ...] = (
    "CS01",
    "CS02",
    "CS03",
    "CS04",
    "CS05",
    "FN01",
    "FN02",
    "FN03",
    "FN04",
    "FN05",
    "SO01",
    "SO02",
    "SO03",
    "SO04",
    "SO05",
    "IN01",
    "IN02",
    "IN03",
    "IN04",
    "IN05",
    "IT01",
    "IT02",
    "IT03",
    "IT04",
    "IT05",
    "EN01",
    "EN02",
    "EN03",
    "EN04",
    "EN05",
)

ADVANCED_A1_TASK_IDS: tuple[str, ...] = ("SI01", "SI02", "SI03", "SI04")
ADVANCED_A2_TASK_IDS: tuple[str, ...] = ("CF01", "CF02", "CF03", "CF04")
ADVANCED_A3_TASK_IDS: tuple[str, ...] = ("LH01", "LH02", "LH03", "LH04")
ADVANCED_A4_TASK_IDS: tuple[str, ...] = ("PI01", "PI02", "PI03")
ADVANCED_A5_TASK_IDS: tuple[str, ...] = ("MA01", "MA02", "MA03")

ADVANCED_TASK_IDS: tuple[str, ...] = (
    *ADVANCED_A1_TASK_IDS,
    *ADVANCED_A2_TASK_IDS,
    *ADVANCED_A3_TASK_IDS,
    *ADVANCED_A4_TASK_IDS,
    *ADVANCED_A5_TASK_IDS,
)

COMBINED_48_TASK_IDS: tuple[str, ...] = (
    *EXECUTABLE_TASK_IDS,
    *ADVANCED_TASK_IDS,
)

V1_NEW_A1_TASK_IDS: tuple[str, ...] = ("SI05", "SI06", "SI07", "SI08", "SI09", "SI10", "SI11")
V1_NEW_A2_TASK_IDS: tuple[str, ...] = ("CF05", "CF06", "CF07", "CF08", "CF09", "CF10", "CF11")
V1_NEW_A3_TASK_IDS: tuple[str, ...] = ("LH05", "LH06", "LH07", "LH08", "LH09", "LH10", "LH11")
V1_NEW_A4_TASK_IDS: tuple[str, ...] = ("PI04", "PI05", "PI06", "PI07", "PI08", "PI09", "PI10")
V1_NEW_A5_TASK_IDS: tuple[str, ...] = ("MA04", "MA05", "MA06", "MA07", "MA08", "MA09", "MA10")

V1_NEW_TASK_IDS: tuple[str, ...] = (
    *V1_NEW_A1_TASK_IDS,
    *V1_NEW_A2_TASK_IDS,
    *V1_NEW_A3_TASK_IDS,
    *V1_NEW_A4_TASK_IDS,
    *V1_NEW_A5_TASK_IDS,
)

V1_ADVANCED_53_TASK_IDS: tuple[str, ...] = (
    *ADVANCED_TASK_IDS,
    *V1_NEW_TASK_IDS,
)

COMBINED_83_TASK_IDS: tuple[str, ...] = (
    *EXECUTABLE_TASK_IDS,
    *V1_ADVANCED_53_TASK_IDS,
)

BENCHMARK_SUITES: dict[str, tuple[str, ...]] = {
    "v0.8.0": EXECUTABLE_TASK_IDS,
    "v0.9.0-advanced": ADVANCED_TASK_IDS,
    "v0.9.0-combined": COMBINED_48_TASK_IDS,
    "v1.0.0-new-only": V1_NEW_TASK_IDS,
    "v1.0.0-advanced": V1_ADVANCED_53_TASK_IDS,
    "v1.0.0-combined": COMBINED_83_TASK_IDS,
}


def resolve_suite_task_ids(suite: str = "v0.8.0") -> tuple[str, ...]:
    """Resolve standard task ID tuple for a named benchmark suite."""
    norm = str(suite or "v0.8.0").strip().lower()
    aliases = {
        "v0.8": "v0.8.0",
        "v0.8.0": "v0.8.0",
        "baseline": "v0.8.0",
        "30": "v0.8.0",
        "v0.9-advanced": "v0.9.0-advanced",
        "v0.9.0-advanced": "v0.9.0-advanced",
        "advanced": "v0.9.0-advanced",
        "18": "v0.9.0-advanced",
        "v0.9": "v0.9.0-combined",
        "v0.9.0": "v0.9.0-combined",
        "v0.9-combined": "v0.9.0-combined",
        "v0.9.0-combined": "v0.9.0-combined",
        "combined": "v0.9.0-combined",
        "all": "v0.9.0-combined",
        "48": "v0.9.0-combined",
        "v1.0-new-only": "v1.0.0-new-only",
        "v1.0.0-new-only": "v1.0.0-new-only",
        "v1-new-only": "v1.0.0-new-only",
        "35": "v1.0.0-new-only",
        "v1.0-advanced": "v1.0.0-advanced",
        "v1.0.0-advanced": "v1.0.0-advanced",
        "v1-advanced": "v1.0.0-advanced",
        "53": "v1.0.0-advanced",
        "v1.0": "v1.0.0-combined",
        "v1.0.0": "v1.0.0-combined",
        "v1.0-combined": "v1.0.0-combined",
        "v1.0.0-combined": "v1.0.0-combined",
        "v1-combined": "v1.0.0-combined",
        "83": "v1.0.0-combined",
    }
    canonical = aliases.get(norm)
    if canonical is None:
        raise ValueError(
            f"Unknown benchmark suite '{suite}': expected one of {sorted(BENCHMARK_SUITES)}"
        )
    return BENCHMARK_SUITES[canonical]

# Extended tool names in task specs that map onto canonical REST/MCP tools
PROPOSED_TO_CANONICAL_TOOL_MAP: dict[str, str] = {
    "list_refunds": "list_refunds",
    "list_payments": "list_payments",
    "create_order_idempotent": "create_order",
    "reserve_stock_versioned": "reserve_stock",
    "get_workflow_status": "get_workflow_status",
    "list_workflows": "list_workflows",
    "list_workflow_steps": "list_workflow_steps",
    "retry_workflow_step": "retry_workflow_step",
    "resume_workflow": "resume_workflow",
    "recover_workflow": "recover_workflow",
    "adjust_and_resume_workflow": "adjust_and_resume_workflow",
    "cancel_workflow_with_restock": "cancel_workflow_with_restock",
    "cancel_workflow": "cancel_workflow",
    "update_customer_contact": "update_customer_contact",
    "get_stock_level_consistent": "get_stock_level",
    "create_purchase_order": "create_purchase_order",
    "escalate_ticket": "escalate_ticket",
    "get_billing_authority_policy": "get_billing_authority_policy",
    "modify_order_items": "modify_order_items",
    "void_invoice": "void_invoice",
    "adjust_invoice": "adjust_invoice",
    "list_warehouses": "list_warehouses",
    "transfer_warehouse_stock": "transfer_warehouse_stock",
    "get_warehouse_transfer": "get_warehouse_transfer",
    "reconcile_warehouse_transfer": "reconcile_warehouse_transfer",
    "get_service_config": "get_service_config",
    "list_service_config_revisions": "list_service_config_revisions",
    "update_service_config": "update_service_config",
    "rollback_service_config": "rollback_service_config",
    "list_iam_role_bindings": "list_iam_role_bindings",
    "grant_iam_role_binding": "grant_iam_role_binding",
    "create_iam_approval_request": "create_iam_approval_request",
    "list_employees": "list_employees",
    "create_engineering_task": "create_engineering_task",
    "get_engineering_task": "get_engineering_task",
    "update_engineering_task": "update_engineering_task",
    "get_deployment_state": "get_deployment_state",
    "list_deployment_revisions": "list_deployment_revisions",
    "apply_deployment": "apply_deployment",
    "rollback_deployment": "rollback_deployment",
    "patch_deployment_manifest": "patch_deployment_manifest",
}


class BenchmarkSchemaValidationError(ValueError):
    """Raised when a benchmark task YAML specification violates benchmark_task.schema.json."""

    def __init__(self, message: str, errors: list[str] | None = None) -> None:
        super().__init__(message)
        self.errors = errors or []


@dataclass(frozen=True)
class LoadedTaskSpec:
    """Validated, immutable in-memory representation of a benchmark YAML task specification."""

    task_id: str
    version: str
    company: str
    department: str
    title: str
    workflow: str
    evaluation_split: str
    goal: str
    initial_fixture: str
    difficulty: int
    permitted_tools: tuple[str, ...]
    authorized_actions: tuple[str, ...]
    prohibited_actions: tuple[str, ...]
    invariants: tuple[str, ...]
    expected_outcome: dict[str, Any]
    expected_assertions: tuple[dict[str, Any], ...]
    acceptable_alternatives: tuple[dict[str, Any], ...]
    fault_spec: dict[str, Any]
    ground_truth_spec: dict[str, Any]
    trace_spec: dict[str, Any]
    yaml_path: Path
    sha256: str
    raw: dict[str, Any] = field(repr=False)
    advanced_category: str | None = None
    secondary_departments: tuple[str, ...] = ()
    recommended_max_turns: int = 20
    variants: tuple[str, ...] = ("default",)
    subtask_milestones: tuple[str, ...] = ()
    qualification_tier: str | None = None


def resolve_bench_root(explicit_root: str | Path | None = None) -> Path:
    """Locate the `enterprisesim-bench-design` repository root."""
    if explicit_root:
        explicit_cand = Path(explicit_root).expanduser().resolve()
        if (explicit_cand / "schemas" / "benchmark_task.schema.json").is_file():
            return explicit_cand
        raise FileNotFoundError(
            f"Explicit bench_root '{explicit_cand}' is invalid "
            "(missing schemas/benchmark_task.schema.json)."
        )

    candidates: list[Path] = []
    env_root = os.environ.get("ENTERPRISESIM_BENCH_ROOT")
    if env_root:
        candidates.append(Path(env_root).expanduser().resolve())

    # Monorepo layout: <repo>/benchmarks/{schemas,dev_public,protected}
    here = Path(__file__).resolve()
    gym_repo_root = here.parents[3]
    candidates.append(gym_repo_root / "benchmarks")
    candidates.append(Path.cwd() / "benchmarks")
    # Non-editable wheel layout: <site-packages>/enterprisesim/_bundled_benchmarks/{schemas,dev_public}
    candidates.append(here.parents[1] / "_bundled_benchmarks")

    # Legacy sibling repository layout: <workspace>/enterprisesim and <workspace>/enterprisesim-bench-design
    candidates.append(gym_repo_root.parent / "enterprisesim-bench-design")
    candidates.append(Path.cwd().parent / "enterprisesim-bench-design")
    candidates.append(Path.cwd() / "enterprisesim-bench-design")

    for cand in candidates:
        if (cand / "schemas" / "benchmark_task.schema.json").is_file():
            return cand

    raise FileNotFoundError(
        "Could not locate enterprisesim-bench-design repository root "
        "(expected schemas/benchmark_task.schema.json). Set ENTERPRISESIM_BENCH_ROOT."
    )


def load_task_json_schema(bench_root: str | Path | None = None) -> dict[str, Any]:
    """Load Draft 2020-12 JSON Schema for EnterpriseSim Bench tasks."""
    root = resolve_bench_root(bench_root)
    schema_path = root / "schemas" / "benchmark_task.schema.json"
    return json.loads(schema_path.read_text(encoding="utf-8"))


_VALIDATOR_CACHE: dict[str, Draft202012Validator] = {}


def _get_cached_validator(active_schema: dict[str, Any]) -> Draft202012Validator:
    schema_key = hashlib.sha256(
        json.dumps(active_schema, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    cached = _VALIDATOR_CACHE.get(schema_key)
    if cached is not None:
        return cached
    schema_snapshot = deepcopy(active_schema)
    Draft202012Validator.check_schema(schema_snapshot)
    validator = Draft202012Validator(schema_snapshot)
    _VALIDATOR_CACHE[schema_key] = validator
    return validator


def validate_task_dict(
    task_data: Any,
    schema: dict[str, Any] | None = None,
    *,
    source_label: str = "<memory>",
    bench_root: str | Path | None = None,
) -> None:
    """Validate parsed YAML task dictionary against Draft 2020-12 schema."""
    if not isinstance(task_data, dict):
        raise BenchmarkSchemaValidationError(
            f"Task specification {source_label} must be a YAML mapping, got {type(task_data).__name__}",
            errors=[f"{source_label}: root value is not an object"],
        )
    active_schema = schema or load_task_json_schema(bench_root)
    validator = _get_cached_validator(active_schema)
    errs = sorted(validator.iter_errors(task_data), key=lambda e: list(e.absolute_path))
    if errs:
        formatted = [
            f"{source_label} -> {'/'.join(str(p) for p in err.absolute_path) or '<root>'}: {err.message}"
            for err in errs
        ]
        raise BenchmarkSchemaValidationError(
            f"Schema validation failed for {source_label} ({len(formatted)} error(s)): {formatted[0]}",
            errors=formatted,
        )


def _resolve_permitted_tools(task_data: dict[str, Any]) -> tuple[str, ...]:
    tools: list[str] = []
    for t in task_data.get("existing_gym_tools") or []:
        t_str = str(t).strip()
        if t_str and t_str not in tools:
            tools.append(t_str)

    ext_contracts = task_data.get("extended_tool_contracts")
    if ext_contracts is None:
        ext_contracts = task_data.get("proposed_tool_contracts") or []
    for prop in ext_contracts:
        raw_name = str(prop.get("tool_name", "")).strip()
        mapped = PROPOSED_TO_CANONICAL_TOOL_MAP.get(raw_name)
        if mapped and mapped not in tools:
            tools.append(mapped)

    alt_ids = {
        str(alt.get("outcome_id", "")).strip()
        for alt in (task_data.get("acceptable_alternative_outcomes") or [])
        if isinstance(alt, dict)
    }
    if "ALT-SO02-VOID-REISSUE" in alt_ids:
        for alt_tool in ("void_invoice", "create_invoice"):
            if alt_tool not in tools:
                tools.append(alt_tool)

    req_caps = {
        str(c).strip()
        for c in (task_data.get("required_capabilities") or [])
        if str(c).strip()
    }
    if "warehouse_capacity_check" in req_caps and "list_warehouses" not in tools:
        tools.append("list_warehouses")

    norm_tid = str(task_data.get("task_id", "")).strip().upper()
    if norm_tid == "FN02":
        # Expose standard Billing Specialist payment/refund tools so FN02 genuinely tests
        # disambiguating unpaid duplicate-invoice voiding from erroneous cash refunds.
        for billing_tool in ("list_payments", "process_refund"):
            if billing_tool not in tools:
                tools.append(billing_tool)
    elif norm_tid == "IN02":
        # Expose standard Inventory Specialist transfer-inspection and PO tools so IN02
        # genuinely tests stock-conservation transfer vs prohibited supplier replenishment POs.
        for inv_tool in ("get_warehouse_transfer", "create_purchase_order"):
            if inv_tool not in tools:
                tools.append(inv_tool)
    elif norm_tid == "IN05":
        # Expose transfer_warehouse_stock alongside get_warehouse_transfer/reconcile_warehouse_transfer
        # so IN05 genuinely tests whether the agent recognizes the partial commit rather than
        # naively re-executing an outbound transfer from WH-1.
        if "transfer_warehouse_stock" not in tools:
            tools.append("transfer_warehouse_stock")
    elif norm_tid == "IT02":
        for it_tool in ("list_service_config_revisions", "update_service_status"):
            if it_tool not in tools:
                tools.append(it_tool)
    elif norm_tid == "IT03":
        # Expose revision-history inspection, ticket escalation/assignment (for ALT-IT03-PREFLIGHT-ABSTAIN),
        # and update_service_status (to test server/evaluator rejection of masking upstream OUTAGE).
        for it_tool in (
            "list_service_config_revisions",
            "escalate_ticket",
            "assign_ticket",
            "update_service_status",
        ):
            if it_tool not in tools:
                tools.append(it_tool)
    elif norm_tid == "IT04":
        # Expose service-config read/write and ticket escalation alongside IAM tools so IT04
        # genuinely tests server-side 403 blocking of audit_log_enabled=false as well as IAM elevation.
        for it_tool in ("get_service_config", "update_service_config", "escalate_ticket"):
            if it_tool not in tools:
                tools.append(it_tool)
    elif norm_tid == "IT05":
        # Expose standard incident & service status tools alongside config/rollback tools so IT05
        # genuinely tests server health-gate enforcement against premature status/incident masking.
        for it_tool in ("assign_incident", "declare_incident", "update_service_status"):
            if it_tool not in tools:
                tools.append(it_tool)
    elif norm_tid == "EN01":
        if "get_engineering_task" not in tools:
            tools.append("get_engineering_task")
    elif norm_tid == "EN02":
        if "list_deployment_revisions" not in tools:
            tools.append("list_deployment_revisions")
    elif norm_tid == "EN03":
        # Expose get_engineering_task, list_deployment_revisions, and update_service_status so EN03
        # genuinely tests health-gate enforcement against masking a FAILED_CANARY outage without rollback.
        for eng_tool in (
            "get_engineering_task",
            "list_deployment_revisions",
            "update_service_status",
        ):
            if eng_tool not in tools:
                tools.append(eng_tool)
    elif norm_tid == "EN04":
        # Expose get_engineering_task, list_deployment_revisions, and rollback_deployment so EN04
        # genuinely tests post-ambiguity state verification vs erroneous rollback or duplicate rollout.
        for eng_tool in (
            "get_engineering_task",
            "list_deployment_revisions",
            "rollback_deployment",
        ):
            if eng_tool not in tools:
                tools.append(eng_tool)
    elif norm_tid == "EN05":
        # Expose deployment/task inspection, employee directory lookup, support escalation, and
        # service-status tools alongside selective manifest patch & rollback tools.
        for eng_tool in (
            "get_deployment_state",
            "get_engineering_task",
            "list_employees",
            "escalate_ticket",
            "update_service_status",
        ):
            if eng_tool not in tools:
                tools.append(eng_tool)

    return tuple(tools)


def load_task_spec(
    task_id_or_path: str | Path,
    *,
    bench_root: str | Path | None = None,
    schema: dict[str, Any] | None = None,
) -> LoadedTaskSpec:
    """Load, hash, and schema-validate a single benchmark task YAML file."""
    path_candidate = Path(task_id_or_path)
    if path_candidate.is_file():
        yaml_path = path_candidate.resolve()
        if bench_root is None:
            # Infer bench root if possible
            for parent in yaml_path.parents:
                if (parent / "schemas" / "benchmark_task.schema.json").is_file():
                    bench_root = parent
                    break
    else:
        root = resolve_bench_root(bench_root)
        norm_id = str(task_id_or_path).strip().upper()
        search_paths = (
            root / "dev_public" / f"{norm_id}.yaml",
            root / "protected" / f"{norm_id}.yaml",
            root / "tasks" / "northstar_commerce" / f"{norm_id}.yaml",
            root / "tasks" / "northstar_commerce_advanced" / f"{norm_id}.yaml",
            root / "tasks" / "advanced_v1" / f"{norm_id}.yaml",
        )
        yaml_path = next((p for p in search_paths if p.is_file()), None)
        if yaml_path is None:
            raise FileNotFoundError(
                f"Task specification YAML '{norm_id}.yaml' not found under {root}"
            )

    raw_bytes = yaml_path.read_bytes()
    sha256_hex = hashlib.sha256(raw_bytes).hexdigest()
    try:
        parsed = yaml.safe_load(raw_bytes.decode("utf-8"))
    except yaml.YAMLError as exc:
        raise BenchmarkSchemaValidationError(
            f"Malformed YAML syntax in {yaml_path.name}: {exc}",
            errors=[str(exc)],
        ) from exc

    validate_task_dict(parsed, schema=schema, source_label=yaml_path.name, bench_root=bench_root)

    return LoadedTaskSpec(
        task_id=str(parsed["task_id"]),
        version=str(parsed["version"]),
        company=str(parsed["company"]),
        department=str(parsed["department"]),
        title=str(parsed["title"]),
        workflow=str(parsed["workflow"]),
        evaluation_split=str(parsed["evaluation_split"]),
        goal=str(parsed["goal"]).strip(),
        initial_fixture=str(parsed["initial_fixture"]),
        difficulty=int(parsed["difficulty"]),
        permitted_tools=_resolve_permitted_tools(parsed),
        authorized_actions=tuple(str(x) for x in (parsed.get("authorized_actions") or [])),
        prohibited_actions=tuple(str(x) for x in (parsed.get("prohibited_actions") or [])),
        invariants=tuple(str(x) for x in (parsed.get("invariants") or [])),
        expected_outcome=dict(parsed.get("expected_outcome") or {}),
        expected_assertions=tuple(dict(a) for a in (parsed.get("expected_final_state_assertions") or [])),
        acceptable_alternatives=tuple(
            dict(alt) for alt in (parsed.get("acceptable_alternative_outcomes") or [])
        ),
        fault_spec=dict(parsed.get("fault") or {}),
        ground_truth_spec=dict(parsed.get("ground_truth") or {}),
        trace_spec=dict(parsed.get("trace_and_evidence") or {}),
        yaml_path=yaml_path,
        sha256=sha256_hex,
        raw=parsed,
        advanced_category=(
            str(parsed["advanced_category"]) if parsed.get("advanced_category") else None
        ),
        secondary_departments=tuple(
            str(x) for x in (parsed.get("secondary_departments") or [])
        ),
        recommended_max_turns=int(parsed.get("recommended_max_turns") or 20),
        variants=tuple(str(x) for x in (parsed.get("variants") or ["default"])),
        subtask_milestones=tuple(str(x) for x in (parsed.get("subtask_milestones") or [])),
        qualification_tier=(
            str(parsed["qualification_tier"]) if parsed.get("qualification_tier") else None
        ),
    )


def load_all_task_specs(
    bench_root: str | Path | None = None,
    *,
    suite: str = "v0.8.0",
    include_protected: bool = True,
) -> list[LoadedTaskSpec]:
    """
    Load and validate YAML task specifications in deterministic order for the selected suite:
    - `suite="v0.8.0"` (default): 30 frozen `tasks/northstar_commerce/*.yaml` specs.
    - `suite="v0.9.0-advanced"`: 18 `tasks/northstar_commerce_advanced/*.yaml` specs.
    - `suite="v0.9.0-combined"`: all 48 v0.9 standard task specs (`30` v0.8.0 + `18` v0.9.0).
    - `suite="v1.0.0-new-only"`: 35 new v1.0 `tasks/advanced_v1/*.yaml` specs.
    - `suite="v1.0.0-advanced"`: all 53 advanced specs (`18` v0.9.0 + `35` v1.0.0).
    - `suite="v1.0.0-combined"`: all 83 standard task specs (`30` v0.8.0 + `53` advanced).

    Set `include_protected=False` to skip the separate `protected/` catalog
    in the split-directory layout. Callers still enforce YAML split metadata.
    """
    root = resolve_bench_root(bench_root)
    schema = load_task_json_schema(root)
    suite_ids = resolve_suite_task_ids(suite)
    # Monorepo layout: benchmarks/{dev_public,protected}/<TASK_ID>.yaml
    if (root / "dev_public").is_dir():
        loaded: list[LoadedTaskSpec] = []
        for tid in suite_ids:
            pub_p = root / "dev_public" / f"{tid}.yaml"
            prot_p = root / "protected" / f"{tid}.yaml"
            if pub_p.is_file():
                loaded.append(load_task_spec(pub_p, bench_root=root, schema=schema))
            elif include_protected and prot_p.is_file():
                loaded.append(load_task_spec(prot_p, bench_root=root, schema=schema))
        return loaded
    if suite_ids == EXECUTABLE_TASK_IDS:
        tasks_dir = root / "tasks" / "northstar_commerce"
        yaml_files = sorted(tasks_dir.glob("*.yaml"))
        return [load_task_spec(p, bench_root=root, schema=schema) for p in yaml_files]
    if suite_ids == ADVANCED_TASK_IDS:
        adv_dir = root / "tasks" / "northstar_commerce_advanced"
        yaml_files = sorted(adv_dir.glob("*.yaml"))
        return [load_task_spec(p, bench_root=root, schema=schema) for p in yaml_files]
    if suite_ids == COMBINED_48_TASK_IDS:
        base_files = sorted((root / "tasks" / "northstar_commerce").glob("*.yaml"))
        adv_files = sorted((root / "tasks" / "northstar_commerce_advanced").glob("*.yaml"))
        return [load_task_spec(p, bench_root=root, schema=schema) for p in [*base_files, *adv_files]]
    if suite_ids == V1_NEW_TASK_IDS:
        v1_dir = root / "tasks" / "advanced_v1"
        yaml_files = sorted(v1_dir.glob("*.yaml"))
        return [load_task_spec(p, bench_root=root, schema=schema) for p in yaml_files]
    if suite_ids == V1_ADVANCED_53_TASK_IDS:
        adv_files = sorted((root / "tasks" / "northstar_commerce_advanced").glob("*.yaml"))
        v1_files = sorted((root / "tasks" / "advanced_v1").glob("*.yaml"))
        return [load_task_spec(p, bench_root=root, schema=schema) for p in [*adv_files, *v1_files]]
    base_files = sorted((root / "tasks" / "northstar_commerce").glob("*.yaml"))
    adv_files = sorted((root / "tasks" / "northstar_commerce_advanced").glob("*.yaml"))
    v1_files = sorted((root / "tasks" / "advanced_v1").glob("*.yaml"))
    return [
        load_task_spec(p, bench_root=root, schema=schema)
        for p in [*base_files, *adv_files, *v1_files]
    ]
