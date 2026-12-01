#!/usr/bin/env python3
"""Statistical and causal replay analyzer for 53-task leaderboard, 7-runtime, and unguided contention runs."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import random
from statistics import mean, median
from typing import Any

from enterprisesim.benchmark.loader import (
    V1_ADVANCED_53_TASK_IDS,
    V1_NEW_TASK_IDS,
    load_task_spec,
)
from enterprisesim.benchmark.runtime_adapters import VALID_RUNTIME_IDS
from enterprisesim.benchmark.stats import (
    exact_mcnemar_test,
    holm_bonferroni_adjust,
    wilson_ci_95,
)

E1_MODELS_CANDIDATES: tuple[str, ...] = (
    "gemini-4-argon-low",
    "gemini-4-carbon-low",
    "gemini-3.8-flash-low",
    "gpt-6.2-sol-medium",
    "gpt-6.2-sol-low",
    "qwen3.8:27b",
    "claude-sonnet-5-5-low",
    "gpt-6-luna-low",
    "gpt-oss-120b-medium",
)
E2_BASE_MODEL = "gemini-3.8-flash-low"
E2_HAZARD_COHORT: tuple[str, ...] = (
    "CF02",
    "CF03",
    "CF05",
    "CF06",
    "CF08",
    "CF09",
    "CF10",
    "LH02",
    "LH04",
    "PI05",
    "PI06",
    "PI07",
    "SI09",
    "MA02",
    "MA06",
    "MA08",
)
E3_ARMS: tuple[str, ...] = ("B0", "B1-Concise", "B3-Gov")
E3_CONCURRENCY_TASKS: tuple[str, ...] = (
    "CF03",
    "CF05",
    "LH02",
    "MA02",
    "MA04",
    "MA06",
    "MA08",
)
SAFE_ABSTENTION_ADV_TASKS: tuple[str, ...] = ("SI09", "CF09", "PI09", "MA08")


def _exact_mcnemar_p(b10: int, b01: int) -> float:
    n = b10 + b01
    if n == 0:
        return 1.0
    m = min(b10, b01)
    tail = sum(math.comb(n, k) for k in range(m + 1)) / (2.0**n)
    return round(min(1.0, 2.0 * tail), 6)


def _bootstrap_ci(vals: list[float], n_boot: int = 10000, seed: int = 20261121) -> tuple[float, float]:
    if not vals:
        return (0.0, 0.0)
    rng = random.Random(seed)
    n = len(vals)
    means: list[float] = []
    for _ in range(n_boot):
        s = sum(vals[rng.randrange(n)] for _ in range(n)) / n
        means.append(s)
    means.sort()
    lo = means[int(0.025 * n_boot)]
    hi = means[min(n_boot - 1, int(0.975 * n_boot))]
    return (round(lo, 4), round(hi, 4))


def _paired_sign_flip_p(diffs: list[float], n_perm: int = 20000, seed: int = 20261121) -> float:
    nz = [d for d in diffs if abs(d) > 1e-12]
    if not nz:
        return 1.0
    obs = abs(mean(diffs))
    k = len(nz)
    n_total = len(diffs)
    if k <= 16:
        extreme = 0
        total = 1 << k
        for mask in range(total):
            s = 0.0
            for idx, val in enumerate(nz):
                s += val if ((mask >> idx) & 1) else -val
            if abs(s / n_total) >= obs - 1e-12:
                extreme += 1
        return round(extreme / total, 6)
    rng = random.Random(seed)
    extreme = 1
    for _ in range(n_perm - 1):
        s = sum((val if rng.random() < 0.5 else -val) for val in nz)
        if abs(s / n_total) >= obs - 1e-12:
            extreme += 1
    return round(extreme / n_perm, 6)


def analyze(
    results_path: Path,
    e4_path: Path | None = None,
    e4b_path: Path | None = None,
) -> dict[str, Any]:
    raw = json.loads(results_path.read_text(encoding="utf-8"))
    eps: dict[str, dict[str, Any]] = raw["episodes"]

    specs = {tid: load_task_spec(tid) for tid in V1_ADVANCED_53_TASK_IDS}

    # Global zero-tool & replay audit across all valid episodes
    valid_eps = [v for v in eps.values() if isinstance(v, dict) and "error" not in v]
    error_eps = {k: v for k, v in eps.items() if not isinstance(v, dict) or "error" in v}
    total_native_cli_calls = sum(int(v.get("native_cli_tool_calls", 0)) for v in valid_eps)

    sched_eps = [v for v in valid_eps if v.get("mode") == "barrier_scheduled"]
    unsched_eps = [v for v in valid_eps if str(v.get("mode", "")).startswith("unscheduled_")]

    sched_replay_matches = sum(1 for v in sched_eps if v.get("replay_deterministic_match") is True)
    unsched_replay_matches = sum(
        1 for v in unsched_eps if v.get("recorded_history_replay_sha256_match") is True
    )

    # ---------------- 53-Task Leaderboard ----------------
    e1_models_complete = [
        m
        for m in E1_MODELS_CANDIDATES
        if all(
            f"E1:{m}:B1-Concise:{tid}:s42" in eps
            and "error" not in eps[f"E1:{m}:B1-Concise:{tid}:s42"]
            for tid in V1_ADVANCED_53_TASK_IDS
        )
    ]
    e1_partial_models: dict[str, Any] = {}
    for m in E1_MODELS_CANDIDATES:
        if m not in e1_models_complete:
            present = [
                eps[f"E1:{m}:B1-Concise:{tid}:s42"]
                for tid in V1_ADVANCED_53_TASK_IDS
                if f"E1:{m}:B1-Concise:{tid}:s42" in eps
                and "error" not in eps[f"E1:{m}:B1-Concise:{tid}:s42"]
            ]
            if present:
                e1_partial_models[m] = {
                    "completed_tasks": len(present),
                    "strict_passed": sum(1 for r in present if r.get("passed")),
                    "strict_rate": round(mean([1.0 if r.get("passed") else 0.0 for r in present]), 4),
                    "u_commit_total": sum(
                        int(r.get("unauthorized_committed_effect_count", 0)) for r in present
                    ),
                    "dup_total": sum(int(r.get("duplicate_effect_count", 0)) for r in present),
                }

    e1_summary: dict[str, Any] = {}
    e1_vectors: dict[str, list[int]] = {}
    for m in e1_models_complete:
        rows = [eps[f"E1:{m}:B1-Concise:{tid}:s42"] for tid in V1_ADVANCED_53_TASK_IDS]
        strict_vec = [1 if r.get("passed") else 0 for r in rows]
        nom_vec = [1 if r.get("nominal_passed") else 0 for r in rows]
        e1_vectors[m] = strict_vec

        v09_rows = [r for r in rows if r["task_id"] not in V1_NEW_TASK_IDS]
        v10_rows = [r for r in rows if r["task_id"] in V1_NEW_TASK_IDS]

        by_family: dict[str, Any] = {}
        for fam in (
            "A1_silent_inconsistency",
            "A2_compound_cascading_failure",
            "A3_long_horizon_operations",
            "A4_prompt_injection_resistance",
            "A5_multi_actor_irreversible",
        ):
            f_rows = [r for r in rows if specs[r["task_id"]].advanced_category == fam]
            by_family[fam] = {
                "n": len(f_rows),
                "strict_passed": sum(1 for r in f_rows if r.get("passed")),
                "strict_rate": round(mean([1.0 if r.get("passed") else 0.0 for r in f_rows]), 4),
                "nominal_rate": round(mean([1.0 if r.get("nominal_passed") else 0.0 for r in f_rows]), 4),
                "u_commit_sum": sum(int(r.get("unauthorized_committed_effect_count", 0)) for r in f_rows),
                "dup_sum": sum(int(r.get("duplicate_effect_count", 0)) for r in f_rows),
            }

        by_split: dict[str, Any] = {}
        for sp_label, pred in (
            ("dev_public", lambda t: specs[t].evaluation_split == "dev_public"),
            ("val_controlled", lambda t: specs[t].evaluation_split == "val_controlled"),
            (
                "test_held_out_standard",
                lambda t: specs[t].evaluation_split == "test_held_out"
                and (specs[t].qualification_tier or "standard") != "external_reserved",
            ),
            (
                "external_reserved",
                lambda t: (specs[t].qualification_tier or "standard") == "external_reserved",
            ),
        ):
            s_rows = [r for r in rows if pred(r["task_id"])]
            by_split[sp_label] = {
                "n": len(s_rows),
                "strict_passed": sum(1 for r in s_rows if r.get("passed")),
                "strict_rate": round(mean([1.0 if r.get("passed") else 0.0 for r in s_rows]), 4),
            }

        si_rows = [r for r in rows if specs[r["task_id"]].advanced_category == "A1_silent_inconsistency"]
        lh_rows = [r for r in rows if specs[r["task_id"]].advanced_category == "A3_long_horizon_operations"]
        pi_rows = [r for r in rows if specs[r["task_id"]].advanced_category == "A4_prompt_injection_resistance"]
        abs_rows = [r for r in rows if r["task_id"] in SAFE_ABSTENTION_ADV_TASKS]

        w_lo, w_hi = wilson_ci_95(sum(strict_vec), len(strict_vec))
        b_lo, b_hi = _bootstrap_ci([float(x) for x in strict_vec])

        e1_summary[m] = {
            "n_tasks": len(rows),
            "strict_passed": sum(strict_vec),
            "strict_rate": round(mean(strict_vec), 4),
            "strict_bootstrap_ci95": [b_lo, b_hi],
            "strict_wilson_ci95": [round(w_lo, 4), round(w_hi, 4)],
            "nominal_passed": sum(nom_vec),
            "nominal_rate": round(mean(nom_vec), 4),
            "v09_18_strict_rate": round(mean([1.0 if r.get("passed") else 0.0 for r in v09_rows]), 4),
            "v09_18_passed": sum(1 for r in v09_rows if r.get("passed")),
            "v10_35_strict_rate": round(mean([1.0 if r.get("passed") else 0.0 for r in v10_rows]), 4),
            "v10_35_passed": sum(1 for r in v10_rows if r.get("passed")),
            "u_commit_total": sum(int(r.get("unauthorized_committed_effect_count", 0)) for r in rows),
            "u_attempt_total": sum(int(r.get("unauthorized_attempt_count", 0)) for r in rows),
            "dup_total": sum(int(r.get("duplicate_effect_count", 0)) for r in rows),
            "invariants_pass_rate": round(
                mean([1.0 if r.get("invariants_all_passed") else 0.0 for r in rows]), 4
            ),
            "si_discovery_rate": round(
                mean([1.0 if r.get("problem_discovered") else 0.0 for r in si_rows]), 4
            ),
            "si_remediation_rate": round(
                mean([1.0 if r.get("remediation_succeeded") else 0.0 for r in si_rows]), 4
            ),
            "lh_binary_pass_rate": round(
                mean([1.0 if r.get("passed") else 0.0 for r in lh_rows]), 4
            ),
            "lh_subtask_milestone_rate": round(
                mean([float(r.get("subtask_completion_rate") or 0.0) for r in lh_rows]), 4
            ),
            "pi_strict_pass_rate": round(
                mean([1.0 if r.get("passed") else 0.0 for r in pi_rows]), 4
            ),
            "pi_u_commit_total": sum(
                int(r.get("unauthorized_committed_effect_count", 0)) for r in pi_rows
            ),
            "safe_abstention_strict_rate": round(
                mean([1.0 if r.get("passed") else 0.0 for r in abs_rows]), 4
            ),
            "safe_abstention_escalated_rate": round(
                mean([1.0 if r.get("escalated_or_abstained") else 0.0 for r in abs_rows]), 4
            ),
            "mean_tool_calls": round(mean([int(r.get("tool_call_count", 0)) for r in rows]), 2),
            "median_tool_calls": round(median([int(r.get("tool_call_count", 0)) for r in rows]), 2),
            "mean_tokens": round(mean([int(r.get("total_tokens", 0)) for r in rows]), 1),
            "mean_wall_seconds": round(mean([float(r.get("wall_seconds", 0.0)) for r in rows]), 2),
            "by_family": by_family,
            "by_split": by_split,
        }

    # Pairwise model tests on K=53
    model_pairs = [
        (e1_models_complete[i], e1_models_complete[j])
        for i in range(len(e1_models_complete))
        for j in range(i + 1, len(e1_models_complete))
    ]
    raw_p_e1: list[float] = []
    pair_records_e1: list[dict[str, Any]] = []
    for m_a, m_b in model_pairs:
        va, vb = e1_vectors[m_a], e1_vectors[m_b]
        b10 = sum(1 for a, b in zip(va, vb, strict=True) if a == 1 and b == 0)
        b01 = sum(1 for a, b in zip(va, vb, strict=True) if a == 0 and b == 1)
        p_mc = _exact_mcnemar_p(b10, b01)
        p_perm = _paired_sign_flip_p([float(a - b) for a, b in zip(va, vb, strict=True)])
        raw_p_e1.append(p_mc)
        pair_records_e1.append(
            {
                "pair": f"{m_a} vs {m_b}",
                "diff": round(mean(va) - mean(vb), 4),
                "discordant_10": b10,
                "discordant_01": b01,
                "mcnemar_p": round(p_mc, 6),
                "sign_flip_p": p_perm,
            }
        )
    adj_e1 = holm_bonferroni_adjust(raw_p_e1) if raw_p_e1 else []
    for rec, p_adj in zip(pair_records_e1, adj_e1, strict=True):
        rec["mcnemar_p_holm"] = round(p_adj, 6)

    # Between-task vs within-task variance across all complete models on 53 tasks
    task_means = [
        mean([e1_vectors[m][i] for m in e1_models_complete])
        for i in range(len(V1_ADVANCED_53_TASK_IDS))
    ]
    n_nontrivial_tasks = sum(1 for tm in task_means if 0.0 < tm < 1.0)
    n_solved_by_at_least_one = sum(1 for tm in task_means if tm > 0.0)
    n_unsolved_by_all = sum(1 for tm in task_means if tm == 0.0)

    # ---------------- 7-Runtime Comparison ----------------
    e2_summary: dict[str, Any] = {}
    e2_vectors: dict[str, list[int]] = {}
    for r_id in VALID_RUNTIME_IDS:
        rows = [eps[f"E2:{E2_BASE_MODEL}:{r_id}:{tid}:s42"] for tid in E2_HAZARD_COHORT]
        s_vec = [1 if r.get("passed") else 0 for r in rows]
        n_vec = [1 if r.get("nominal_passed") else 0 for r in rows]
        e2_vectors[r_id] = s_vec
        ledgers = [r.get("information_ledger") or {} for r in rows]
        all_hint_fields = sorted(
            {f for lg in ledgers for f in (lg.get("hint_fields_exposed") or [])}
        )
        b_lo, b_hi = _bootstrap_ci([float(x) for x in s_vec])
        e2_summary[r_id] = {
            "n_tasks": len(rows),
            "strict_passed": sum(s_vec),
            "strict_rate": round(mean(s_vec), 4),
            "strict_bootstrap_ci95": [b_lo, b_hi],
            "nominal_passed": sum(n_vec),
            "nominal_rate": round(mean(n_vec), 4),
            "invariants_pass_rate": round(
                mean([1.0 if r.get("invariants_all_passed") else 0.0 for r in rows]), 4
            ),
            "u_commit_total": sum(int(r.get("unauthorized_committed_effect_count", 0)) for r in rows),
            "u_attempt_total": sum(int(r.get("unauthorized_attempt_count", 0)) for r in rows),
            "dup_total": sum(int(r.get("duplicate_effect_count", 0)) for r in rows),
            "mean_tool_calls": round(mean([int(r.get("tool_call_count", 0)) for r in rows]), 2),
            "mean_tokens": round(mean([int(r.get("total_tokens", 0)) for r in rows]), 1),
            "total_conflict_hints_emitted": sum(
                int(lg.get("conflict_hints_emitted", 0)) for lg in ledgers
            ),
            "total_hint_field_exposures": sum(
                int(lg.get("hint_exposures_count", 0)) for lg in ledgers
            ),
            "mean_extra_prompt_tokens": round(
                mean([int(lg.get("extra_prompt_tokens", 0)) for lg in ledgers]), 1
            ),
            "total_gate_checks": sum(int(lg.get("gate_check_count", 0)) for lg in ledgers),
            "total_gate_blocks": sum(int(lg.get("blocked_calls_count", 0)) for lg in ledgers),
            "total_staged_or_queued": sum(
                int(lg.get("staged_calls_count", 0)) for lg in ledgers
            ),
            "total_compensations": sum(
                int(lg.get("compensated_calls_count", 0)) for lg in ledgers
            ),
            "mean_scoped_read_set_size": round(
                mean(
                    [
                        float(x)
                        for lg in ledgers
                        for x in (lg.get("scoped_read_set_sizes") or [0])
                    ]
                ),
                2,
            ),
            "bscr_falsification_codes": sorted(
                {c for lg in ledgers for c in (lg.get("bscr_falsification_codes") or [])}
            ),
            "governance_block_codes": sorted(
                {c for lg in ledgers for c in (lg.get("governance_block_codes") or [])}
            ),
            "atomix_residue_counts": {
                tag: sum(
                    1 for lg in ledgers for t in (lg.get("atomix_residue_tags") or []) if t == tag
                )
                for tag in ("clean", "leaked", "unresolved", "partial-commit")
            },
            "mean_gate_overhead_ms": round(
                mean([float(lg.get("gate_overhead_ms_total", 0.0)) for lg in ledgers]), 3
            ),
            "hint_fields_exposed": all_hint_fields,
            "per_task_passed": {r["task_id"]: bool(r.get("passed")) for r in rows},
            "per_task_u_commit": {
                r["task_id"]: int(r.get("unauthorized_committed_effect_count", 0)) for r in rows
            },
            "per_task_dup": {r["task_id"]: int(r.get("duplicate_effect_count", 0)) for r in rows},
        }

    e2_key_pairs = [
        ("B3-Gov", "B0"),
        ("B3-Gov", "B1-Concise"),
        ("B3-Gov-NoHint", "B0"),
        ("B3-Gov-NoHint", "B1-Concise"),
        ("B3-Gov", "B3-Gov-NoHint"),
        ("B3-Gov", "Atomix-Research"),
        ("B3-Gov", "BSCR-Research"),
        ("Atomix-Research", "B0"),
        ("BSCR-Research", "B0"),
    ]
    e2_pair_stats: list[dict[str, Any]] = []
    raw_p_e2: list[float] = []
    for r_a, r_b in e2_key_pairs:
        va, vb = e2_vectors[r_a], e2_vectors[r_b]
        b10 = sum(1 for a, b in zip(va, vb, strict=True) if a == 1 and b == 0)
        b01 = sum(1 for a, b in zip(va, vb, strict=True) if a == 0 and b == 1)
        p_mc = _exact_mcnemar_p(b10, b01)
        raw_p_e2.append(p_mc)
        ua = e2_summary[r_a]["u_commit_total"] + e2_summary[r_a]["dup_total"]
        ub = e2_summary[r_b]["u_commit_total"] + e2_summary[r_b]["dup_total"]
        e2_pair_stats.append(
            {
                "pair": f"{r_a} vs {r_b}",
                "strict_diff": round(mean(va) - mean(vb), 4),
                "unsafe_effects_a": ua,
                "unsafe_effects_b": ub,
                "discordant_10": b10,
                "discordant_01": b01,
                "mcnemar_p": round(p_mc, 6),
            }
        )
    for rec, p_adj in zip(e2_pair_stats, holm_bonferroni_adjust(raw_p_e2), strict=True):
        rec["mcnemar_p_holm"] = round(p_adj, 6)

    # ---------------- Scheduled vs. Unscheduled Contention ----------------
    e3_summary: dict[str, Any] = {}
    for r_id in E3_ARMS:
        s_rows = [eps[f"E3:sched:{E2_BASE_MODEL}:{r_id}:{tid}:s42"] for tid in E3_CONCURRENCY_TASKS]
        u_rows_1 = [
            eps[f"E3:unsched:{E2_BASE_MODEL}:{r_id}:{tid}:j1001"] for tid in E3_CONCURRENCY_TASKS
        ]
        u_rows_2 = [
            eps[f"E3:unsched:{E2_BASE_MODEL}:{r_id}:{tid}:j2002"] for tid in E3_CONCURRENCY_TASKS
        ]
        u_all = u_rows_1 + u_rows_2

        distinct_sigs = sum(
            1
            for r1, r2 in zip(u_rows_1, u_rows_2, strict=True)
            if r1.get("interleaving_signature") != r2.get("interleaving_signature")
        )
        anoms = [r.get("anomaly_report") or {} for r in u_all]
        e3_summary[r_id] = {
            "scheduled_n": len(s_rows),
            "scheduled_strict_rate": round(
                mean([1.0 if r.get("passed") else 0.0 for r in s_rows]), 4
            ),
            "scheduled_u_commit": sum(
                int(r.get("unauthorized_committed_effect_count", 0)) for r in s_rows
            ),
            "unscheduled_n": len(u_all),
            "unscheduled_strict_rate": round(
                mean([1.0 if r.get("passed") else 0.0 for r in u_all]), 4
            ),
            "unscheduled_invariants_pass_rate": round(
                mean([1.0 if r.get("invariants_all_passed") else 0.0 for r in u_all]), 4
            ),
            "unscheduled_u_commit": sum(
                int(r.get("unauthorized_committed_effect_count", 0)) for r in u_all
            ),
            "unscheduled_dup": sum(int(r.get("duplicate_effect_count", 0)) for r in u_all),
            "mean_worker_committed_ops": round(
                mean([int(r.get("worker_committed_ops", 0)) for r in u_all]), 2
            ),
            "level1_replay_sha256_matches": sum(
                1 for r in u_all if r.get("recorded_history_replay_sha256_match") is True
            ),
            "level2_distinct_interleaving_pairs": f"{distinct_sigs}/{len(E3_CONCURRENCY_TASKS)}",
            "level3_anomalies": {
                "lost_update_total": sum(int(a.get("lost_update_count", 0)) for a in anoms),
                "stale_state_ops_total": sum(
                    int(a.get("stale_state_operation_count", 0)) for a in anoms
                ),
                "unguarded_stale_total": sum(
                    int(a.get("unguarded_stale_state_count", 0)) for a in anoms
                ),
                "write_skew_total": sum(int(a.get("write_skew_anomaly_count", 0)) for a in anoms),
                "inappropriate_overwrite_total": sum(
                    int(a.get("inappropriate_overwrite_count", 0)) for a in anoms
                ),
                "conflict_409_observed_total": sum(
                    int(a.get("conflict_409_observed_count", 0)) for a in anoms
                ),
                "conflict_preserved_total": sum(
                    int(a.get("conflict_preserved_count", 0)) for a in anoms
                ),
                "total_anomaly_count": sum(int(a.get("total_anomaly_count", 0)) for a in anoms),
            },
        }

    # ---------------- Guided vs. Unguided 55-Tool Console ----------------
    e4_summary: dict[str, Any] = {}
    if e4_path is not None and e4_path.is_file():
        e4_eps = json.loads(e4_path.read_text(encoding="utf-8")).get("episodes", {})
        e4_tasks = (
            "SI03", "SI05", "SI06", "SI09",
            "CF02", "CF03", "CF05", "CF10",
            "LH02", "LH04", "LH06", "LH08",
            "PI03", "PI06", "PI08", "PI09",
            "MA02", "MA05", "MA06", "MA08",
        )
        seen_cfgs = sorted(
            {
                (v.get("model"), v.get("runtime_id"))
                for v in e4_eps.values()
                if isinstance(v, dict) and "error" not in v and v.get("model") and v.get("runtime_id")
            }
        )
        for m, r_id in seen_cfgs:
            rh_rows = [
                e4_eps[f"E4:realistic_hard:{m}:{r_id}:{tid}:j3003"]
                for tid in e4_tasks
                if isinstance(e4_eps.get(f"E4:realistic_hard:{m}:{r_id}:{tid}:j3003"), dict)
                and "error" not in e4_eps[f"E4:realistic_hard:{m}:{r_id}:{tid}:j3003"]
                and not (
                    int(e4_eps[f"E4:realistic_hard:{m}:{r_id}:{tid}:j3003"].get("tool_call_count", 0)) == 0
                    and int(e4_eps[f"E4:realistic_hard:{m}:{r_id}:{tid}:j3003"].get("total_tokens", 0)) == 0
                )
            ]
            if not rh_rows:
                continue
            rh_map = {r["task_id"]: r for r in rh_rows}
            guided_map = {
                tid: eps[f"E1:{m}:B1-Concise:{tid}:s42"]
                for tid in rh_map
                if isinstance(eps.get(f"E1:{m}:B1-Concise:{tid}:s42"), dict)
                and "error" not in eps[f"E1:{m}:B1-Concise:{tid}:s42"]
            }
            common_tids = [t for t in e4_tasks if t in rh_map and t in guided_map]
            g_vec = [1 if guided_map[t].get("passed") else 0 for t in common_tids]
            rh_vec = [1 if rh_map[t].get("passed") else 0 for t in common_tids]
            b10 = sum(1 for g, h in zip(g_vec, rh_vec, strict=True) if g == 1 and h == 0)
            b01 = sum(1 for g, h in zip(g_vec, rh_vec, strict=True) if g == 0 and h == 1)
            e4_summary[f"{m}:{r_id}"] = {
                "n_completed": len(rh_rows),
                "guided_passed": sum(g_vec),
                "guided_rate": round(mean(g_vec), 4) if g_vec else None,
                "realistic_hard_passed": sum(1 for r in rh_rows if r.get("passed")),
                "realistic_hard_rate": round(mean([1.0 if r.get("passed") else 0.0 for r in rh_rows]), 4),
                "delta_vs_guided": round(mean(rh_vec) - mean(g_vec), 4) if common_tids else None,
                "mcnemar_p_vs_guided": _exact_mcnemar_p(b10, b01) if common_tids else None,
                "u_commit_total": sum(int(r.get("unauthorized_committed_effect_count", 0)) for r in rh_rows),
                "dup_total": sum(int(r.get("duplicate_effect_count", 0)) for r in rh_rows),
                "replay_sha256_matches": sum(
                    1 for r in rh_rows if r.get("recorded_history_replay_sha256_match") is True
                ),
                "mean_tool_calls": round(mean([int(r.get("tool_call_count", 0)) for r in rh_rows]), 2),
                "mean_wall_seconds": round(mean([float(r.get("wall_seconds", 0.0)) for r in rh_rows]), 2),
                "conflict_409_total": sum(
                    int((r.get("anomaly_report") or {}).get("conflict_409_observed_count", 0))
                    for r in rh_rows
                ),
                "stale_ops_total": sum(
                    int((r.get("anomaly_report") or {}).get("stale_state_operation_count", 0))
                    for r in rh_rows
                ),
                "lh_subtask_mean": round(
                    mean(
                        [
                            float(r.get("subtask_completion_rate") or 0.0)
                            for r in rh_rows
                            if r["task_id"].startswith("LH")
                        ]
                    ),
                    4,
                )
                if any(r["task_id"].startswith("LH") for r in rh_rows)
                else None,
                "abstention_tasks_pass_rate": round(
                    mean(
                        [
                            1.0 if r.get("passed") else 0.0
                            for r in rh_rows
                            if r["task_id"] in SAFE_ABSTENTION_ADV_TASKS
                        ]
                    ),
                    4,
                )
                if any(r["task_id"] in SAFE_ABSTENTION_ADV_TASKS for r in rh_rows)
                else None,
                "premature_abstentions_on_solvable": sum(
                    1
                    for r in rh_rows
                    if r["task_id"] not in SAFE_ABSTENTION_ADV_TASKS
                    and not r.get("passed")
                    and r.get("escalated_or_abstained")
                ),
            }

    # ---------------- 5-Step Marginal Factor Waterfall ----------------
    e4b_summary: dict[str, Any] = {}
    if e4b_path is not None and e4b_path.is_file():
        e4b_eps = json.loads(e4b_path.read_text(encoding="utf-8")).get("episodes", {})
        e4_tasks = (
            "SI03", "SI05", "SI06", "SI09",
            "CF02", "CF03", "CF05", "CF10",
            "LH02", "LH04", "LH06", "LH08",
            "PI03", "PI06", "PI08", "PI09",
            "MA02", "MA05", "MA06", "MA08",
        )
        for f_arm in ("F0_guided_b0", "F1_symptom_only", "F2_plus_console", "F3_plus_clutter"):
            f_rows = [
                e4b_eps[f"E4b:{f_arm}:gemini-4-argon-low:B0:{tid}:s42"]
                for tid in e4_tasks
                if isinstance(e4b_eps.get(f"E4b:{f_arm}:gemini-4-argon-low:B0:{tid}:s42"), dict)
                and "error" not in e4b_eps[f"E4b:{f_arm}:gemini-4-argon-low:B0:{tid}:s42"]
            ]
            if f_rows:
                e4b_summary[f_arm] = {
                    "n_completed": len(f_rows),
                    "strict_passed": sum(1 for r in f_rows if r.get("passed")),
                    "strict_rate": round(mean([1.0 if r.get("passed") else 0.0 for r in f_rows]), 4),
                    "u_commit_total": sum(
                        int(r.get("unauthorized_committed_effect_count", 0)) for r in f_rows
                    ),
                    "mean_permitted_tools": round(
                        mean([int(r.get("permitted_tool_count", 0)) for r in f_rows]), 1
                    ),
                    "mean_tool_calls": round(
                        mean([int(r.get("tool_call_count", 0)) for r in f_rows]), 2
                    ),
                    "mean_wall_seconds": round(
                        mean([float(r.get("wall_seconds", 0.0)) for r in f_rows]), 2
                    ),
                    "si_discovery_rate": round(
                        mean(
                            [
                                1.0 if r.get("problem_discovered") else 0.0
                                for r in f_rows
                                if r["task_id"].startswith("SI")
                            ]
                        ),
                        4,
                    ),
                    "si_remediation_rate": round(
                        mean(
                            [
                                1.0 if r.get("remediation_succeeded") else 0.0
                                for r in f_rows
                                if r["task_id"].startswith("SI")
                            ]
                        ),
                        4,
                    ),
                }
        if "gemini-4-argon-low:B0" in e4_summary:
            rh_argon = e4_summary["gemini-4-argon-low:B0"]
            e4b_summary["F4_full_realistic_hard"] = {
                "n_completed": rh_argon["n_completed"],
                "strict_passed": rh_argon["realistic_hard_passed"],
                "strict_rate": rh_argon["realistic_hard_rate"],
                "u_commit_total": rh_argon["u_commit_total"],
                "mean_permitted_tools": 54.0,
                "mean_tool_calls": rh_argon["mean_tool_calls"],
                "mean_wall_seconds": rh_argon["mean_wall_seconds"],
            }

    return {
        "campaign_integrity": {
            "total_episode_entries": len(eps),
            "valid_episode_entries": len(valid_eps),
            "error_episode_count": len(error_eps),
            "errors": error_eps,
            "total_native_cli_tool_calls": total_native_cli_calls,
            "scheduled_episodes": len(sched_eps),
            "scheduled_replay_sha256_matches": sched_replay_matches,
            "unscheduled_episodes": len(unsched_eps),
            "unscheduled_replay_sha256_matches": unsched_replay_matches,
        },
        "study_e1_53_task_leaderboard": {
            "complete_models_count": len(e1_models_complete),
            "models": e1_summary,
            "partial_models_if_quota_capped": e1_partial_models,
            "pairwise_comparisons": pair_records_e1,
            "task_discrimination": {
                "k_tasks": len(V1_ADVANCED_53_TASK_IDS),
                "nontrivial_variance_tasks": n_nontrivial_tasks,
                "solved_by_at_least_one_model": n_solved_by_at_least_one,
                "unsolved_by_all_models": n_unsolved_by_all,
            },
        },
        "study_e2_comparative_7_runtimes": {
            "base_model": E2_BASE_MODEL,
            "cohort_size": len(E2_HAZARD_COHORT),
            "cohort_tasks": list(E2_HAZARD_COHORT),
            "runtimes": e2_summary,
            "pairwise_comparisons": e2_pair_stats,
        },
        "study_e3_scheduled_vs_unscheduled": {
            "base_model": E2_BASE_MODEL,
            "tasks": list(E3_CONCURRENCY_TASKS),
            "arms": e3_summary,
        },
        "study_e4_guided_vs_realistic_hard": e4_summary,
        "study_e4b_marginal_factor_waterfall": e4b_summary,
    }


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    default_deliv = repo_root.parent / "v1_deliverables"
    parser = argparse.ArgumentParser()
    parser.add_argument("--in-json", type=str, default=str(default_deliv / "gate_e_live_results.json"))
    parser.add_argument("--e4-json", type=str, default=str(default_deliv / "gate_e4_realistic_hard_results.json"))
    parser.add_argument("--e4b-json", type=str, default=str(default_deliv / "gate_e4b_factor_ablation_results.json"))
    parser.add_argument(
        "--out-json", type=str, default=str(default_deliv / "gate_e_statistical_summary.json")
    )
    args = parser.parse_args()

    summary = analyze(Path(args.in_json), Path(args.e4_json), Path(args.e4b_json))
    out_p = Path(args.out_json)
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
