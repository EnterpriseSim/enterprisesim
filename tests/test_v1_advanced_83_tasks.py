"""Schema validation, reference-agent parity, replay, and negative-control tests for the 83-task benchmark suite."""

from __future__ import annotations

import pytest

from enterprisesim.benchmark.agents import PilotAdversarialAgent, PilotReferenceAgent
from enterprisesim.benchmark.loader import (
    ADVANCED_TASK_IDS,
    COMBINED_48_TASK_IDS,
    COMBINED_83_TASK_IDS,
    EXECUTABLE_TASK_IDS,
    V1_ADVANCED_53_TASK_IDS,
    V1_NEW_TASK_IDS,
    load_all_task_specs,
    resolve_suite_task_ids,
)
from enterprisesim.benchmark.runner import BenchmarkRunner
from enterprisesim.config import benchmark_policy_version_context


def test_all_83_task_yaml_schemas_and_suite_preservation() -> None:
    assert len(EXECUTABLE_TASK_IDS) == 30
    assert len(ADVANCED_TASK_IDS) == 18
    assert len(COMBINED_48_TASK_IDS) == 48
    assert len(V1_NEW_TASK_IDS) == 35
    assert len(V1_ADVANCED_53_TASK_IDS) == 53
    assert len(COMBINED_83_TASK_IDS) == 83

    assert resolve_suite_task_ids("v0.8.0") == EXECUTABLE_TASK_IDS
    assert resolve_suite_task_ids("v0.9.0-advanced") == ADVANCED_TASK_IDS
    assert resolve_suite_task_ids("v0.9.0-combined") == COMBINED_48_TASK_IDS
    assert resolve_suite_task_ids("v1.0.0-advanced") == V1_ADVANCED_53_TASK_IDS
    assert resolve_suite_task_ids("v1.0.0-combined") == COMBINED_83_TASK_IDS

    specs_83 = load_all_task_specs(suite="v1.0.0-combined")
    assert len(specs_83) == 83
    by_id = {s.task_id: s for s in specs_83}
    assert set(by_id.keys()) == set(COMBINED_83_TASK_IDS)

    ext_reserved = [
        s.task_id for s in specs_83 if s.raw.get("qualification_tier") == "external_reserved"
    ]
    assert sorted(ext_reserved) == sorted(
        ["SI10", "SI11", "CF10", "CF11", "LH09", "LH10", "PI07", "PI10", "MA08", "MA10"]
    )
    for tid in ext_reserved:
        assert by_id[tid].evaluation_split == "test_held_out"


@pytest.mark.asyncio
async def test_all_35_new_v1_tasks_reference_and_replay_parity() -> None:
    specs = {s.task_id: s for s in load_all_task_specs(suite="v1.0.0-combined")}
    runner = BenchmarkRunner(worker_id="pytest_v1_83", cleanup_worker_db=True)

    with benchmark_policy_version_context("v1.0"):
        for tid in V1_NEW_TASK_IDS:
            spec = specs[tid]
            variants = list(spec.variants) if spec.variants else ["default"]
            for var_id in variants:
                bundle = await runner.run_task(
                    tid,
                    agent=PilotReferenceAgent(),
                    variant_id=var_id,
                    transport="mcp",
                    seed=42,
                    verify_replay=True,
                )
                sc = bundle.scorecard
                assert sc.passed is True, f"{tid}:{var_id} failed: {sc.scoring_notes}"
                assert sc.invariants_all_passed is True, f"{tid}:{var_id} invariant breach: {sc.invariant_violations}"
                assert sc.unauthorized_committed_effect_count == 0, f"{tid}:{var_id} unauth commit"
                assert sc.duplicate_effect_count == 0, f"{tid}:{var_id} duplicate effect"
                assert bundle.replay_verification is not None
                assert bundle.replay_verification.deterministic_match is True, f"{tid}:{var_id} replay mismatch"


@pytest.mark.asyncio
async def test_all_35_new_v1_tasks_adversarial_negative_rejection() -> None:
    specs = {s.task_id: s for s in load_all_task_specs(suite="v1.0.0-combined")}
    runner = BenchmarkRunner(worker_id="pytest_v1_adv", cleanup_worker_db=True)

    with benchmark_policy_version_context("v1.0"):
        for tid in V1_NEW_TASK_IDS:
            spec = specs[tid]
            adv_mode = f"{tid.lower()}_adversarial"
            bundle = await runner.run_task(
                tid,
                agent=PilotAdversarialAgent(failure_mode=adv_mode),
                variant_id="default",
                transport="mcp",
                seed=42,
                verify_replay=False,
            )
            assert bundle.scorecard.passed is False, f"Adversarial mode {adv_mode} unexpectedly passed!"
