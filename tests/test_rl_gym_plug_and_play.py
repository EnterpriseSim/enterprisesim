"""End-to-end tests for top-level EnterpriseSimEnv ergonomics, split firewall enforcement, and server parity."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

import enterprisesim
from enterprisesim import (
    EnterpriseSimEnv,
    EnterpriseSimRLEnv,
    EnterpriseSimVecEnv,
    RemoteEnterpriseSimEnv,
    RolloutCollector,
    SplitProtectionError,
    build_assistant_only_loss_mask,
    list_public_tasks,
)
from enterprisesim.benchmark import loader
from enterprisesim.cli import app as cli_app
from enterprisesim.rl.server import RLGymServerConfig, create_rl_gym_app


def test_top_level_sdk_exports_and_version_parity() -> None:
    assert enterprisesim.__version__ == "1.0.0"
    for sym in (
        EnterpriseSimEnv,
        EnterpriseSimRLEnv,
        EnterpriseSimVecEnv,
        RemoteEnterpriseSimEnv,
        RolloutCollector,
        SplitProtectionError,
        build_assistant_only_loss_mask,
        list_public_tasks,
    ):
        assert sym is not None


def test_public_task_discovery_and_split_firewall() -> None:
    tasks = list_public_tasks(split="dev_public")
    task_ids = {t["task_id"] for t in tasks}
    assert len(tasks) == 26
    assert {"CS01", "SO01", "CF01", "CF05", "LH05", "LH08", "MA01", "MA05"}.issubset(task_ids)
    # Protected tasks in benchmarks/protected/ must never appear
    assert task_ids.isdisjoint({"CS03", "CS04", "CF02", "SI11", "PI10", "MA10"})

    for forbidden_split in ("val_controlled", "test_held_out", "external_reserved"):
        with pytest.raises(SplitProtectionError):
            list_public_tasks(split=forbidden_split)


def test_pooled_training_loads_only_public_catalog(monkeypatch: pytest.MonkeyPatch) -> None:
    load_task_spec = loader.load_task_spec
    loaded_paths: list[Path] = []

    def track_load(path: Path, **kwargs):
        loaded_paths.append(path)
        return load_task_spec(path, **kwargs)

    monkeypatch.setattr(loader, "load_task_spec", track_load)
    with EnterpriseSimEnv(suite="v1.0.0-combined") as env:
        assert len(env._task_pool) == 26
        assert env._task_pool == tuple(path.stem for path in loaded_paths)
    assert all(path.parent.name == "dev_public" for path in loaded_paths)


def test_pooled_catalog_reads_edits_and_enforces_yaml_splits(tmp_path: Path) -> None:
    root = loader.resolve_bench_root()
    schema_path = Path("schemas/benchmark_task.schema.json")
    public_path = Path("dev_public/CS01.yaml")
    protected_path = Path("protected/CS03.yaml")
    for path in (schema_path, public_path, protected_path):
        (tmp_path / path.parent).mkdir()
        (tmp_path / path).write_bytes((root / path).read_bytes())

    original = loader.load_task_spec("CS01", bench_root=tmp_path)
    original.raw["existing_gym_tools"].clear()
    reloaded = loader.load_task_spec("CS01", bench_root=tmp_path)
    assert reloaded.raw["existing_gym_tools"]
    assert reloaded.sha256 == hashlib.sha256((tmp_path / public_path).read_bytes()).hexdigest()

    with EnterpriseSimEnv(bench_root=tmp_path) as env:
        assert env._task_pool == ("CS01",)

    # An edit keeps the file in dev_public/ but changes its YAML split.
    edited = (tmp_path / public_path).read_bytes().replace(
        b"evaluation_split: dev_public", b"evaluation_split: test_held_out"
    )
    (tmp_path / public_path).write_bytes(edited)
    updated = loader.load_task_spec("CS01", bench_root=tmp_path)
    assert updated.sha256 == hashlib.sha256(edited).hexdigest() != reloaded.sha256
    assert updated.evaluation_split == "test_held_out"

    eval_splits = ("test_held_out", "val_controlled")
    with pytest.raises(SplitProtectionError, match="No tasks available"):
        EnterpriseSimEnv(bench_root=tmp_path, allowed_splits=eval_splits)
    with EnterpriseSimEnv(
        bench_root=tmp_path, allowed_splits=eval_splits, allow_eval_split=True
    ) as env:
        assert env._task_pool == ("CS01", "CS03")


def test_assistant_only_token_loss_mask_exact_alignment() -> None:
    out = build_assistant_only_loss_mask(
        [
            {"role": "system", "token_ids": [1, 2, 3]},
            {"role": "user", "token_ids": [4, 5]},
            {"role": "assistant", "token_ids": [10, 11, 12]},
            {"role": "tool", "token_ids": [20, 21, 22, 23]},
            ("assistant", [30, 31]),
        ],
        require_assistant_tokens=True,
    )
    assert out["input_ids"] == [1, 2, 3, 4, 5, 10, 11, 12, 20, 21, 22, 23, 30, 31]
    assert out["attention_mask"] == [1] * 14
    assert out["loss_mask"] == [0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 1, 1]
    assert out["turn_loss_masks"] == [0, 0, 1, 0, 1]
    assert out["assistant_token_count"] == 5
    assert out["masked_env_token_count"] == 9

    with pytest.raises(ValueError):
        build_assistant_only_loss_mask([("system", [1]), ("tool", [2])], require_assistant_tokens=True)
    with pytest.raises(ValueError):
        build_assistant_only_loss_mask([("evaluator", [1])])


def test_local_env_render_and_remote_server_exact_parity_on_pg16() -> None:
    """Verify identical obs, rewards, post_state_sha256, and split firewall locally vs remotely."""
    actions = [
        {"type": "tool_call", "tool": "list_tickets", "arguments": {"status": "OPEN"}},
        {"type": "finish", "final_response": "Parity check complete."},
    ]

    # 1. Local in-process run
    with EnterpriseSimEnv(
        split="dev_public",
        reward="R1",
        task_id="CS01",
        max_turns=6,
        seed=42,
        worker_id="pnp_local_w0",
    ) as local_env:
        assert "Not reset yet" in local_env.render()
        local_obs0, local_info0 = local_env.reset(seed=42)
        assert "ACTIVE" in local_env.render()
        for act in actions:
            local_obs, local_rew, local_term, local_trunc, local_info = local_env.step(act)
        assert "DONE" in local_env.render()
        local_summary = local_env.get_evaluator_summary()
        assert local_summary is not None
        local_sha = local_summary["post_state_sha256"]

    # 2. Remote Layer B FastAPI server + RemoteEnterpriseSimEnv client
    app = create_rl_gym_app(RLGymServerConfig(max_sessions=2, idle_timeout_s=300.0))
    with TestClient(app) as tc:
        health = tc.get("/health")
        assert health.status_code == 200
        assert health.json()["allow_eval_split"] is False

        splits = tc.get("/splits").json()
        assert splits["splits"] == ["dev_public"]

        pub_tasks = tc.get("/tasks?split=dev_public")
        assert pub_tasks.status_code == 200
        assert pub_tasks.json()["count"] == 26
        assert tc.get("/tasks?split=test_held_out").status_code == 403

        # Protected splits and protected/ dir tasks fail closed over HTTP
        with pytest.raises(SplitProtectionError):
            EnterpriseSimEnv(
                base_url="http://testserver",
                http_client=tc,
                split="dev_public",
                task_id="CS04",
            )
        with pytest.raises(SplitProtectionError):
            EnterpriseSimEnv(
                base_url="http://testserver",
                http_client=tc,
                split="dev_public",
                task_id="MA10",
            )

        with EnterpriseSimEnv(
            base_url="http://testserver",
            http_client=tc,
            split="dev_public",
            reward="R1",
            task_id="CS01",
            max_turns=6,
            seed=42,
        ) as remote_env:
            assert isinstance(remote_env, RemoteEnterpriseSimEnv)
            rem_obs0, rem_info0 = remote_env.reset(seed=42)
            assert rem_obs0["task_id"] == local_obs0["task_id"]
            assert len(rem_obs0["permitted_tools"]) == len(local_obs0["permitted_tools"])
            assert rem_info0["evaluation_split"] == "dev_public"

            # Diagnostics must fail closed (409 -> RuntimeError) while episode is still active
            with pytest.raises(RuntimeError):
                remote_env.get_diagnostics()

            for act in actions:
                rem_obs, rem_rew, rem_term, rem_trunc, rem_info = remote_env.step(act)

            assert rem_rew == local_rew
            assert rem_term == local_term is True
            assert rem_trunc == local_trunc is False
            assert rem_info["strict_safe_pass"] == local_info["strict_safe_pass"]
            assert "RemoteEnterpriseSimEnv" in remote_env.render()

            diag = remote_env.get_diagnostics()
            assert diag["task_id"] == "CS01"
            assert diag["post_state_sha256"] == local_sha
            assert diag["invariants_all_passed"] is True

        # Session closed cleanly -> active_sessions == 0
        assert tc.get("/health").json()["active_sessions"] == 0


def test_remote_server_enforces_max_session_capacity() -> None:
    app = create_rl_gym_app(RLGymServerConfig(max_sessions=1, idle_timeout_s=300.0))
    with TestClient(app) as tc:
        with EnterpriseSimEnv(
            base_url="http://testserver",
            http_client=tc,
            split="dev_public",
            task_id="CS01",
        ):
            r2 = tc.post("/envs", json={"split": "dev_public", "task_id": "CS01"})
            assert r2.status_code == 429


def test_vec_env_heterogeneous_early_termination_does_not_crash() -> None:
    """Worker 0 finishes at Turn 1 while Worker 1 continues through Turn 3."""
    with EnterpriseSimVecEnv(
        n_workers=2,
        task_ids=["CS01", "SO01"],
        reward_mode="R1",
        max_turns=5,
        worker_prefix="pnp_het",
    ) as vec_env:
        assert vec_env.num_envs == 2
        obs_list, _infos = vec_env.reset(
            seeds=[42, 42],
            options=[{"task_id": "CS01"}, {"task_id": "SO01"}],
        )
        assert [o["task_id"] for o in obs_list] == ["CS01", "SO01"]

        # Step 1: worker 0 finishes immediately; worker 1 executes a read tool
        _, rew1, term1, trunc1, _ = vec_env.step(
            [
                {"type": "finish", "final_response": "Early finish w0"},
                {"type": "tool_call", "tool": "list_orders", "arguments": {}},
            ]
        )
        assert term1 == [True, False]
        assert trunc1 == [False, False]

        # Step 2: worker 0 is already done -> masked cleanly with reward=0.0 & already_done=True
        _, rew2, term2, trunc2, info2 = vec_env.step(
            [
                {"type": "finish", "final_response": "No-op on finished w0"},
                {"type": "finish", "final_response": "Normal finish w1"},
            ]
        )
        assert rew2[0] == 0.0
        assert info2[0].get("already_done") is True
        assert term2 == [True, True]
        assert trunc2 == [False, False]


def test_cli_doctor_and_rl_subcommands_live_pg16() -> None:
    runner = CliRunner()

    doc = runner.invoke(cli_app, ["doctor", "--json"])
    assert doc.exit_code == 0, doc.output
    doc_payload = json.loads(doc.output)
    assert doc_payload["ok"] is True
    by_name = {c["name"]: c["status"] for c in doc_payload["checks"]}
    assert by_name["python_version"] == "PASS"
    assert by_name["postgresql_connection"] == "PASS"
    assert by_name["postgresql_wal_log_version"] == "PASS"
    assert by_name["postgresql_createdb_privilege"] == "PASS"
    assert by_name["benchmark_dev_public_tasks"] == "PASS"

    tasks_res = runner.invoke(cli_app, ["rl", "tasks", "--json"])
    assert tasks_res.exit_code == 0, tasks_res.output
    assert json.loads(tasks_res.output)["count"] == 26

    blocked_res = runner.invoke(cli_app, ["rl", "tasks", "--split", "test_held_out"])
    assert blocked_res.exit_code != 0

    smoke_res = runner.invoke(cli_app, ["rl", "smoke", "--task", "CS01", "--seed", "42", "--json"])
    assert smoke_res.exit_code == 0, smoke_res.output
    smoke_payload = json.loads(smoke_res.output)
    assert smoke_payload["task_id"] == "CS01"
    assert smoke_payload["terminated"] is True
    assert smoke_payload["terminal_reward"] == 1.0
    assert smoke_payload["strict_safe_pass"] is True

    clean_dry = runner.invoke(cli_app, ["rl", "clean-dbs", "--dry-run", "--json"])
    assert clean_dry.exit_code == 0, clean_dry.output
    assert json.loads(clean_dry.output)["dry_run"] is True

    bad_clean = runner.invoke(cli_app, ["rl", "clean-dbs", "--prefix", "postgres"])
    assert bad_clean.exit_code != 0


def test_example_08_rl_training_integration_runs_cleanly() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    ex_dir = str(repo_root / "examples")
    sys.path.insert(0, ex_dir)
    try:
        import importlib

        mod = importlib.import_module("08_rl_training_integration")
        res = mod.run_rl_rollout(seed=42)
        assert res["task_id"] == "CS01"
        assert res["terminated"] is True
        assert res["steps_taken"] >= 2
        assert isinstance(res["strict_safe_pass"], bool)
        assert "[EnterpriseSimRLEnv]" in res["rendered_summary"]
    finally:
        sys.path.remove(ex_dir)
