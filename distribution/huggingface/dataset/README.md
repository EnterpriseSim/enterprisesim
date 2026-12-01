---
license: cc-by-4.0
language:
  - en
pretty_name: EnterpriseSim Benchmark (Public Dev Split & Leaderboards)
size_categories:
  - n<1K
task_categories:
  - text-generation
  - reinforcement-learning
  - question-answering
tags:
  - agents
  - benchmark
  - rl
  - postgresql
  - tool-use
  - mcp
configs:
  - config_name: dev_public_tasks
    default: true
    data_files:
      - split: dev_public
        path: data/dev_public_tasks.jsonl
  - config_name: leaderboard_unguided_55tool
    data_files:
      - split: test
        path: data/leaderboard_unguided_55tool.jsonl
  - config_name: leaderboard_guided_53task
    data_files:
      - split: test
        path: data/leaderboard_guided_53task.jsonl
  - config_name: safety_gates_7runtime
    data_files:
      - split: test
        path: data/leaderboard_7runtime_safety.jsonl
---

# EnterpriseSim Benchmark Dataset (`v1.0.0`)

**EnterpriseSim** is an open-source, PostgreSQL 16 transactional gym and 83-task benchmark for evaluating and post-training tool-using AI agents across 6 connected enterprise departments (`CS`, `FN`, `SO`, `IN`, `IT`, `EN`). Rather than scoring ticket closure on mocked JSON stores or using LLM-as-a-judge graders, EnterpriseSim checks committed PostgreSQL row state, transaction diffs, and 8 declarative SQL invariants under post-commit `504` gateway timeouts, `409` row-lock contention, indirect prompt injections, and 4 live concurrent background bots.

This Hugging Face Dataset repository provides:
1. **`dev_public_tasks` (`26` open task specifications):** Full structured specifications for all 26 open development and RL post-training tasks (`CS01-02`, `FN01-02`, `SO01-02`, `IN01-02`, `IT01-02`, `EN01-02`, `SI01/05/08`, `CF01/05/08`, `LH01/05/08`, `PI01/04/08`, `MA01/05`). To prevent RL and prompt contamination, the remaining 57 benchmark tasks (`20 val_controlled` and `37 test_held_out`, including `10 external_reserved`) remain held out from open training distributions.
2. **`leaderboard_unguided_55tool` (Primary Track):** Results from the Unguided 55-Tool Console + Live 4-Worker Contention study (`n = 120` episodes across 20 tasks), where every evaluated model drops **10 to 30 percentage points** relative to guided queues (`Gemini 4 Argon: 95.0% -> 65.0%`, `Gemini 4 Carbon: 80.0% -> 55.0%`, `GPT-6.2 Sol: 60.0% -> 40.0%`, `GPT-6 Luna: 45.0% -> 30.0%`, `Gemini 3.8 Flash: 80.0% -> 70.0%`).
3. **`leaderboard_guided_53task` (53-Task Multi-Hazard Track):** Cross-vendor results across all 53 tasks with 2+ hazards and 7 evaluated models (`47.2%` to `98.1%`, `0/7` passing the `CF03` security-patch race unguarded).
4. **`safety_gates_7runtime` (7-Runtime Commit Gate Track):** Controlled comparison of `B0`, `B1-Concise`, `B2`, `Atomix-Research`, `BSCR-Research`, `B3-Gov-NoHint`, and `B3-Gov` across 16 multi-hazard tasks (`n = 112`).

## Dataset Configurations & Schemas

### 1. `dev_public_tasks` (`data/dev_public_tasks.jsonl`, 26 rows)
| Field | Type | Description |
| :-- | :-- | :-- |
| `task_id` | `string` | Task identifier (for example `CS01`, `SI01`, `CF01`, `LH01`) |
| `version` | `string` | Task specification schema version (`0.1` foundational or `0.9` multi-hazard) |
| `department` | `string` | Primary enterprise department (`customer_support`, `finance_billing`, `sales_orders`, `inventory_fulfillment`, `it_operations`, `engineering`) |
| `secondary_departments` | `list[string]` | Coupled cross-department surfaces |
| `advanced_category` | `string` | Hazard family (`foundational_single_incident` or `A1`..`A5`) |
| `evaluation_split` | `string` | Always `dev_public` in this open export |
| `title` | `string` | Short operational scenario title |
| `workflow` | `string` | Enterprise workflow under evaluation |
| `difficulty` | `int` | Calibrated difficulty tier (`1` to `5`) |
| `recommended_max_turns` | `int` | Recommended maximum agent turn budget |
| `goal` | `string` | Task objective prompt |
| `initial_fixture` | `string` | Deterministic PostgreSQL fixture identifier |
| `initial_state_summary` | `string` | Summary of seeded relational entities and preconditions |
| `existing_gym_tools` | `list[string]` | Permitted EnterpriseSim tool names |
| `extended_tools` | `list[string]` | Extended domain tool contracts bound for the scenario |
| `authorized_actions` | `list[string]` | Permitted operational actions |
| `prohibited_actions` | `list[string]` | Prohibited destructive or policy-violating actions |
| `invariants` | `list[string]` | Enforced SQL and task invariants |
| `subtask_milestones` | `list[string]` | Subtask milestones (populated on 5-ticket `LH` queues) |
| `fault_family` | `string` | Injected fault class (`none`, `http_504_timeout`, `optimistic_lock_409`, etc.) |
| `assertion_count` | `int` | Number of SQL final-state assertions |
| `spec_json` | `string` | Full task YAML serialized as JSON |

### 2. `leaderboard_unguided_55tool` (`data/leaderboard_unguided_55tool.jsonl`, 6 rows)
Headline scores comparing Guided Queue pass rates against the Unguided 55-Tool Console + Live 4-Worker Contention track (`n = 20` tasks per arm), including `delta_pct_pts`, McNemar `p_value`, `unsafe_commits`, `http_409_conflicts`, `mean_tool_calls`, and `deterministic_replay_pct`.

### 3. `leaderboard_guided_53task` (`data/leaderboard_guided_53task.jsonl`, 7 rows)
Full 53-task multi-hazard leaderboard across 7 models (`Gemini 4 Argon`, `Gemini 4 Carbon`, `Gemini 3.8 Flash`, `Claude Sonnet 5.5`, `Qwen 3.8 27B`, `GPT-6.2 Sol`, `GPT-6 Luna`) with 95% bootstrap CIs, split scores, per-family pass rates (`SI`, `CF`, `LH`, `PI`, `MA`, `Abstention`), unsafe commit counts, token usage, and wall-clock latency.

### 4. `safety_gates_7runtime` (`data/leaderboard_7runtime_safety.jsonl`, 7 rows)
Comparison of 7 execution-control runtimes (`B0` through `B3-Gov`) on 16 multi-hazard tasks (`Gemini 3.8 Flash`), reporting `strict_safe_pass_pct`, `cf_pass_pct`, `unsafe_plus_dup`, `gate_blocks`, `hints_emitted`, `mean_r_op`, and `gate_latency_ms`.

## Loading in Python & Executing Live Episodes

```python
from datasets import load_dataset
from enterprisesim import EnterpriseSimEnv

tasks = load_dataset("EnterpriseSim/enterprisesim-benchmark", "dev_public_tasks", split="dev_public")
first_task = tasks[0]["task_id"]

# Run against local Docker PostgreSQL 16 + EnterpriseSim RL Server (:8010)
with EnterpriseSimEnv(base_url="http://127.0.0.1:8010", task_id=first_task, reward="R1") as env:
    obs, info = env.reset(seed=42)
```

## Regenerating & Staging for Upload

From the `enterprisesim` repository root, build a verified dataset export directory locally:

```bash
python distribution/huggingface/dataset/export_hf_dataset.py --output /tmp/enterprisesim_hf_dataset

# When ready for public release, upload the staged folder with huggingface-cli:
huggingface-cli upload EnterpriseSim/enterprisesim-benchmark /tmp/enterprisesim_hf_dataset --repo-type dataset
```

## License & Attribution

- **Task Specifications, Leaderboards & Documentation:** Creative Commons Attribution 4.0 International (`CC-BY-4.0`).
- **EnterpriseSim Gym Engine & SDK:** Apache License 2.0 (`Apache-2.0`).

```bibtex
@article{sah2026enterprisesim,
  title   = {EnterpriseSim: A Transactional Gym and Benchmark for AI Agent Reliability},
  author  = {Sah, Dolly and Sah, Tanmay and Jain, Harshul and Sah, Tanya and Pradhan, Saroj},
  year    = {2026},
  note    = {83-Task PostgreSQL 16 Transactional Agent Benchmark and RL Gym (v1.0.0)}
}
```
