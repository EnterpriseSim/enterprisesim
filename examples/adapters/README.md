# Thin Framework Adapters (`OpenEnv`, `Harbor`, `verifiers`, & `Inspect AI`)

These adapters integrate EnterpriseSim with leading open-source agent evaluation and RL environment ecosystems **without duplicating task logic or SQL reward evaluators**.

All adapters enforce `split="dev_public"` (`26` public tasks; protected evaluation splits fail closed with `SplitProtectionError`).

---

## 1. Prime Intellect `verifiers` (`examples/adapters/verifiers_enterprisesim/`)

Targets Prime Intellect's [**verifiers**](https://github.com/PrimeIntellect-ai/verifiers) (`load_environment(...)` + `Rubric` with primary `R1` reward and `0.0`-weight diagnostic metrics for `strict_safe_pass`, `zero_unsafe_commits`, `zero_duplicate_effects`, and `invariants_passed`).

```bash
python -m examples.adapters.verifiers_enterprisesim.env --smoke-check
```

---

## 2. UK AISI `Inspect AI` (`examples/adapters/inspect_ai_enterprisesim/`)

Targets [**Inspect AI**](https://github.com/UKGovernmentBEIS/inspect_ai) (`@task def enterprisesim_dev_public(...)`, stateful per-sample `EnterpriseSimEnv` tool loop, and PostgreSQL SQL `@scorer`).

```bash
# Zero-dependency smoke check:
python -m examples.adapters.inspect_ai_enterprisesim.task --smoke-check

# Full evaluation with inspect-ai installed:
inspect eval examples/adapters/inspect_ai_enterprisesim/task.py --model openai/gpt-4.1
```

---

## 3. OpenEnv (`examples/adapters/openenv_enterprisesim/`)

Targets Meta / Hugging Face [**OpenEnv**](https://github.com/openenv/OpenEnv) (`Environment`, `create_app`, and `EnvClient`).

```bash
python -m examples.adapters.openenv_enterprisesim.client --smoke-check
uvicorn examples.adapters.openenv_enterprisesim.app:app --factory --host 127.0.0.1 --port 8011
```

---

## 4. Harbor (`examples/adapters/harbor_enterprisesim/`)

Targets [**Harbor**](https://github.com/laude-institute/harbor) (`task.toml`, `instruction.md`, `environment/docker-compose.yaml`, `tests/test.sh` writing `/logs/verifier/reward.txt` & `reward.json`).

```bash
python examples/adapters/harbor_enterprisesim/generate_harbor_tasks.py \
  --output /tmp/enterprisesim_harbor_tasks --tasks CS01 --verify-local
```
