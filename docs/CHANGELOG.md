# Changelog

## [1.0.0] - Initial Public Release

- Released EnterpriseSim `v1.0.0` under `Apache-2.0` (software source code, harnesses, adapters, and schemas) and `CC-BY-4.0` (task specifications and documentation).
- Included the 6-department PostgreSQL 16 transactional enterprise simulator (33 tables, 95 MCP tools on `:8001`, 101 REST endpoints on `:8000`, and sideband SQL evaluator on `:9000`) with sub-100ms `WAL_LOG` template resets and deterministic SHA-256 episode replay.
- Included all 83 benchmark tasks across 6 departments (`26` `dev_public` tasks and `57` protected evaluation tasks guarded by `SplitProtectionError`), unguided 55-tool role consoles, 4 concurrent background contention workers, and 7 runtime safety layers (`B0` through `B3-Gov`).
- Added `EnterpriseSimEnv`, `RemoteEnterpriseSimEnv`, `EnterpriseSimVecEnv`, the HTTP RL Gym server (`enterprisesim rl serve`), episode MCP stdio/SSE server (`enterprisesim rl mcp`), preflight diagnostics (`enterprisesim doctor`), and adapters for `TRL`, `verl`, `verifiers`, `Inspect AI`, `OpenEnv`, and `Harbor`.
