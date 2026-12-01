# CLAUDE.md

See [AGENTS.md](AGENTS.md) for the complete EnterpriseSim repository architecture, 8 PostgreSQL invariants, `EnterpriseSimEnv` Gymnasium contract, and test suite commands.

## Agent-First Quick Reference

- Always pass `--json` when calling CLI inspection commands so outputs stay compact and structured:
  - `enterprisesim doctor --json`
  - `enterprisesim status --json`
  - `enterprisesim rl tasks --json`
  - `enterprisesim rl smoke --task CS01 --seed 42 --json`
- To play an isolated episode directly over MCP (`stdio`), use `.mcp.json` or run `enterprisesim rl mcp --task CS01 --seed 42 --runtime B3-Gov`.
- In Python loops, call `env.openai_tools()` or `env.anthropic_tools()` and dispatch model tool calls via `env.step_tool_call(call)` (or `await env.astep_tool_call(call)`).
- Framework adapters live in `examples/adapters/` (`verifiers_enterprisesim`, `inspect_ai_enterprisesim`, `openenv_enterprisesim`, `harbor_enterprisesim`).
- To evaluate an external agent end to end on EnterpriseSim, load [skills/evaluate-on-enterprisesim/SKILL.md](skills/evaluate-on-enterprisesim/SKILL.md).
- Keep `src/enterprisesim/rl/` free of trainer dependencies (`torch`, `trl`, `verl`, `vllm`, `ray`). Trainer loops live in `examples/rl_integrations/`.
- Run `ruff check src tests` and `pytest -q` before finishing code changes.
