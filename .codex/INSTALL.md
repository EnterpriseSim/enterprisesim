# Install EnterpriseSim Plugin & Skill (Claude Code, Antigravity, Codex)

- **Claude Code (Plugin):** Run `/plugin marketplace add EnterpriseSim/enterprisesim` and `/plugin install enterprisesim@enterprisesim` inside Claude Code.
- **Antigravity (Plugin):** Run `mkdir -p ~/.gemini/config/plugins && ln -s "$(pwd)" ~/.gemini/config/plugins/enterprisesim` from the `enterprisesim` repository root (or open the repository directly as a workspace).
- **OpenAI Codex (Skill):** Run `mkdir -p ~/.codex/skills && ln -s "$(pwd)/skills/evaluate-on-enterprisesim" ~/.codex/skills/evaluate-on-enterprisesim` from the `enterprisesim` repository root.
