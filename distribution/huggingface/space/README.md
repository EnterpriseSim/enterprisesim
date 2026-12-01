---
title: EnterpriseSim Leaderboard
emoji: 🏛️
colorFrom: blue
colorTo: yellow
sdk: gradio
sdk_version: 5.12.0
python_version: "3.12"
app_file: app.py
pinned: true
license: apache-2.0
short_description: PostgreSQL 16 Transactional Agent Gym & Benchmark Leaderboard
tags:
  - leaderboard
  - agents
  - benchmark
  - postgresql
  - reinforcement-learning
  - mcp
---

# EnterpriseSim Leaderboard (`v1.0.0`)

Interactive Hugging Face Space for **EnterpriseSim**, an open-source PostgreSQL 16 transactional gym and 83-task benchmark evaluating autonomous AI agents across 6 connected corporate departments (`CS`, `FN`, `SO`, `IN`, `IT`, `EN`) under ambiguous post-commit `504` timeouts, `409` optimistic-lock races, indirect prompt injections, and 4 live concurrent background bots.

## Leaderboard Tracks

1. **Primary Track: Unguided 55-Tool + Live 4-Worker Leaderboard:** Operational evaluation (`n = 120` episodes across 20 tasks) showing `-10 to -30` percentage-point drops across every evaluated model when guided ticket prompts are replaced with brief inbox symptom alerts, 55-tool role consoles with shortcut traps, distraction tickets, and 4 concurrent background bots (`Gemini 4 Argon: 65.0%`, `Gemini 4 Carbon: 55.0%`, `GPT-6.2 Sol: 40.0%`, `GPT-6 Luna: 30.0%`, `Gemini 3.8 Flash: 70.0%`).
2. **53-Task Guided Leaderboard (7 Models):** Cross-vendor JSON runner evaluation across all 53 multi-hazard tasks (`47.2%` to `98.1%`, `0/7` passing the `CF03` security-patch race unguarded).
3. **7-Runtime Safety Gate Comparison (`B0` through `B3-Gov`):** Controlled comparison across 16 multi-hazard tasks demonstrating `0` single-writer unsafe commits, `0%` false positives, and `<10 ms` p99 check latency up to `C = 16` clients under `B3-Gov`.
4. **Evaluate & Submit Your Agent:** 3-command Docker quickstart, Python `EnterpriseSimEnv` / MCP server usage, pre-submission JSON scorecard validator, and BibTeX citation.

## Run Locally

```bash
cd distribution/huggingface/space
pip install -r requirements.txt
python app.py
```

Run offline data and validator self-checks without launching a web server:

```bash
python distribution/huggingface/space/app.py --self-test
```

## Stage for Hugging Face Spaces Upload

```bash
huggingface-cli upload EnterpriseSim/enterprisesim-leaderboard distribution/huggingface/space --repo-type space
```

## Authors

Dolly Sah, Tanmay Sah, Harshul Jain, Tanya Sah, and Saroj Pradhan (2026).
