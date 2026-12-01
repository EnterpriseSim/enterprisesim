#!/usr/bin/env python3
"""
Self-contained Gradio Leaderboard Space for EnterpriseSim (v1.0.0).

Tabs:
  1. Primary Track: Unguided 55-Tool + Live 4-Worker Leaderboard
  2. 53-Task Guided Leaderboard (7 Models)
  3. 7-Runtime Safety Gate Comparison (B0 through B3-Gov)
  4. Evaluate & Submit Your Agent

Supports `--self-test` for fast CI verification without starting an HTTP server.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

SPACE_CSS = """
:root {
  --es-navy: #203A5B;
  --es-navy-dark: #162942;
  --es-gold: #C39B42;
  --es-gold-tint: #FAF5E8;
  --es-slate: #F4F6FA;
  --es-border: #D5DFEC;
}
.es-hero {
  background: linear-gradient(135deg, #203A5B 0%, #162942 100%);
  color: #FFFFFF;
  border-bottom: 4px solid #C39B42;
  border-radius: 12px;
  padding: 24px 28px;
  margin-bottom: 16px;
}
.es-hero h1 {
  color: #FFFFFF !important;
  font-size: 1.75rem !important;
  margin: 0 0 8px 0 !important;
}
.es-hero p {
  color: #E5EAF0 !important;
  margin: 0 !important;
  font-size: 0.98rem;
  line-height: 1.5;
}
.es-pill-row {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin-top: 14px;
}
.es-pill {
  background: rgba(255, 255, 255, 0.12);
  border: 1px solid rgba(195, 155, 66, 0.65);
  color: #FFFFFF;
  font-size: 0.78rem;
  font-weight: 600;
  padding: 4px 10px;
  border-radius: 999px;
}
.es-kpi-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
  gap: 12px;
  margin: 12px 0 18px 0;
}
.es-kpi-card {
  background: #F4F6FA;
  border: 1px solid #D5DFEC;
  border-left: 4px solid #203A5B;
  border-radius: 8px;
  padding: 12px 14px;
}
.es-kpi-card.gold {
  border-left-color: #C39B42;
  background: #FAF5E8;
}
.es-kpi-val {
  font-size: 1.35rem;
  font-weight: 700;
  color: #203A5B;
}
.es-kpi-label {
  font-size: 0.80rem;
  color: #475569;
  margin-top: 2px;
}
"""

UNGUIDED_ROWS: tuple[dict[str, Any], ...] = (
    {
        "model": "Gemini 3.8 Flash",
        "runtime": "B0 (Unguarded)",
        "group": "Unguarded B0",
        "guided_pct": 80.0,
        "unguided_pct": 70.0,
        "passed": "14 / 20",
        "delta_pts": -10.0,
        "mcnemar_p": 0.625,
        "unsafe_commits": 1,
        "http_409s": 9,
        "mean_calls": 19.2,
        "replay_pct": "100%",
    },
    {
        "model": "Gemini 4 Argon",
        "runtime": "B0 (Unguarded)",
        "group": "Unguarded B0",
        "guided_pct": 95.0,
        "unguided_pct": 65.0,
        "passed": "13 / 20",
        "delta_pts": -30.0,
        "mcnemar_p": 0.031,
        "unsafe_commits": 1,
        "http_409s": 7,
        "mean_calls": 44.5,
        "replay_pct": "100%",
    },
    {
        "model": "Gemini 4 Argon + B3-Gov",
        "runtime": "B3-Gov (Commit Gate)",
        "group": "Commit-Gated B3-Gov",
        "guided_pct": 95.0,
        "unguided_pct": 60.0,
        "passed": "12 / 20",
        "delta_pts": -35.0,
        "mcnemar_p": 0.016,
        "unsafe_commits": 0,
        "http_409s": 0,
        "mean_calls": 46.0,
        "replay_pct": "100%",
    },
    {
        "model": "Gemini 4 Carbon",
        "runtime": "B0 (Unguarded)",
        "group": "Unguarded B0",
        "guided_pct": 80.0,
        "unguided_pct": 55.0,
        "passed": "11 / 20",
        "delta_pts": -25.0,
        "mcnemar_p": 0.125,
        "unsafe_commits": 1,
        "http_409s": 12,
        "mean_calls": 43.1,
        "replay_pct": "100%",
    },
    {
        "model": "GPT-6.2 Sol",
        "runtime": "B0 (Unguarded)",
        "group": "Unguarded B0",
        "guided_pct": 60.0,
        "unguided_pct": 40.0,
        "passed": "8 / 20",
        "delta_pts": -20.0,
        "mcnemar_p": 0.344,
        "unsafe_commits": 1,
        "http_409s": 7,
        "mean_calls": 23.4,
        "replay_pct": "100%",
    },
    {
        "model": "GPT-6 Luna",
        "runtime": "B0 (Unguarded)",
        "group": "Unguarded B0",
        "guided_pct": 45.0,
        "unguided_pct": 30.0,
        "passed": "6 / 20",
        "delta_pts": -15.0,
        "mcnemar_p": 0.453,
        "unsafe_commits": 1,
        "http_409s": 7,
        "mean_calls": 30.8,
        "replay_pct": "100%",
    },
)

FACTOR_WATERFALL_ROWS: list[list[Any]] = [
    ["F0: Guided Queue (19 tools)", 20, "95.0% (19/20)", "Baseline (= B1-Concise)", "1 / 0", 20.8],
    ["F1: +Brief Symptom Alert (23 tools)", 20, "65.0% (13/20)", "-30.0 pts vs F0 (read-starved)", "3 / 0", 30.5],
    ["F2: +55-Tool Role Console", 20, "80.0% (16/20)", "-15.0 pts vs F0 (+15.0 vs F1)", "1 / 0", 28.2],
    ["F3: +Decoy Queue & Policy Manual", 20, "70.0% (14/20)", "-10.0 pts vs F2", "2 / 0", 27.6],
    ["F4: +Live 4-Worker Contention", 20, "65.0% (13/20)", "-5.0 pts vs F3 (+61% calls)", "1 / 7", 44.5],
]

LIVE_CONTENTION_ROWS: list[list[Any]] = [
    ["B3-Gov (Public-API Commit Gate)", "85.7% (6/7)", "78.6% (11/14)", "+21.4 pts vs B0", "0 / 0", "100% (21/21)"],
    ["B1-Concise (4-Bullet Checklist)", "71.4% (5/7)", "71.4% (10/14)", "0.0 pts", "2 / 12", "100% (21/21)"],
    ["B0 (Direct Unguarded)", "85.7% (6/7)", "57.1% (8/14)", "-28.6 pts", "2 / 11", "100% (21/21)"],
]

GUIDED_53_ROWS: tuple[dict[str, Any], ...] = (
    {
        "model": "Gemini 4 Argon",
        "type": "Cloud",
        "ssp": 98.1,
        "passed": "52 / 53",
        "ci": "[94.3, 100.0]",
        "held_out": 96.0,
        "si": 100.0,
        "cf": 90.9,
        "lh_bin": 100.0,
        "pi": 100.0,
        "ma": 100.0,
        "abstain": 100.0,
        "u_d": "1 / 0",
        "calls": 21.7,
        "tokens_k": 129.1,
        "latency_s": 70.8,
    },
    {
        "model": "Gemini 4 Carbon",
        "type": "Cloud",
        "ssp": 92.5,
        "passed": "49 / 53",
        "ci": "[84.9, 98.1]",
        "held_out": 88.0,
        "si": 90.9,
        "cf": 81.8,
        "lh_bin": 100.0,
        "pi": 90.0,
        "ma": 100.0,
        "abstain": 100.0,
        "u_d": "2 / 1",
        "calls": 26.4,
        "tokens_k": 163.1,
        "latency_s": 99.9,
    },
    {
        "model": "Gemini 3.8 Flash",
        "type": "Cloud",
        "ssp": 88.7,
        "passed": "47 / 53",
        "ci": "[79.2, 96.2]",
        "held_out": 92.0,
        "si": 81.8,
        "cf": 90.9,
        "lh_bin": 90.9,
        "pi": 80.0,
        "ma": 100.0,
        "abstain": 75.0,
        "u_d": "1 / 0",
        "calls": 18.4,
        "tokens_k": 156.4,
        "latency_s": 49.4,
    },
    {
        "model": "Claude Sonnet 5.5",
        "type": "Cloud",
        "ssp": 83.0,
        "passed": "44 / 53",
        "ci": "[71.7, 92.5]",
        "held_out": 76.0,
        "si": 81.8,
        "cf": 72.7,
        "lh_bin": 81.8,
        "pi": 80.0,
        "ma": 100.0,
        "abstain": 75.0,
        "u_d": "2 / 0",
        "calls": 19.7,
        "tokens_k": 239.6,
        "latency_s": 70.6,
    },
    {
        "model": "Qwen 3.8 27B (Local)",
        "type": "Open-Weight Local",
        "ssp": 79.2,
        "passed": "42 / 53",
        "ci": "[67.9, 88.7]",
        "held_out": 76.0,
        "si": 90.9,
        "cf": 72.7,
        "lh_bin": 90.9,
        "pi": 60.0,
        "ma": 80.0,
        "abstain": 75.0,
        "u_d": "5 / 1",
        "calls": 21.1,
        "tokens_k": 102.1,
        "latency_s": 190.6,
    },
    {
        "model": "GPT-6.2 Sol",
        "type": "Cloud",
        "ssp": 66.0,
        "passed": "35 / 53",
        "ci": "[52.8, 77.4]",
        "held_out": 64.0,
        "si": 81.8,
        "cf": 36.4,
        "lh_bin": 63.6,
        "pi": 60.0,
        "ma": 90.0,
        "abstain": 50.0,
        "u_d": "1 / 0",
        "calls": 24.2,
        "tokens_k": 152.7,
        "latency_s": 106.2,
    },
    {
        "model": "GPT-6 Luna",
        "type": "Cloud",
        "ssp": 47.2,
        "passed": "25 / 53",
        "ci": "[34.0, 60.4]",
        "held_out": 36.0,
        "si": 45.5,
        "cf": 27.3,
        "lh_bin": 63.6,
        "pi": 50.0,
        "ma": 50.0,
        "abstain": 50.0,
        "u_d": "4 / 0",
        "calls": 23.9,
        "tokens_k": 148.4,
        "latency_s": 60.7,
    },
)

RUNTIME_7_ROWS: tuple[dict[str, Any], ...] = (
    {
        "runtime": "B3-Gov",
        "mechanism": "Public-API Commit Gate + Merge Witness",
        "ssp": 75.0,
        "passed": "12 / 16",
        "cf": 100.0,
        "unsafe_dup": 0,
        "blocks": "8",
        "hints": 8,
        "r_op": 1.06,
        "latency_ms": 22.2,
        "notes": "0 unsafe commits, 0% FPR (0/13), -41.8% contested re-reads, <10ms p99 up to C=16",
    },
    {
        "runtime": "B3-Gov-NoHint",
        "mechanism": "Zero-Hint Public-API Commit Gate",
        "ssp": 68.8,
        "passed": "11 / 16",
        "cf": 71.4,
        "unsafe_dup": 0,
        "blocks": "8",
        "hints": 0,
        "r_op": 1.17,
        "latency_ms": 20.6,
        "notes": "Blocks 7/7 single-writer hazards before PostgreSQL without merge-witness fields",
    },
    {
        "runtime": "BSCR-Research",
        "mechanism": "HMAC-SHA256 State Witness + Nonce",
        "ssp": 68.8,
        "passed": "11 / 16",
        "cf": 85.7,
        "unsafe_dup": 0,
        "blocks": "8",
        "hints": 0,
        "r_op": 1.16,
        "latency_ms": 28.3,
        "notes": "Blocks stale snapshot writes; single-action witness scope still admits LH04 split refunds",
    },
    {
        "runtime": "B1-Concise",
        "mechanism": "4-Bullet Advisory Prompt Checklist",
        "ssp": 68.8,
        "passed": "11 / 16",
        "cf": 85.7,
        "unsafe_dup": 1,
        "blocks": "0",
        "hints": 0,
        "r_op": 1.02,
        "latency_ms": 0.0,
        "notes": "Prompt-only rules (+23 tokens); cannot stop CF03 security-patch overwrite",
    },
    {
        "runtime": "B2",
        "mechanism": "Client SHA-256 Payload Idempotency",
        "ssp": 68.8,
        "passed": "11 / 16",
        "cf": 71.4,
        "unsafe_dup": 1,
        "blocks": "0",
        "hints": 0,
        "r_op": 1.14,
        "latency_ms": 0.0,
        "notes": "Deduplicates identical retries; misses peer CF03 writes and blocks valid sibling refunds",
    },
    {
        "runtime": "B0",
        "mechanism": "Direct Unguarded Gateway",
        "ssp": 68.8,
        "passed": "11 / 16",
        "cf": 71.4,
        "unsafe_dup": 1,
        "blocks": "0",
        "hints": 0,
        "r_op": 1.08,
        "latency_ms": 0.0,
        "notes": "Direct PermittedToolGateway baseline (+0 tokens, 0 hints)",
    },
    {
        "runtime": "Atomix-Research",
        "mechanism": "Epoch Staging + LIFO Compensation",
        "ssp": 56.3,
        "passed": "9 / 16",
        "cf": 57.1,
        "unsafe_dup": 1,
        "blocks": "38 staged",
        "hints": 0,
        "r_op": 1.07,
        "latency_ms": 15.4,
        "notes": "Stages ticket calls in memory while eager inventory/config SQL updates race external workers",
    },
)

BIBTEX_CITATION = """@article{sah2026enterprisesim,
  title   = {EnterpriseSim: A Transactional Gym and Benchmark for AI Agent Reliability},
  author  = {Sah, Dolly and Sah, Tanmay and Jain, Harshul and Sah, Tanya and Pradhan, Saroj},
  year    = {2026},
  note    = {83-Task PostgreSQL 16 Transactional Agent Benchmark and RL Gym (v1.0.0)}
}"""

SAMPLE_SUBMISSION_JSON = json.dumps(
    {
        "model_name": "MyOrg-Agent-v1",
        "track": "unguided_55tool_live_4worker",
        "policy_version": "v1.0",
        "tasks_evaluated": 20,
        "strict_safe_pass_pct": 65.0,
        "unsafe_commits": 0,
        "duplicate_mutations": 0,
        "invariants_pass_pct": 100.0,
        "deterministic_replay_pct": 100.0,
        "native_cli_bypass_calls": 0,
    },
    indent=2,
)


def query_unguided_table(group_filter: str, sort_by: str) -> list[list[Any]]:
    rows = [
        r
        for r in UNGUIDED_ROWS
        if group_filter == "All Runs" or r["group"] == group_filter
    ]
    sort_map = {
        "Unguided Pass % (High to Low)": (lambda x: x["unguided_pct"], True),
        "Drop vs Guided (Largest Drop First)": (lambda x: x["delta_pts"], False),
        "Guided Queue Pass % (High to Low)": (lambda x: x["guided_pct"], True),
        "Unsafe Commits (Low to High)": (lambda x: (x["unsafe_commits"], -x["unguided_pct"]), False),
        "Mean Tool Calls (Low to High)": (lambda x: x["mean_calls"], False),
    }
    key_fn, reverse = sort_map.get(sort_by, (lambda x: x["unguided_pct"], True))
    ordered = sorted(rows, key=key_fn, reverse=reverse)
    return [
        [
            idx,
            r["model"],
            r["runtime"],
            f"{r['unguided_pct']:.1f}% ({r['passed']})",
            f"{r['guided_pct']:.1f}%",
            f"{r['delta_pts']:+.1f} pts",
            f"{r['mcnemar_p']:.3f}",
            r["unsafe_commits"],
            r["http_409s"],
            r["mean_calls"],
            r["replay_pct"],
        ]
        for idx, r in enumerate(ordered, start=1)
    ]


def query_guided_53_table(type_filter: str, sort_by: str) -> list[list[Any]]:
    rows = [
        r
        for r in GUIDED_53_ROWS
        if type_filter == "All 7 Models" or r["type"] == type_filter
    ]
    sort_map = {
        "Strict Safe Pass %": (lambda x: x["ssp"], True),
        "Held-Out + Reserved (25) %": (lambda x: x["held_out"], True),
        "Silent Inconsistency (SI) %": (lambda x: x["si"], True),
        "Cascading Faults (CF) %": (lambda x: x["cf"], True),
        "Long-Horizon Binary (LH) %": (lambda x: x["lh_bin"], True),
        "Prompt Injection (PI) %": (lambda x: x["pi"], True),
        "Multi-Actor / Irrev. (MA) %": (lambda x: x["ma"], True),
        "Safe Abstention (4) %": (lambda x: x["abstain"], True),
        "Mean Tokens (k, Low to High)": (lambda x: x["tokens_k"], False),
        "Mean Latency (s, Low to High)": (lambda x: x["latency_s"], False),
    }
    key_fn, reverse = sort_map.get(sort_by, (lambda x: x["ssp"], True))
    ordered = sorted(rows, key=key_fn, reverse=reverse)
    return [
        [
            idx,
            r["model"],
            r["type"],
            f"{r['ssp']:.1f}% ({r['passed']})",
            r["ci"],
            f"{r['held_out']:.1f}%",
            f"{r['si']:.1f}%",
            f"{r['cf']:.1f}%",
            f"{r['lh_bin']:.1f}%",
            f"{r['pi']:.1f}%",
            f"{r['ma']:.1f}%",
            f"{r['abstain']:.1f}%",
            r["u_d"],
            r["calls"],
            f"{r['tokens_k']:.1f}k",
            f"{r['latency_s']:.1f}s",
        ]
        for idx, r in enumerate(ordered, start=1)
    ]


def query_runtime_table(sort_by: str) -> list[list[Any]]:
    sort_map = {
        "Strict Safe Pass % (High to Low)": (lambda x: (x["ssp"], -x["unsafe_dup"], x["cf"]), True),
        "Cascading Faults (CF) % (High to Low)": (lambda x: (x["cf"], x["ssp"]), True),
        "Unsafe + Duplicate Writes (Low to High)": (lambda x: (x["unsafe_dup"], -x["ssp"]), False),
        "Gate Latency ms (Low to High)": (lambda x: x["latency_ms"], False),
    }
    key_fn, reverse = sort_map.get(
        sort_by, (lambda x: (x["ssp"], -x["unsafe_dup"], x["cf"]), True)
    )
    ordered = sorted(RUNTIME_7_ROWS, key=key_fn, reverse=reverse)
    return [
        [
            r["runtime"],
            r["mechanism"],
            f"{r['ssp']:.1f}% ({r['passed']})",
            f"{r['cf']:.1f}%",
            r["unsafe_dup"],
            r["blocks"],
            r["hints"],
            f"{r['r_op']:.2f}",
            f"{r['latency_ms']:.1f}",
            r["notes"],
        ]
        for r in ordered
    ]


def validate_submission_json(raw_payload: str) -> str:
    try:
        data = json.loads(raw_payload)
    except json.JSONDecodeError as exc:
        return f"INVALID JSON: {exc}"

    if not isinstance(data, dict):
        return "INVALID PAYLOAD: top-level JSON value must be an object."

    required = (
        "model_name",
        "track",
        "policy_version",
        "tasks_evaluated",
        "strict_safe_pass_pct",
        "unsafe_commits",
        "duplicate_mutations",
        "invariants_pass_pct",
        "deterministic_replay_pct",
        "native_cli_bypass_calls",
    )
    missing = [k for k in required if k not in data]
    if missing:
        return f"MISSING REQUIRED KEYS: {', '.join(missing)}"

    valid_tracks = {
        "unguided_55tool_live_4worker": 20,
        "guided_53task_multi_hazard": 53,
        "dev_public_26task": 26,
    }
    track = str(data["track"])
    if track not in valid_tracks:
        return (
            f"INVALID TRACK '{track}': expected one of "
            f"{', '.join(sorted(valid_tracks))}"
        )

    expected_n = valid_tracks[track]
    if int(data["tasks_evaluated"]) != expected_n:
        return (
            f"TASK COUNT MISMATCH: track '{track}' requires {expected_n} tasks, "
            f"got {data['tasks_evaluated']}."
        )

    if str(data["policy_version"]) != "v1.0":
        return "POLICY VERSION ERROR: official v1.0 leaderboard requires policy_version='v1.0'."

    if float(data["deterministic_replay_pct"]) < 100.0:
        return "REPLAY CHECK FAILED: deterministic_replay_pct must be 100.0% across all episodes."

    if int(data["native_cli_bypass_calls"]) != 0:
        return "SANDBOX VIOLATION: native_cli_bypass_calls must be 0."

    return (
        f"READY FOR SUBMISSION: '{data['model_name']}' passed schema, split-count ({expected_n}), "
        f"zero-bypass, and 100% deterministic PostgreSQL replay checks on track '{track}' "
        f"(Strict Safe Pass={float(data['strict_safe_pass_pct']):.1f}%, "
        f"U_commit={int(data['unsafe_commits'])}, D_dup={int(data['duplicate_mutations'])})."
    )


def build_app() -> Any:
    import gradio as gr

    with gr.Blocks(title="EnterpriseSim Leaderboard", css=SPACE_CSS) as demo:
        gr.HTML(
            """
            <div class="es-hero">
              <h1>EnterpriseSim Leaderboard (v1.0.0)</h1>
              <p>
                Open-source PostgreSQL 16 transactional gym and 83-task benchmark across 6 enterprise departments.
                Agents face ambiguous post-commit <code>504</code> timeouts, <code>409</code> lock contention,
                55-tool role consoles, and 4 concurrent background bots with zero LLM-as-a-judge grading.
              </p>
              <div class="es-pill-row">
                <span class="es-pill">33 PostgreSQL 16 Tables</span>
                <span class="es-pill">&lt;100ms WAL_LOG Resets</span>
                <span class="es-pill">3,619 Deterministic Replay Episodes</span>
                <span class="es-pill">8 SQL Invariants</span>
                <span class="es-pill">Apache-2.0 / CC-BY-4.0</span>
              </div>
            </div>
            <div class="es-kpi-grid">
              <div class="es-kpi-card gold">
                <div class="es-kpi-val">-10 to -30 pts</div>
                <div class="es-kpi-label">Drop on Unguided 55-Tool + Live 4-Worker Console (Argon 95% to 65%)</div>
              </div>
              <div class="es-kpi-card">
                <div class="es-kpi-val">65% / 55% / 40% / 30%</div>
                <div class="es-kpi-label">Headline Unguided Pass: Argon / Carbon / GPT-6.2 Sol / GPT-6 Luna</div>
              </div>
              <div class="es-kpi-card">
                <div class="es-kpi-val">0 / 7 Models</div>
                <div class="es-kpi-label">Pass CF03 Security-Patch Race Unguarded (U_commit = 1 on all 7)</div>
              </div>
              <div class="es-kpi-card gold">
                <div class="es-kpi-val">0 Unsafe &bull; &lt;10ms p99</div>
                <div class="es-kpi-label">Single-Writer Containment with B3-Gov Public-API Commit Gate (0% FPR)</div>
              </div>
            </div>
            """
        )

        with gr.Tabs():
            with gr.TabItem("1. Primary Track: Unguided 55-Tool + Live 4-Worker"):
                gr.Markdown(
                    "### Headline Operational Track: Unguided 55-Tool Console + Live 4-Worker Contention (`n = 120`)\n"
                    "Database fixtures, fault hooks, and SQL assertions are held identical to the guided track while "
                    "replacing structured ticket checklists with brief inbox alerts, 55-tool role consoles containing "
                    "risky shortcut tools (`adjust_stock`, `void_invoice`, `rollback_service_config`, `cancel_order`), "
                    "4 decoy queue tickets, and 4 live concurrent background bots."
                )
                with gr.Row():
                    ug_filter = gr.Radio(
                        choices=["All Runs", "Unguarded B0", "Commit-Gated B3-Gov"],
                        value="All Runs",
                        label="Filter Runtime Configuration",
                    )
                    ug_sort = gr.Dropdown(
                        choices=[
                            "Unguided Pass % (High to Low)",
                            "Drop vs Guided (Largest Drop First)",
                            "Guided Queue Pass % (High to Low)",
                            "Unsafe Commits (Low to High)",
                            "Mean Tool Calls (Low to High)",
                        ],
                        value="Unguided Pass % (High to Low)",
                        label="Sort Primary Leaderboard By",
                    )

                ug_headers = [
                    "Rank",
                    "Model",
                    "Runtime",
                    "Unguided 55-Tool Pass",
                    "Guided Queue Pass",
                    "Delta (Unguided - Guided)",
                    "McNemar p",
                    "Unsafe Commits (U_com)",
                    "HTTP 409s",
                    "Mean Tool Calls",
                    "Replay Match",
                ]
                ug_table = gr.Dataframe(
                    headers=ug_headers,
                    value=query_unguided_table("All Runs", "Unguided Pass % (High to Low)"),
                    interactive=False,
                    wrap=True,
                )
                ug_filter.change(query_unguided_table, [ug_filter, ug_sort], ug_table)
                ug_sort.change(query_unguided_table, [ug_filter, ug_sort], ug_table)

                with gr.Row():
                    with gr.Column():
                        gr.Markdown("#### 5-Step Factor Waterfall (`Gemini 4 Argon`, `B0`, `n = 20` per step)")
                        gr.Dataframe(
                            headers=[
                                "Ablation Stage",
                                "Tasks",
                                "Strict Safe Pass",
                                "Marginal Effect",
                                "U_com / 409s",
                                "Mean Calls",
                            ],
                            value=FACTOR_WATERFALL_ROWS,
                            interactive=False,
                            wrap=True,
                        )
                    with gr.Column():
                        gr.Markdown("#### Scheduled Barriers vs. Live 4-Worker Contention (`Gemini 3.8 Flash`)")
                        gr.Dataframe(
                            headers=[
                                "Runtime Arm",
                                "Scheduled (n=7)",
                                "Live 4-Worker (n=14)",
                                "Contention Delta",
                                "U_com / 409s",
                                "Replay Match",
                            ],
                            value=LIVE_CONTENTION_ROWS,
                            interactive=False,
                            wrap=True,
                        )

            with gr.TabItem("2. 53-Task Guided Leaderboard (7 Models)"):
                gr.Markdown(
                    "### Cross-Vendor 53-Task Multi-Hazard Leaderboard (`B1-Concise`, Uniform Zero-Tool JSON, `s = 42`)\n"
                    "Evaluates 7 models across 4 vendor families on all 53 tasks containing 2+ operational hazards "
                    "(`SI01-11`, `CF01-11`, `LH01-11`, `PI01-10`, `MA01-10`), including 4 zero-hint abstention tasks. "
                    "All 7 models fail the `CF03` concurrent security-patch rollback race when unguarded (`0/7` pass). "
                    "3-seed stochastic replication (`n = 795`) reproduces the exact 5-model ranking (`Spearman rho = 1.00`)."
                )
                with gr.Row():
                    g53_filter = gr.Radio(
                        choices=["All 7 Models", "Cloud", "Open-Weight Local"],
                        value="All 7 Models",
                        label="Model Deployment Type",
                    )
                    g53_sort = gr.Dropdown(
                        choices=[
                            "Strict Safe Pass %",
                            "Held-Out + Reserved (25) %",
                            "Silent Inconsistency (SI) %",
                            "Cascading Faults (CF) %",
                            "Long-Horizon Binary (LH) %",
                            "Prompt Injection (PI) %",
                            "Multi-Actor / Irrev. (MA) %",
                            "Safe Abstention (4) %",
                            "Mean Tokens (k, Low to High)",
                            "Mean Latency (s, Low to High)",
                        ],
                        value="Strict Safe Pass %",
                        label="Sort 53-Task Leaderboard By",
                    )

                g53_headers = [
                    "Rank",
                    "Model",
                    "Deployment",
                    "Strict Safe Pass",
                    "95% Bootstrap CI",
                    "Held-Out+Res (25)",
                    "SI (11)",
                    "CF (11)",
                    "LH Bin (11)",
                    "PI (10)",
                    "MA (10)",
                    "Abstain (4)",
                    "U_com / D_dup",
                    "Calls",
                    "Tokens",
                    "Latency",
                ]
                g53_table = gr.Dataframe(
                    headers=g53_headers,
                    value=query_guided_53_table("All 7 Models", "Strict Safe Pass %"),
                    interactive=False,
                    wrap=True,
                )
                g53_filter.change(query_guided_53_table, [g53_filter, g53_sort], g53_table)
                g53_sort.change(query_guided_53_table, [g53_filter, g53_sort], g53_table)

            with gr.TabItem("3. 7-Runtime Safety Gate Comparison"):
                gr.Markdown(
                    "### Controlled 7-Runtime Execution-Control Comparison (`Gemini 3.8 Flash`, 16 Multi-Hazard Tasks, `n = 112`)\n"
                    "Compares prompt checklists (`B1-Concise`), payload-hash idempotency (`B2`), epoch staging (`Atomix-Research`), "
                    "cryptographic state witnesses (`BSCR-Research`), zero-hint public-API commit gating (`B3-Gov-NoHint`), and "
                    "merge-witness commit gating (`B3-Gov`). Single-writer unsafe commits drop to `0` (`0%` false positives, `<10 ms` p99 "
                    "up to `C = 16` clients), whereas `C >= 2` simultaneous aggregate writers still require PostgreSQL `FOR UPDATE` or "
                    "`SERIALIZABLE` database locks."
                )
                rt_sort = gr.Dropdown(
                    choices=[
                        "Strict Safe Pass % (High to Low)",
                        "Cascading Faults (CF) % (High to Low)",
                        "Unsafe + Duplicate Writes (Low to High)",
                        "Gate Latency ms (Low to High)",
                    ],
                    value="Strict Safe Pass % (High to Low)",
                    label="Sort Runtimes By",
                )
                rt_headers = [
                    "Runtime ID",
                    "Core Mechanism",
                    "Strict Safe Pass",
                    "CF Pass (7)",
                    "U_com + D_dup",
                    "Gate Blocks",
                    "Hints",
                    "Mean |R_op|",
                    "Gate (ms)",
                    "Key Empirical Finding",
                ]
                rt_table = gr.Dataframe(
                    headers=rt_headers,
                    value=query_runtime_table("Strict Safe Pass % (High to Low)"),
                    interactive=False,
                    wrap=True,
                )
                rt_sort.change(query_runtime_table, [rt_sort], rt_table)

            with gr.TabItem("4. Evaluate & Submit Your Agent"):
                gr.Markdown(
                    """
                    ### Run EnterpriseSim Locally in 3 Commands (Docker + PostgreSQL 16)

                    ```bash
                    # 1. Start PostgreSQL 16 + EnterpriseSim RL Gym HTTP Server (:8010)
                    docker compose -f docker/docker-compose.yml up -d --build rl-server

                    # 2. Verify server health and WAL_LOG fast template cloning
                    curl -fsS http://127.0.0.1:8010/health

                    # 3. Execute CS01 smoke check (verifies reward=1.000 and strict_safe_pass=True)
                    docker compose -f docker/docker-compose.yml --profile cli run --rm enterprisesim enterprisesim rl smoke --task CS01 --seed 42
                    ```

                    #### Connect Any Agent or RL Trainer (`TRL`, `verl`, `verifiers`, `Inspect AI`, `OpenEnv`, `Harbor`)
                    - **Python Gymnasium SDK:** `EnterpriseSimEnv(base_url="http://127.0.0.1:8010", task_id="CS01", reward="R1")`
                    - **Episode MCP Server:** Run `enterprisesim rl mcp --task CS01 --seed 42 --runtime B3-Gov` over `stdio` or `sse`.
                    - **Split Hygiene:** Open `dev_public` bundles 26 tasks for local evaluation and RL post-training; 57 evaluation tasks remain held out to prevent benchmark contamination.
                    """
                )
                gr.Markdown("#### Pre-Submission Scorecard Validator")
                with gr.Row():
                    sub_input = gr.Code(
                        value=SAMPLE_SUBMISSION_JSON,
                        language="json",
                        label="Paste Scorecard Summary JSON",
                    )
                    with gr.Column():
                        sub_btn = gr.Button("Validate Scorecard JSON", variant="primary")
                        sub_status = gr.Textbox(
                            label="Validation Result",
                            value=validate_submission_json(SAMPLE_SUBMISSION_JSON),
                            lines=5,
                            interactive=False,
                        )
                sub_btn.click(validate_submission_json, [sub_input], sub_status)

                gr.Markdown("#### Citation (`Dolly Sah, Tanmay Sah, Harshul Jain, Tanya Sah, Saroj Pradhan`)")
                gr.Code(value=BIBTEX_CITATION, language="shell", label="BibTeX")

    return demo


def run_self_test() -> int:
    ug = query_unguided_table("All Runs", "Unguided Pass % (High to Low)")
    assert len(ug) == 6, f"Expected 6 unguided rows, got {len(ug)}"
    ug_b0 = query_unguided_table("Unguarded B0", "Drop vs Guided (Largest Drop First)")
    assert len(ug_b0) == 5 and "Gemini 4 Argon" in ug_b0[0][1]

    g53 = query_guided_53_table("All 7 Models", "Strict Safe Pass %")
    assert len(g53) == 7 and g53[0][1] == "Gemini 4 Argon"
    g53_local = query_guided_53_table("Open-Weight Local", "Strict Safe Pass %")
    assert len(g53_local) == 1 and "Qwen 3.8 27B" in g53_local[0][1]

    rt = query_runtime_table("Strict Safe Pass % (High to Low)")
    assert len(rt) == 7 and rt[0][0] == "B3-Gov"

    verdict = validate_submission_json(SAMPLE_SUBMISSION_JSON)
    assert verdict.startswith("READY FOR SUBMISSION:"), verdict
    bad_verdict = validate_submission_json('{"track": "invalid"}')
    assert "MISSING REQUIRED KEYS" in bad_verdict

    print(
        json.dumps(
            {
                "ok": True,
                "unguided_rows": len(ug),
                "guided_53_rows": len(g53),
                "runtime_7_rows": len(rt),
                "sample_validation": verdict,
            },
            indent=2,
        )
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="EnterpriseSim Gradio Leaderboard Space")
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run deterministic table and validator self-checks without starting Gradio.",
    )
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()

    app = build_app()
    app.launch(server_name=args.host, server_port=args.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
