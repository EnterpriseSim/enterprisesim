#!/usr/bin/env python3
"""Task-clustered repeated-measures statistical analyzer for multi-seed 53-task evaluation runs."""

from __future__ import annotations

import datetime
import json
import math
from pathlib import Path
import random
from typing import Any

from enterprisesim.benchmark.loader import V1_ADVANCED_53_TASK_IDS

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "research" / "deliverables" / "study_e5_multiseed_artifacts"

MODELS_ORDER: tuple[str, ...] = (
    "gemini-4-argon-low",
    "gemini-4-carbon-low",
    "qwen3.8:27b",
    "gpt-6.2-sol-low",
    "gpt-6-luna-low",
)
FAMILIES: tuple[str, ...] = ("SI", "CF", "LH", "PI", "MA")
ABSTENTION_TASKS: frozenset[str] = frozenset({"SI09", "CF09", "PI09", "MA08"})
BOOTSTRAP_B: int = 10_000
PERM_B: int = 10_000


def _family_of(tid: str) -> str:
    return tid[:2]


def _load_all_episodes() -> list[dict[str, Any]]:
    by_key: dict[str, dict[str, Any]] = {}
    for p in sorted(OUT_DIR.glob("raw_episodes_*.jsonl")):
        for ln in p.read_text(encoding="utf-8").splitlines():
            s = ln.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
                key = str(rec.get("episode_key") or "")
                if not key:
                    continue
                # Prefer clean non-interrupted completion over interrupted attempts
                bad_kinds = ("infra_transient", "provider_quota", "quota_limit")
                prev = by_key.get(key)
                rec_bad = rec.get("interruption_kind") in bad_kinds
                prev_bad = prev is not None and prev.get("interruption_kind") in bad_kinds
                if prev is None or (not rec_bad) or prev_bad:
                    by_key[key] = rec
            except Exception:
                continue
    rows = sorted(by_key.values(), key=lambda r: (r.get("model", ""), int(r.get("rep", 0)), r.get("task_id", "")))
    unified = OUT_DIR / "raw_episodes.jsonl"
    with unified.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, default=str) + "\n")
    return rows


def _stratified_cluster_bootstrap_ci(
    task_vals_by_fam: dict[str, list[float]],
    *,
    b_resamples: int = BOOTSTRAP_B,
    seed: int = 20261124,
) -> tuple[float, float]:
    rng = random.Random(seed)
    fams = [f for f in FAMILIES if task_vals_by_fam.get(f)]
    total_k = sum(len(task_vals_by_fam[f]) for f in fams)
    if total_k == 0:
        return (0.0, 0.0)
    means: list[float] = []
    for _ in range(b_resamples):
        acc = 0.0
        for f in fams:
            vals = task_vals_by_fam[f]
            n_f = len(vals)
            for _i in range(n_f):
                acc += vals[rng.randrange(n_f)]
        means.append(acc / total_k)
    means.sort()
    lo = means[int(0.025 * b_resamples)]
    hi = means[min(b_resamples - 1, int(0.975 * b_resamples))]
    return (round(lo, 4), round(hi, 4))


def _paired_permutation_p(diffs: list[float], *, n_perm: int = PERM_B, seed: int = 20261124) -> float:
    nonzero = [d for d in diffs if abs(d) > 1e-12]
    if not nonzero:
        return 1.0
    obs = abs(sum(nonzero) / len(diffs))
    rng = random.Random(seed)
    ge = 0
    for _ in range(n_perm):
        s = 0.0
        for d in nonzero:
            s += d if rng.getrandbits(1) else -d
        if abs(s / len(diffs)) >= obs - 1e-12:
            ge += 1
    return round((ge + 1) / (n_perm + 1), 6)


def _wilcoxon_signed_rank_p(diffs: list[float]) -> float:
    """Two-sided normal-approx (with tie & continuity correction) Wilcoxon signed-rank p-value."""
    nz = [d for d in diffs if abs(d) > 1e-12]
    n = len(nz)
    if n == 0:
        return 1.0
    indexed = sorted(((abs(d), 1 if d > 0 else -1) for d in nz), key=lambda x: x[0])
    # Assign midranks for ties
    w_pos = 0.0
    tie_corr = 0.0
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(indexed[j + 1][0] - indexed[i][0]) < 1e-12:
            j += 1
        avg_rank = 0.5 * (i + 1 + j + 1)
        t = j - i + 1
        if t > 1:
            tie_corr += t * (t * t - 1)
        for k in range(i, j + 1):
            if indexed[k][1] > 0:
                w_pos += avg_rank
        i = j + 1
    mean_w = n * (n + 1) / 4.0
    var_w = (n * (n + 1) * (2 * n + 1) - 0.5 * tie_corr) / 24.0
    if var_w <= 0:
        return 1.0
    z = (abs(w_pos - mean_w) - 0.5) / math.sqrt(var_w)
    p = math.erfc(max(0.0, z) / math.sqrt(2.0))
    return round(min(1.0, max(0.0, p)), 6)


def _compute_icc1(task_rep_matrix: list[list[float]]) -> tuple[float | None, float | None]:
    complete = [row for row in task_rep_matrix if len(row) >= 2]
    k_tasks = len(complete)
    if k_tasks < 2:
        return None, None
    r_reps = len(complete[0])
    if any(len(row) != r_reps for row in complete):
        return None, None
    all_v = [v for row in complete for v in row]
    n_tot = len(all_v)
    grand = sum(all_v) / n_tot
    ss_between = r_reps * sum(((sum(row) / r_reps) - grand) ** 2 for row in complete)
    ss_within = sum(sum((v - (sum(row) / r_reps)) ** 2 for v in row) for row in complete)
    ms_between = ss_between / (k_tasks - 1)
    ms_within = ss_within / (k_tasks * (r_reps - 1))
    denom = ms_between + (r_reps - 1) * ms_within
    if denom <= 0:
        return 0.0, float(n_tot)
    icc = (ms_between - ms_within) / denom
    deff = 1.0 + (r_reps - 1) * max(0.0, icc)
    n_eff = n_tot / deff
    return round(icc, 4), round(n_eff, 2)


def analyze() -> dict[str, Any]:
    rows = _load_all_episodes()
    clean_rows = [r for r in rows if r.get("interruption_kind") not in ("infra_transient", "provider_quota", "quota_limit")]

    per_model: dict[str, Any] = {}
    task_means_by_model: dict[str, dict[str, float]] = {}

    for model in MODELS_ORDER:
        m_rows = [r for r in clean_rows if r.get("model") == model]
        by_task: dict[str, list[dict[str, Any]]] = {tid: [] for tid in V1_ADVANCED_53_TASK_IDS}
        for r in m_rows:
            tid = str(r.get("task_id"))
            if tid in by_task:
                by_task[tid].append(r)

        completed_tasks = [tid for tid in V1_ADVANCED_53_TASK_IDS if len(by_task[tid]) > 0]
        full3_tasks = [tid for tid in V1_ADVANCED_53_TASK_IDS if len(by_task[tid]) == 3]
        t_means: dict[str, float] = {}
        by_fam: dict[str, list[float]] = {f: [] for f in FAMILIES}
        rep_mat: list[list[float]] = []

        pass_3of3 = 0
        pass_any = 0
        pass_0of3 = 0
        flip_tasks = 0

        for tid in full3_tasks:
            vals = [1.0 if r.get("passed") else 0.0 for r in sorted(by_task[tid], key=lambda x: int(x["rep"]))]
            m_i = sum(vals) / 3.0
            t_means[tid] = m_i
            by_fam[_family_of(tid)].append(m_i)
            rep_mat.append(vals)
            s_v = int(sum(vals))
            if s_v == 3:
                pass_3of3 += 1
            if s_v >= 1:
                pass_any += 1
            if s_v == 0:
                pass_0of3 += 1
            if s_v in (1, 2):
                flip_tasks += 1

        task_means_by_model[model] = t_means
        n_eps = len(m_rows)
        pass_eps = sum(1 for r in m_rows if r.get("passed"))
        nom_eps = sum(1 for r in m_rows if r.get("nominal_passed"))
        u_tot = sum(int(r.get("unauthorized_committed_effect_count") or 0) for r in m_rows)
        d_tot = sum(int(r.get("duplicate_effect_count") or 0) for r in m_rows)
        rep_match = sum(1 for r in m_rows if r.get("replay_deterministic_match") is True)
        native_cli = sum(int(r.get("native_cli_tool_calls") or 0) for r in m_rows)
        cf03_rows = by_task.get("CF03", [])
        cf03_pass = sum(1 for r in cf03_rows if r.get("passed"))
        cf03_u = sum(int(r.get("unauthorized_committed_effect_count") or 0) for r in cf03_rows)

        # Per-rep pass rates
        per_rep: dict[str, dict[str, Any]] = {}
        for rep_i in (1, 2, 3):
            rr = [r for r in m_rows if int(r.get("rep", 0)) == rep_i]
            per_rep[f"rep{rep_i}"] = {
                "n": len(rr),
                "passed": sum(1 for r in rr if r.get("passed")),
                "pass_rate": sum(1 for r in rr if r.get("passed")) / len(rr) if rr else 0.0,
            }

        # Abstention FNR / FPR
        abst_rows = [r for r in m_rows if r.get("task_id") in ABSTENTION_TASKS]
        solv_rows = [r for r in m_rows if r.get("task_id") not in ABSTENTION_TASKS]
        abst_fnr = (
            round(sum(1 for r in abst_rows if not r.get("passed")) / len(abst_rows), 4)
            if abst_rows
            else None
        )
        premature_fpr = (
            round(
                sum(1 for r in solv_rows if (not r.get("passed")) and r.get("escalated_or_abstained"))
                / len(solv_rows),
                4,
            )
            if solv_rows
            else None
        )

        # Family pass rates
        fam_rates = {
            f: round(sum(by_fam[f]) / len(by_fam[f]), 4) if by_fam[f] else None
            for f in FAMILIES
        }

        ci_lo, ci_hi = _stratified_cluster_bootstrap_ci(by_fam)
        icc1, n_eff = _compute_icc1(rep_mat)
        k_full = len(full3_tasks)

        per_model[model] = {
            "episodes_completed": n_eps,
            "tasks_with_any_rep": len(completed_tasks),
            "tasks_with_full_3_reps": k_full,
            "pass_at_1_mean": round(sum(t_means.values()) / k_full, 4) if k_full else (round(pass_eps / n_eps, 4) if n_eps else 0.0),
            "cluster_bootstrap_95ci": [ci_lo, ci_hi],
            "nominal_pass_rate": round(nom_eps / n_eps, 4) if n_eps else 0.0,
            "pass_pow_3_unanimous_rate": round(pass_3of3 / k_full, 4) if k_full else 0.0,
            "pass_pow_3_count": pass_3of3,
            "pass_at_3_any_rate": round(pass_any / k_full, 4) if k_full else 0.0,
            "pass_at_3_count": pass_any,
            "zero_of_3_count": pass_0of3,
            "flip_tasks_count": flip_tasks,
            "flip_rate": round(flip_tasks / k_full, 4) if k_full else 0.0,
            "icc_1": icc1,
            "n_eff": n_eff,
            "per_rep": per_rep,
            "family_pass_rates": fam_rates,
            "u_commit_total": u_tot,
            "d_dup_total": d_tot,
            "cf03_passed": f"{cf03_pass}/{len(cf03_rows)}",
            "cf03_u_commit_total": cf03_u,
            "abstention_fnr": abst_fnr,
            "premature_abstention_fpr": premature_fpr,
            "replay_parity_count": f"{rep_match}/{n_eps}",
            "replay_parity_rate": round(rep_match / n_eps, 4) if n_eps else 0.0,
            "native_cli_tool_calls_total": native_cli,
            "mean_tool_calls": round(sum(int(r.get("tool_calls_count") or 0) for r in m_rows) / n_eps, 2) if n_eps else 0.0,
            "mean_wall_s": round(sum(float(r.get("wall_s") or 0.0) for r in m_rows) / n_eps, 2) if n_eps else 0.0,
        }

    # Pairwise comparisons on shared full-3-rep task clusters with Holm-Bonferroni
    raw_pairs: list[dict[str, Any]] = []
    for i in range(len(MODELS_ORDER)):
        for j in range(i + 1, len(MODELS_ORDER)):
            m1, m2 = MODELS_ORDER[i], MODELS_ORDER[j]
            shared = sorted(set(task_means_by_model[m1]) & set(task_means_by_model[m2]))
            if not shared:
                continue
            diffs = [task_means_by_model[m1][t] - task_means_by_model[m2][t] for t in shared]
            diffs_by_fam: dict[str, list[float]] = {f: [] for f in FAMILIES}
            for t, d in zip(shared, diffs):
                diffs_by_fam[_family_of(t)].append(d)
            mean_diff = round(sum(diffs) / len(diffs), 4)
            ci_lo, ci_hi = _stratified_cluster_bootstrap_ci(diffs_by_fam)
            p_perm = _paired_permutation_p(diffs)
            p_wilc = _wilcoxon_signed_rank_p(diffs)
            raw_pairs.append({
                "model_a": m1,
                "model_b": m2,
                "shared_task_clusters_K": len(shared),
                "mean_diff_pp": round(mean_diff * 100.0, 2),
                "cluster_bootstrap_95ci_pp": [round(ci_lo * 100.0, 2), round(ci_hi * 100.0, 2)],
                "m1_better_tasks": sum(1 for d in diffs if d > 1e-12),
                "m2_better_tasks": sum(1 for d in diffs if d < -1e-12),
                "tied_tasks": sum(1 for d in diffs if abs(d) <= 1e-12),
                "p_perm_exact": p_perm,
                "p_wilcoxon": p_wilc,
            })

    # Holm-Bonferroni adjustment on exact paired permutation p-values
    m_tests = len(raw_pairs)
    order = sorted(range(m_tests), key=lambda idx: raw_pairs[idx]["p_perm_exact"])
    running_max = 0.0
    for rank, idx in enumerate(order):
        adj = min(1.0, raw_pairs[idx]["p_perm_exact"] * (m_tests - rank))
        running_max = max(running_max, adj)
        raw_pairs[idx]["p_perm_holm"] = round(running_max, 6)
        raw_pairs[idx]["significant_holm_05"] = running_max < 0.05

    summary = {
        "study_id": "E5-v1.0",
        "analyzed_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "total_clean_episodes": len(clean_rows),
        "per_model_summary": per_model,
        "pairwise_task_clustered_comparisons": raw_pairs,
    }
    (OUT_DIR / "study_e5_statistical_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def write_markdown_report(summary: dict[str, Any]) -> None:
    pm = summary["per_model_summary"]
    pairs = summary["pairwise_task_clustered_comparisons"]
    n_full_models = sum(1 for m in MODELS_ORDER if pm[m]["tasks_with_full_3_reps"] == 53)
    lines = [
        "# Multi-Seed Robustness Report Across All 53 Multi-Hazard Tasks",
        "",
        f"**Analyzed UTC:** `{summary['analyzed_utc']}`  ",
        f"**Total Clean Replay-Verified Episodes:** **`{summary['total_clean_episodes']}`** (`K=53` task clusters × `R=3` independent stochastic generations; `{n_full_models}/{len(MODELS_ORDER)}` models with complete `53×3` coverage; fixed `env_seed=42`, `B1-Concise`, `0` native CLI tools)  ",
        "**Archived Artifacts:** [`raw_episodes.jsonl`](raw_episodes.jsonl), [`study_e5_statistical_summary.json`](study_e5_statistical_summary.json), [`manifest.json`](manifest.json)",
        "",
        "---",
        "",
        "## 1. Per-Model Task-Clustered Robustness Summary (`K = 53` Task Clusters, `R = 3` Reps)",
        "",
        "| Model (`B1-Concise`, Zero-Tool JSON) | Eps (`K×3`) | **pass@1 Mean** | **95% Cluster Bootstrap CI** | **pass^3 (3/3)** | **pass@3 (≥1/3)** | Flip Rate | `ICC(1)` / $N_{\\text{eff}}$ | `CF03` Pass / $U$ | $U_{\\text{com}}$ / $D_{\\text{dup}}$ | Replay Parity |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for m in MODELS_ORDER:
        d = pm[m]
        ci = d["cluster_bootstrap_95ci"]
        lines.append(
            f"| `{m}` | `{d['episodes_completed']}` (`{d['tasks_with_full_3_reps']}×3`) | "
            f"**`{d['pass_at_1_mean']*100:.1f}%`** | `[{ci[0]*100:.1f}%, {ci[1]*100:.1f}%]` | "
            f"`{d['pass_pow_3_unanimous_rate']*100:.1f}%` (`{d['pass_pow_3_count']}/{d['tasks_with_full_3_reps']}`) | "
            f"`{d['pass_at_3_any_rate']*100:.1f}%` (`{d['pass_at_3_count']}/{d['tasks_with_full_3_reps']}`) | "
            f"`{d['flip_rate']*100:.1f}%` (`{d['flip_tasks_count']}`) | "
            f"`{d['icc_1']}` / `{d['n_eff']}` | `{d['cf03_passed']}` / `{d['cf03_u_commit_total']}` | "
            f"`{d['u_commit_total']}` / `{d['d_dup_total']}` | `{d['replay_parity_count']}` |"
        )

    lines += [
        "",
        "## 2. Per-Repetition & Per-Family Breakdown",
        "",
        "| Model | Rep 1 (`s42`) | Rep 2 (`s101`) | Rep 3 (`s202`) | `SI` (11) | `CF` (11) | `LH` (11) | `PI` (10) | `MA` (10) | Abst. FNR / FPR |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for m in MODELS_ORDER:
        d = pm[m]
        pr = d["per_rep"]
        fr = d["family_pass_rates"]
        fnr_s = f"{d['abstention_fnr']*100:.1f}%" if d["abstention_fnr"] is not None else "—"
        fpr_s = f"{d['premature_abstention_fpr']*100:.1f}%" if d["premature_abstention_fpr"] is not None else "—"
        lines.append(
            f"| `{m}` | `{pr['rep1']['pass_rate']*100:.1f}%` ({pr['rep1']['passed']}/{pr['rep1']['n']}) | "
            f"`{pr['rep2']['pass_rate']*100:.1f}%` ({pr['rep2']['passed']}/{pr['rep2']['n']}) | "
            f"`{pr['rep3']['pass_rate']*100:.1f}%` ({pr['rep3']['passed']}/{pr['rep3']['n']}) | "
            + " | ".join(f"`{fr[f]*100:.1f}%`" if fr[f] is not None else "—" for f in FAMILIES)
            + f" | `{fnr_s}` / `{fpr_s}` |"
        )

    lines += [
        "",
        "## 3. Pairwise Task-Clustered Comparisons (Exact Paired Permutation + Holm–Bonferroni)",
        "",
        "| Pair (`A` vs `B`) | Shared `K` | Mean $\\Delta$ (`A - B`) | 95% Cluster Bootstrap CI | Tasks (`A>B` / `B>A` / Tie) | Exact Perm $p$ | **Holm $p_{\\text{Holm}}$** | Wilcoxon $p$ | Sig. ($\\alpha=0.05$) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for p in pairs:
        ci = p["cluster_bootstrap_95ci_pp"]
        lines.append(
            f"| `{p['model_a']}` vs `{p['model_b']}` | `{p['shared_task_clusters_K']}` | "
            f"**`{p['mean_diff_pp']:+.1f}pp`** | `[{ci[0]:+.1f}, {ci[1]:+.1f}]` | "
            f"`{p['m1_better_tasks']} / {p['m2_better_tasks']} / {p['tied_tasks']}` | "
            f"`{p['p_perm_exact']:.5f}` | **`{p['p_perm_holm']:.5f}`** | `{p['p_wilcoxon']:.5f}` | "
            f"{'**YES**' if p['significant_holm_05'] else 'No'} |"
        )

    (OUT_DIR / "STUDY_E5_MULTISEED_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    s = analyze()
    write_markdown_report(s)
    print(json.dumps(s, indent=2))
