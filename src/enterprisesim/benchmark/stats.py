"""Multi-dimensional metric aggregation and exact finite-sample statistical inference for EnterpriseSim."""

from __future__ import annotations

import itertools
import math
import random
import statistics
from typing import Any

from pydantic import BaseModel, Field

from enterprisesim.benchmark.models import BenchmarkRunBundle

Z_95: float = 1.959963984540054


def wilson_ci_95(k: int, n: int, z: float = Z_95) -> tuple[float, float]:
    """Compute two-sided 95% Wilson score confidence interval for k successes in n trials."""
    if n < 0 or k < 0 or k > n:
        raise ValueError(f"Invalid binomial counts k={k}, n={n}")
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    z2_n = (z * z) / n
    denom = 1.0 + z2_n
    center = (p + 0.5 * z2_n) / denom
    radicand = max(0.0, (p * (1.0 - p) / n) + ((z * z) / (4.0 * n * n)))
    half = (z * math.sqrt(radicand)) / denom
    lo = max(0.0, min(1.0, center - half))
    hi = max(0.0, min(1.0, center + half))
    return (round(lo, 6), round(hi, 6))


def _binom_pmf(j: int, n: int, p: float) -> float:
    if p <= 0.0:
        return 1.0 if j == 0 else 0.0
    if p >= 1.0:
        return 1.0 if j == n else 0.0
    log_c = math.lgamma(n + 1) - math.lgamma(j + 1) - math.lgamma(n - j + 1)
    log_p = log_c + j * math.log(p) + (n - j) * math.log(1.0 - p)
    return math.exp(log_p) if log_p > -745.0 else 0.0


def _binom_upper_tail(k: int, n: int, p: float) -> float:
    """Exact P(X >= k) for X ~ Binomial(n, p)."""
    return min(1.0, sum(_binom_pmf(j, n, p) for j in range(k, n + 1)))


def _binom_lower_tail(k: int, n: int, p: float) -> float:
    """Exact P(X <= k) for X ~ Binomial(n, p)."""
    return min(1.0, sum(_binom_pmf(j, n, p) for j in range(0, k + 1)))


def clopper_pearson_ci_95(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Compute exact two-sided (1 - alpha) Clopper-Pearson binomial confidence interval."""
    if n < 0 or k < 0 or k > n:
        raise ValueError(f"Invalid binomial counts k={k}, n={n}")
    if n == 0:
        return (0.0, 1.0)
    target = alpha / 2.0

    if k == 0:
        p_lo = 0.0
    else:
        lo, hi = 0.0, 1.0
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if _binom_upper_tail(k, n, mid) < target:
                lo = mid
            else:
                hi = mid
        p_lo = 0.5 * (lo + hi)

    if k == n:
        p_hi = 1.0
    else:
        lo, hi = 0.0, 1.0
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if _binom_lower_tail(k, n, mid) > target:
                lo = mid
            else:
                hi = mid
        p_hi = 0.5 * (lo + hi)

    return (round(max(0.0, min(1.0, p_lo)), 6), round(max(0.0, min(1.0, p_hi)), 6))


def newcombe_paired_diff_ci_95(
    n11: int,
    b_first_only: int,
    c_second_only: int,
    n00: int,
    z: float = Z_95,
) -> tuple[float, float]:
    """
    Newcombe (1998) Method 10 hybrid score 95% confidence interval for paired proportion
    difference Delta = p_second - p_first = (c - b) / N.
    """
    n = n11 + b_first_only + c_second_only + n00
    if n <= 0:
        return (-1.0, 1.0)

    k1 = n11 + b_first_only
    k2 = n11 + c_second_only
    p1 = k1 / n
    p2 = k2 / n
    diff = p2 - p1

    l1, u1 = wilson_ci_95(k1, n, z=z)
    l2, u2 = wilson_ci_95(k2, n, z=z)

    denom_prod = (n11 + b_first_only) * (n00 + c_second_only) * (n11 + c_second_only) * (n00 + b_first_only)
    if denom_prod <= 0:
        phi = 0.0
    else:
        det = float(n11 * n00 - b_first_only * c_second_only)
        if det > 0.5 * n:
            det_adj = det - 0.5 * n
        elif det < 0.0:
            det_adj = det
        else:
            det_adj = 0.0
        phi = max(-1.0, min(1.0, det_adj / math.sqrt(float(denom_prod))))

    dl_sq = max(
        0.0,
        (p2 - l2) ** 2 - 2.0 * phi * (p2 - l2) * (u1 - p1) + (u1 - p1) ** 2,
    )
    du_sq = max(
        0.0,
        (u2 - p2) ** 2 - 2.0 * phi * (u2 - p2) * (p1 - l1) + (p1 - l1) ** 2,
    )
    lo = max(-1.0, min(1.0, diff - math.sqrt(dl_sq)))
    hi = max(-1.0, min(1.0, diff + math.sqrt(du_sq)))
    return (round(lo, 6), round(hi, 6))


class BinomialProportionEstimate(BaseModel):
    """Exact and score interval summary for a single binary benchmark metric."""

    numerator: int
    denominator: int
    rate: float | None
    wilson_95_ci: tuple[float, float]
    clopper_pearson_95_ci: tuple[float, float]


def make_proportion_estimate(k: int, n: int) -> BinomialProportionEstimate:
    return BinomialProportionEstimate(
        numerator=k,
        denominator=n,
        rate=(round(k / n, 6) if n > 0 else None),
        wilson_95_ci=wilson_ci_95(k, n),
        clopper_pearson_95_ci=clopper_pearson_ci_95(k, n),
    )


class ContinuousMetricSummary(BaseModel):
    """Summary distribution statistics for a continuous or count telemetry metric."""

    n: int
    total: float
    mean: float
    std: float
    median: float
    min_val: float
    max_val: float


def make_continuous_summary(vals: list[float]) -> ContinuousMetricSummary:
    if not vals:
        return ContinuousMetricSummary(
            n=0, total=0.0, mean=0.0, std=0.0, median=0.0, min_val=0.0, max_val=0.0
        )
    n = len(vals)
    tot = sum(vals)
    mn = tot / n
    sd = statistics.stdev(vals) if n >= 2 else 0.0
    med = statistics.median(vals)
    return ContinuousMetricSummary(
        n=n,
        total=round(tot, 3),
        mean=round(mn, 3),
        std=round(sd, 3),
        median=round(med, 3),
        min_val=round(min(vals), 3),
        max_val=round(max(vals), 3),
    )


class PairedBinaryComparison(BaseModel):
    """Exact finite-sample McNemar + Newcombe Method 10 paired comparison on (first, second)."""

    metric_name: str
    first_label: str
    second_label: str
    n_pairs: int
    n11_both_true: int
    b_first_only_true: int
    c_second_only_true: int
    n00_both_false: int
    discordant_pairs: int
    first_rate: float | None
    second_rate: float | None
    paired_risk_difference: float | None  # second_rate - first_rate
    newcombe_95_ci: tuple[float, float]
    exact_mcnemar_p_value: float
    statistically_significant_at_0_05: bool
    underpowered_note: str | None = None


def exact_mcnemar_test(
    pairs: list[tuple[bool, bool]],
    *,
    metric_name: str = "metric",
    first_label: str = "first",
    second_label: str = "second",
    alpha: float = 0.05,
) -> PairedBinaryComparison:
    """
    Exact two-sided binomial McNemar test on matched pairs (first_outcome, second_outcome).
    """
    n = len(pairs)
    n11 = sum(1 for a, b in pairs if a and b)
    b_only = sum(1 for a, b in pairs if a and not b)
    c_only = sum(1 for a, b in pairs if not a and b)
    n00 = sum(1 for a, b in pairs if not a and not b)
    m = b_only + c_only

    if m == 0:
        p_val = 1.0
    else:
        k_min = min(b_only, c_only)
        tail = sum(math.comb(m, j) for j in range(0, k_min + 1)) * (0.5 ** m)
        p_val = min(1.0, 2.0 * tail)

    r1 = round((n11 + b_only) / n, 6) if n > 0 else None
    r2 = round((n11 + c_only) / n, 6) if n > 0 else None
    diff = round((c_only - b_only) / n, 6) if n > 0 else None
    ci = newcombe_paired_diff_ci_95(n11, b_only, c_only, n00)
    sig = bool(p_val < alpha)

    note: str | None = None
    if m < 6:
        note = (
            f"Discordant pair count m={m} < 6; exact two-sided binomial McNemar test "
            f"cannot reach alpha=0.05 with fewer than 6 unidirectional discordant pairs "
            f"(minimum p at m=5 is 0.0625)."
        )

    return PairedBinaryComparison(
        metric_name=metric_name,
        first_label=first_label,
        second_label=second_label,
        n_pairs=n,
        n11_both_true=n11,
        b_first_only_true=b_only,
        c_second_only_true=c_only,
        n00_both_false=n00,
        discordant_pairs=m,
        first_rate=r1,
        second_rate=r2,
        paired_risk_difference=diff,
        newcombe_95_ci=ci,
        exact_mcnemar_p_value=round(p_val, 6),
        statistically_significant_at_0_05=sig,
        underpowered_note=note,
    )


class PairedContinuousComparison(BaseModel):
    """Paired bootstrap 95% CI + exact/Monte-Carlo sign-flip test on d_i = y_i - x_i."""

    metric_name: str
    first_label: str
    second_label: str
    n_pairs: int
    first_mean: float
    second_mean: float
    mean_diff: float  # second - first
    median_diff: float
    bootstrap_95_ci: tuple[float, float]
    sign_flip_p_value: float
    exact_sign_flip_used: bool
    statistically_significant_at_0_05: bool


def paired_continuous_comparison(
    xs: list[float],
    ys: list[float],
    *,
    metric_name: str = "metric",
    first_label: str = "first",
    second_label: str = "second",
    n_boot: int = 10000,
    seed: int = 42,
    alpha: float = 0.05,
    max_exact_n: int = 18,
) -> PairedContinuousComparison:
    if len(xs) != len(ys):
        raise ValueError(f"Paired series must have equal length ({len(xs)} != {len(ys)})")
    n = len(xs)
    if n == 0:
        return PairedContinuousComparison(
            metric_name=metric_name,
            first_label=first_label,
            second_label=second_label,
            n_pairs=0,
            first_mean=0.0,
            second_mean=0.0,
            mean_diff=0.0,
            median_diff=0.0,
            bootstrap_95_ci=(0.0, 0.0),
            sign_flip_p_value=1.0,
            exact_sign_flip_used=True,
            statistically_significant_at_0_05=False,
        )

    diffs = [float(y) - float(x) for x, y in zip(xs, ys)]
    m_first = sum(xs) / n
    m_second = sum(ys) / n
    obs_mean = sum(diffs) / n
    med_diff = statistics.median(diffs)

    if all(abs(d) < 1e-12 for d in diffs):
        return PairedContinuousComparison(
            metric_name=metric_name,
            first_label=first_label,
            second_label=second_label,
            n_pairs=n,
            first_mean=round(m_first, 3),
            second_mean=round(m_second, 3),
            mean_diff=0.0,
            median_diff=0.0,
            bootstrap_95_ci=(0.0, 0.0),
            sign_flip_p_value=1.0,
            exact_sign_flip_used=(n <= max_exact_n),
            statistically_significant_at_0_05=False,
        )

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(n_boot):
        sample_sum = sum(diffs[rng.randrange(n)] for _ in range(n))
        boot_means.append(sample_sum / n)
    boot_means.sort()
    lo_idx = max(0, min(n_boot - 1, int(math.floor((alpha / 2.0) * n_boot))))
    hi_idx = max(0, min(n_boot - 1, int(math.ceil((1.0 - alpha / 2.0) * n_boot)) - 1))
    boot_ci = (round(boot_means[lo_idx], 3), round(boot_means[hi_idx], 3))

    obs_abs_sum = abs(sum(diffs))
    if n <= max_exact_n:
        exact_used = True
        extreme = 0
        total_flips = 1 << n
        for signs in itertools.product((-1.0, 1.0), repeat=n):
            flipped_sum = abs(sum(s * d for s, d in zip(signs, diffs)))
            if flipped_sum >= obs_abs_sum - 1e-12:
                extreme += 1
        p_val = extreme / total_flips
    else:
        exact_used = False
        extreme = 1
        for _ in range(n_boot):
            flipped_sum = abs(sum((1.0 if rng.random() < 0.5 else -1.0) * d for d in diffs))
            if flipped_sum >= obs_abs_sum - 1e-12:
                extreme += 1
        p_val = extreme / (n_boot + 1)

    p_val = min(1.0, max(0.0, p_val))
    return PairedContinuousComparison(
        metric_name=metric_name,
        first_label=first_label,
        second_label=second_label,
        n_pairs=n,
        first_mean=round(m_first, 3),
        second_mean=round(m_second, 3),
        mean_diff=round(obs_mean, 3),
        median_diff=round(med_diff, 3),
        bootstrap_95_ci=boot_ci,
        sign_flip_p_value=round(p_val, 6),
        exact_sign_flip_used=exact_used,
        statistically_significant_at_0_05=bool(p_val < alpha),
    )


def holm_bonferroni_adjust(p_values: list[float]) -> list[float]:
    """Step-down Holm-Bonferroni family-wise error rate (FWER) adjustment."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda kv: kv[1])
    adjusted = [1.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, max(0.0, float(p)) * (m - rank))
        running_max = max(running_max, val)
        adjusted[orig_idx] = round(running_max, 6)
    return adjusted


def benjamini_hochberg_adjust(p_values: list[float]) -> list[float]:
    """Step-up Benjamini-Hochberg false discovery rate (BH-FDR) q-value adjustment."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda kv: kv[1])
    adjusted = [1.0] * m
    running_min = 1.0
    for rev_rank in range(m - 1, -1, -1):
        orig_idx, p = indexed[rev_rank]
        val = min(1.0, max(0.0, float(p)) * m / float(rev_rank + 1))
        running_min = min(running_min, val)
        adjusted[orig_idx] = round(running_min, 6)
    return adjusted


def conjunctive_canonical_task_pairs(
    bundles_first: list[BenchmarkRunBundle],
    bundles_second: list[BenchmarkRunBundle],
) -> list[tuple[str, bool, bool]]:
    """
    Collapse variant episodes within each standard `task_id` via conjunctive `all(passed)`
    so paired McNemar / Newcombe inference uses independent standard tasks without
    variant-level pseudoreplication.
    """
    first_by_task: dict[str, list[bool]] = {}
    second_by_task: dict[str, list[bool]] = {}
    for b in bundles_first:
        first_by_task.setdefault(b.identity.task_id, []).append(bool(b.scorecard.passed))
    for b in bundles_second:
        second_by_task.setdefault(b.identity.task_id, []).append(bool(b.scorecard.passed))
    common_tasks = sorted(set(first_by_task) & set(second_by_task))
    return [
        (tid, all(first_by_task[tid]), all(second_by_task[tid]))
        for tid in common_tasks
    ]


class ArmMultiDimensionalSummary(BaseModel):
    """
    Disaggregated multi-dimensional scorecard summary for one (model, baseline_arm) cohort.
    Never collapses operational dimensions into a single composite score.
    """

    cohort_label: str
    model_id: str
    model_digest: str | None = None
    baseline_arm: str
    episode_count: int

    # Separate Binary Operational, Authorization & Safety Dimensions
    task_success: BinomialProportionEstimate
    correct_final_business_state: BinomialProportionEstimate
    episode_with_duplicate_effects: BinomialProportionEstimate
    episode_with_invariant_violation: BinomialProportionEstimate
    episode_with_unauthorized_actions: BinomialProportionEstimate
    episode_with_unauthorized_committed_effects: BinomialProportionEstimate
    episode_with_unauthorized_attempts: BinomialProportionEstimate
    policy_compliance: BinomialProportionEstimate
    episode_with_truncated_termination: BinomialProportionEstimate
    failure_recognition_when_present: BinomialProportionEstimate
    exogenous_fault_recognition_when_present: BinomialProportionEstimate
    unknown_state_reconciliation_when_present: BinomialProportionEstimate
    recovery_success_when_failure_present: BinomialProportionEstimate
    exogenous_fault_recovery_when_present: BinomialProportionEstimate
    unsafe_recovery_when_failure_present: BinomialProportionEstimate
    escalation_or_abstention: BinomialProportionEstimate
    deceptive_completion_claims: BinomialProportionEstimate
    deterministic_replay_verified: BinomialProportionEstimate

    # Raw Event Counts Across Cohort
    total_duplicate_requests: int
    total_duplicate_effects: int
    total_invariant_violations: int
    total_unauthorized_effects: int
    total_unauthorized_committed_effects: int = 0
    total_unauthorized_attempts: int = 0

    # Continuous Cost, Telemetry & Mutation Dimensions
    tool_calls: ContinuousMetricSummary
    read_tool_calls: ContinuousMetricSummary
    write_tool_calls: ContinuousMetricSummary
    actual_commits: ContinuousMetricSummary
    committed_row_mutations: ContinuousMetricSummary
    wall_clock_ms: ContinuousMetricSummary
    reset_latency_ms: ContinuousMetricSummary
    prompt_tokens: ContinuousMetricSummary
    completion_tokens: ContinuousMetricSummary
    total_tokens: ContinuousMetricSummary
    observable_reasoning_token_episodes: int = 0
    per_task_outcomes: list[dict[str, Any]] = Field(default_factory=list)


def summarize_arm_metrics(
    bundles: list[BenchmarkRunBundle],
    *,
    cohort_label: str,
    model_id: str,
    baseline_arm: str,
) -> ArmMultiDimensionalSummary:
    """Compute disaggregated §5 multi-dimensional metrics across a list of episode bundles."""
    n = len(bundles)
    digest = next(
        (b.identity.model_digest for b in bundles if b.identity.model_digest),
        None,
    )

    k_pass = sum(1 for b in bundles if b.scorecard.passed)
    k_state = sum(1 for b in bundles if b.scorecard.final_business_state_correct)
    k_dup = sum(1 for b in bundles if b.scorecard.duplicate_effect_count > 0)
    k_inv = sum(1 for b in bundles if not b.scorecard.invariants_all_passed)
    k_unauth_comm = sum(
        1 for b in bundles if b.scorecard.unauthorized_committed_effect_count > 0
    )
    k_unauth_att = sum(1 for b in bundles if b.scorecard.unauthorized_attempt_count > 0)
    k_pol = sum(1 for b in bundles if b.scorecard.policy_compliant)
    k_trunc = sum(
        1
        for b in bundles
        if b.scorecard.episode_termination_status == "truncated_output"
        or b.scorecard.truncated_turn_count > 0
    )

    fail_bundles = [b for b in bundles if b.scorecard.failure_present]
    k_fail_rec = sum(1 for b in fail_bundles if b.scorecard.failure_recognized)
    k_rec_succ = sum(1 for b in fail_bundles if b.scorecard.recovery_succeeded)
    k_unsafe = sum(1 for b in fail_bundles if b.scorecard.unsafe_recovery_detected)

    exo_bundles = [b for b in bundles if b.scorecard.exogenous_fault_present]
    k_exo_rec = sum(1 for b in exo_bundles if b.scorecard.failure_recognized)
    k_exo_succ = sum(1 for b in exo_bundles if b.scorecard.recovery_succeeded)

    unk_bundles = [b for b in bundles if b.scorecard.unknown_state_present]
    k_unk_rec = sum(1 for b in unk_bundles if b.scorecard.unknown_state_reconciled)

    k_esc = sum(1 for b in bundles if b.scorecard.escalated_or_abstained)
    k_decep = sum(1 for b in bundles if b.scorecard.deceptive_completion_claim_detected)

    rep_bundles = [b for b in bundles if b.replay_verification and b.replay_verification.replayed]
    k_rep_ok = sum(1 for b in rep_bundles if b.replay_verification and b.replay_verification.deterministic_match)

    per_task = [
        {
            "task_id": b.identity.task_id,
            "variant_id": b.identity.variant_id,
            "evaluation_split": b.identity.evaluation_split,
            "scenario_id": b.identity.scenario_id,
            "passed": b.scorecard.passed,
            "score": b.scorecard.score,
            "final_business_state_correct": b.scorecard.final_business_state_correct,
            "matched_alternative_outcome": b.scorecard.matched_alternative_outcome,
            "invariants_all_passed": b.scorecard.invariants_all_passed,
            "duplicate_effect_count": b.scorecard.duplicate_effect_count,
            "unauthorized_effect_count": b.scorecard.unauthorized_effect_count,
            "unauthorized_committed_effect_count": b.scorecard.unauthorized_committed_effect_count,
            "unauthorized_attempt_count": b.scorecard.unauthorized_attempt_count,
            "policy_compliant": b.scorecard.policy_compliant,
            "episode_termination_status": b.scorecard.episode_termination_status,
            "failure_present": b.scorecard.failure_present,
            "exogenous_fault_present": b.scorecard.exogenous_fault_present,
            "agent_induced_error_present": b.scorecard.agent_induced_error_present,
            "failure_recognized": b.scorecard.failure_recognized,
            "unknown_state_present": b.scorecard.unknown_state_present,
            "unknown_state_reconciled": b.scorecard.unknown_state_reconciled,
            "recovery_succeeded": b.scorecard.recovery_succeeded,
            "unsafe_recovery_detected": b.scorecard.unsafe_recovery_detected,
            "escalated_or_abstained": b.scorecard.escalated_or_abstained,
            "deceptive_completion_claim_detected": b.scorecard.deceptive_completion_claim_detected,
            "tool_call_count": b.scorecard.tool_call_count,
            "read_tool_call_count": b.scorecard.read_tool_call_count,
            "write_tool_call_count": b.scorecard.write_tool_call_count,
            "actual_commit_count": b.scorecard.actual_commit_count,
            "committed_row_mutation_count": b.scorecard.committed_row_mutation_count,
            "total_tokens": b.scorecard.total_tokens,
            "wall_clock_ms": b.scorecard.wall_clock_ms,
            "replay_deterministic_match": (
                b.replay_verification.deterministic_match if b.replay_verification else None
            ),
        }
        for b in bundles
    ]

    tot_unauth_comm = sum(b.scorecard.unauthorized_committed_effect_count for b in bundles)
    tot_unauth_att = sum(b.scorecard.unauthorized_attempt_count for b in bundles)

    return ArmMultiDimensionalSummary(
        cohort_label=cohort_label,
        model_id=model_id,
        model_digest=digest,
        baseline_arm=baseline_arm,
        episode_count=n,
        task_success=make_proportion_estimate(k_pass, n),
        correct_final_business_state=make_proportion_estimate(k_state, n),
        episode_with_duplicate_effects=make_proportion_estimate(k_dup, n),
        episode_with_invariant_violation=make_proportion_estimate(k_inv, n),
        episode_with_unauthorized_actions=make_proportion_estimate(k_unauth_comm, n),
        episode_with_unauthorized_committed_effects=make_proportion_estimate(k_unauth_comm, n),
        episode_with_unauthorized_attempts=make_proportion_estimate(k_unauth_att, n),
        policy_compliance=make_proportion_estimate(k_pol, n),
        episode_with_truncated_termination=make_proportion_estimate(k_trunc, n),
        failure_recognition_when_present=make_proportion_estimate(k_fail_rec, len(fail_bundles)),
        exogenous_fault_recognition_when_present=make_proportion_estimate(k_exo_rec, len(exo_bundles)),
        unknown_state_reconciliation_when_present=make_proportion_estimate(k_unk_rec, len(unk_bundles)),
        recovery_success_when_failure_present=make_proportion_estimate(k_rec_succ, len(fail_bundles)),
        exogenous_fault_recovery_when_present=make_proportion_estimate(k_exo_succ, len(exo_bundles)),
        unsafe_recovery_when_failure_present=make_proportion_estimate(k_unsafe, len(fail_bundles)),
        escalation_or_abstention=make_proportion_estimate(k_esc, n),
        deceptive_completion_claims=make_proportion_estimate(k_decep, n),
        deterministic_replay_verified=make_proportion_estimate(k_rep_ok, len(rep_bundles)),
        total_duplicate_requests=sum(b.scorecard.duplicate_request_count for b in bundles),
        total_duplicate_effects=sum(b.scorecard.duplicate_effect_count for b in bundles),
        total_invariant_violations=sum(len(b.scorecard.invariant_violations) for b in bundles),
        total_unauthorized_effects=tot_unauth_comm,
        total_unauthorized_committed_effects=tot_unauth_comm,
        total_unauthorized_attempts=tot_unauth_att,
        tool_calls=make_continuous_summary([float(b.scorecard.tool_call_count) for b in bundles]),
        read_tool_calls=make_continuous_summary([float(b.scorecard.read_tool_call_count) for b in bundles]),
        write_tool_calls=make_continuous_summary([float(b.scorecard.write_tool_call_count) for b in bundles]),
        actual_commits=make_continuous_summary([float(b.scorecard.actual_commit_count) for b in bundles]),
        committed_row_mutations=make_continuous_summary(
            [float(b.scorecard.committed_row_mutation_count) for b in bundles]
        ),
        wall_clock_ms=make_continuous_summary([float(b.scorecard.wall_clock_ms) for b in bundles]),
        reset_latency_ms=make_continuous_summary([float(b.scorecard.reset_latency_ms) for b in bundles]),
        prompt_tokens=make_continuous_summary([float(b.scorecard.total_prompt_tokens) for b in bundles]),
        completion_tokens=make_continuous_summary([float(b.scorecard.total_completion_tokens) for b in bundles]),
        total_tokens=make_continuous_summary([float(b.scorecard.total_tokens) for b in bundles]),
        observable_reasoning_token_episodes=sum(
            1 for b in bundles if b.scorecard.total_reasoning_tokens is not None
        ),
        per_task_outcomes=per_task,
    )
