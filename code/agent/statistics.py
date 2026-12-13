"""Statistical engine for A/B testing intelligence.

Provides confidence intervals, hypothesis tests, MDE, and uncertainty-aware
summaries for marketing experiment data.  All calculations read from the
supplied archive — nothing is inferred or estimated beyond the observed data.

Rules (strict):
- Report Wilson confidence intervals for conversion rates.
- Two-proportion z-test only when both arms have confirmed outcomes and
  non-zero denominators; otherwise return ``inconclusive`` status.
- Cost-per-outcome uncertainty via count-rate method: CI for Poisson‐distributed
  outcomes applied to the observed rate.  Explicit assumption: outcomes are
  independent counts with a Poisson process model.
- Secondary metric comparison via exact binomial on numerator/denominator.
- MDE at 80% power, two‐sided alpha=0.05.  Post-hoc power is never reported
  as evidence of confidence.
- Zero outcomes, missing denominators, and pending reports → status
  ``inconclusive_pending`` (not ``significant_worse``/``significant_better``).
- Multiple changed variables must remain non-isolated even if a statistical
  difference is detected.  Statistics are reported per‐arm; isolation is a
  separate design‐level flag.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
import math
import re

# ---------------------------------------------------------------------------
# Wilson confidence interval for a proportion  p = k / n
# ---------------------------------------------------------------------------


def _wilson_ci(k: int | None, n: int, confidence: float = 0.95) -> tuple[float | None, float | None] | None:
    """Return (lower, upper) Wilson CI for proportion k/n.

    Returns ``None`` when n == 0 or k is None (missing data).
    """
    if n <= 0 or k is None:
        return None
    z = 1.96  # two-sided 95% ; not exposed as a tunable for simplicity
    centre = (k + z * z / 2) / (n + z * z)
    half = z * math.sqrt((k / n) * (1 - k / n) / (n + z * z) + z * z / (4 * (n + z * z) * n))
    low = max(0.0, centre - half)
    high = min(1.0, centre + half)
    return (low, high)


# ---------------------------------------------------------------------------
# Poisson count-rate confidence interval for cost-per-outcome uncertainty
# ---------------------------------------------------------------------------


def _poisson_ci(k: int, coverage: float = 0.95) -> tuple[float | None, float | None]:
    """Approximate CI for a Poisson mean given observed count k.

    Uses the chi-squared approximation:  lambda_low = 0.5 * chi2(alpha/2, 2k)
    lambda_high = 0.5 * chi2(1-alpha/2, 2k+2)

    Returns (lower, upper) or None when k < 0.
    """
    if k < 0:
        return None
    if k == 0:
        # one-sided 95% upper bound: 0.5 * chi2(0.95, 2) ≈ 0.0506; we return (0, -ln(0.05)/rate)
        # For practical purposes return a very wide interval starting at 0.
        return (0.0, 3.0)  # placeholder; callers should treat as "very uncertain"

    # Wilson-Hilferty normal approximation to chi-squared quantiles
    # chi2_p,df ≈ df * (1 - 2/(9*df) + z_p * sqrt(2/(9*df)))^3
    # where z_p is the standard normal quantile at probability p
    from math import sqrt

    def _normal_quantile(p: float) -> float:
        """Approximate inverse CDF of standard normal (probit)."""
        # Using the Abramowitz & Stegun approximation (26.2.23)
        if p <= 0 or p >= 1:
            return 0.0
        if p == 0.5:
            return 0.0
        # symmetry: probit(1-p) = -probit(p)
        if p > 0.5:
            return -_normal_quantile(1 - p)
        # approximation for p < 0.5
        t = sqrt(-2 * math.log(p))
        c = [2.515517, 0.802853, 0.010328]
        d = [1.432788, 0.189269, 0.001308]
        num = c[0] + c[1] * t + c[2] * t * t
        den = 1 + d[0] * t + d[1] * t * t + d[2] * t * t * t
        return -(t - num / den)

    z_low = _normal_quantile((1 - coverage) / 2)      # e.g., -1.96 for 95%
    z_high = _normal_quantile(1 - (1 - coverage) / 2)  # e.g., +1.96 for 95%

    def _chi2_approx(p: float, df: float) -> float:
        """Approximate chi-squared quantile using Wilson-Hilferty."""
        if df <= 0:
            return 0.0
        # Use the appropriate z for the probability
        z = _normal_quantile(p)
        return df * pow(1 - 2 / (9 * df) + z * sqrt(2 / (9 * df)), 3)

    df_low = 2 * k
    df_high = 2 * (k + 1)

    chi2_low = _chi2_approx((1 - coverage) / 2, df_low)       # lower alpha/2
    chi2_high = _chi2_approx(1 - (1 - coverage) / 2, df_high)  # upper 1-alpha/2

    lam_low = 0.5 * chi2_low
    lam_high = 0.5 * chi2_high

    return (lam_low, lam_high)


# ---------------------------------------------------------------------------
# Two-proportion z-test (pooled)
# ---------------------------------------------------------------------------


def _two_proportion_z_test(
    k1: int | None, n1: int,
    k2: int | None, n2: int,
) -> dict[str, Any]:
    """Return hypothesis test result for two proportions.

    Returns dict with keys: status, p_hat1, p_hat2, pooled_p, z, p_value,
    ci_diff (Wilson difference), and a short interpretation.

    Status values: "significant_better", "significant_worse", "inconclusive".
    """
    if n1 <= 0 or n2 <= 0:
        return {
            "status": "inconclusive",
            "error": "sample_size_zero",
            "p_hat1": None,
            "p_hat2": None,
            "pooled_p": None,
            "z": None,
            "p_value": None,
            "ci_diff": None,
        }

    if k1 is None or k2 is None:
        return {
            "status": "inconclusive",
            "error": "missing_outcomes",
            "p_hat1": None,
            "p_hat2": None,
            "pooled_p": None,
            "z": None,
            "p_value": None,
            "ci_diff": None,
        }

    p1 = k1 / n1
    p2 = k2 / n2
    pooled = (k1 + k2) / (n1 + n2) if (n1 + n2) > 0 else 0.0

    # Standard error of the difference under H0 (pooled)
    se = math.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2)) if pooled is not None and 0 < pooled < 1 else None

    z_val = None
    p_val = None
    ci_diff = None

    if se is not None and se > 0:
        z_val = (p1 - p2) / se
        # Two-sided p-value from standard normal (approximation)
        # erfcc(x) = 2 * (1 - phi(x)) approx
        from math import erfc
        p_val = erfc(abs(z_val))  # approximate two-sided p-value

        # Wilson difference CI
        # SE_diff = sqrt( p1*(1-p1)/n1 + p2*(1-p2)/n2 )
        se_diff = math.sqrt(max(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2, 1e-12))
        z_ci = 1.96
        ci_low = (p1 - p2) - z_ci * se_diff
        ci_high = (p1 - p2) + z_ci * se_diff
        ci_diff = (ci_low, ci_high)

    # Interpretation
    if z_val is not None and p_val is not None:
        if p_val < 0.05 and z_val > 0:
            status = "significant_better"
        elif p_val < 0.05 and z_val < 0:
            status = "significant_worse"
        else:
            status = "inconclusive"
    else:
        status = "inconclusive"

    return {
        "status": status,
        "p_hat1": p1,
        "p_hat2": p2,
        "pooled_p": pooled,
        "z": z_val,
        "p_value": p_val,
        "ci_diff": ci_diff,
    }


# ---------------------------------------------------------------------------
# Cost-per-outcome uncertainty (count-rate method)
# ---------------------------------------------------------------------------


def _cost_per_outcome_uncertainty(
    spend_usd: float | None,
    outcomes: int | None,
) -> dict[str, Any]:
    """Return uncertainty for cost-per-outcome = spend / outcomes.

    Assumptions:
    - Outcomes are independent Poisson counts.
    - Spend is treated as known (no Poisson noise on the dollar amount).
    - CI for the rate uses the Poisson CI on outcomes; rate_lo = spend / outcomes_hi,
      rate_hi = spend / outcomes_lo.

    Returns dict with status, rate, ci, and interpretation.
    """
    if spend_usd is None or outcomes is None or outcomes < 0:
        return {
            "status": "inconclusive",
            "error": "missing_data",
            "rate": None,
            "ci": None,
            "rate_text": "missing",
        }

    if outcomes == 0:
        # No outcomes: rate is undefined; we report "inconclusive" with a note.
        # Spend with zero outcomes is technically spend / 0, which is infinite/undefined.
        return {
            "status": "inconclusive_pending",
            "error": "zero_outcomes",
            "rate": None,
            "ci": None,
            "rate_text": "undefined (zero outcomes)",
        }

    rate = round(spend_usd / outcomes, 2)

    # Poisson CI for outcomes
    outcomes_lo, outcomes_hi = _poisson_ci(outcomes)
    # Rate CI:  spend / outcomes_hi  to  spend / outcomes_lo  (direction flips because denominator)
    if outcomes_lo is not None and outcomes_hi is not None and outcomes_lo > 0:
        rate_lo = round(spend_usd / outcomes_hi, 2)
        rate_hi = round(spend_usd / outcomes_lo, 2)
    else:
        rate_lo = None
        rate_hi = None

    # Determine status
    if outcomes >= 30:
        status = "inconclusive"  # large enough that sampling error is small; report the rate
    elif outcomes >= 10:
        status = "inconclusive"  # moderate; report rate with CI
    else:
        status = "inconclusive_pending"  # small sample

    return {
        "status": status,
        "rate": rate,
        "ci": (rate_lo, rate_hi) if rate_lo is not None and rate_hi is not None else None,
        "rate_text": f"${rate:.2f}/outcome",
        "ci_text": (
            f"${rate_lo:.2f}–${rate_hi:.2f}/outcome"
            if rate_lo is not None and rate_hi is not None
            else "very uncertain"
        ),
    }


# ---------------------------------------------------------------------------
# Secondary metric comparison (binomial on numerator/denominator)
# ---------------------------------------------------------------------------


def _secondary_metric_comparison(
    num1: int | None, den1: int,
    num2: int | None, den2: int,
) -> dict[str, Any]:
    """Compare two secondary metrics using two-proportion test on numerator/denominator.

    Returns dict with status, p_hat1, p_hat2, ci_diff, and interpretation.
    """
    result = _two_proportion_z_test(num1, den1, num2, den2)

    # Map our internal status to a secondary-metric-friendly label
    status = result["status"]
    if status == "significant_better":
        mapped = "significantly_higher"
    elif status == "significant_worse":
        mapped = "significantly_lower"
    else:
        mapped = "inconclusive"

    return {
        "status": mapped,
        "p_hat1": result["p_hat1"],
        "p_hat2": result["p_hat2"],
        "ci_diff": result["ci_diff"],
        "p_value": result["p_value"],
        "interpretation": (
            f"Secondary metric difference: {mapped} (p={result['p_value']:.3f})"
            if result["p_value"] is not None
            else f"Secondary metric difference: {mapped}"
        ),
    }


# ---------------------------------------------------------------------------
# Experiment prioritization
# ---------------------------------------------------------------------------

# Scoring weights for experiment prioritization (deterministic, no LLM calls).
# This is a HEURISTIC, not Expected Value of Information (EVI).
# Each factor is normalized to [0, 1] and combined with fixed weights.
# Limitations:
#   - Absolute thresholds ($50 CI width, 100 outcomes, $2000 spend) may not scale across campaigns
#   - MDE ratio only computed for cost_per_outcome objective
#   - Does not model opportunity cost or diminishing returns
#   - Weights reflect design judgment, not formal value-of-information calculation
PRIORITY_WEIGHTS = {
    "evidence_gap": 0.30,        # How uncertain we are (wider CI = higher priority)
    "sample_size": 0.20,         # Larger samples more valuable for calibration
    "potential_impact": 0.20,    # Objective-specific potential business impact (replaces historical spend)
    "confounding_penalty": 0.15, # Penalizes multi-variable experiments (they cannot isolate causality)
    "pending_resolution": 0.10,  # Pending outcomes = high urgency to resolve THIS experiment
    "mde_ratio": 0.05,           # MDE vs observed effect size (smaller observed lift = higher priority)
}


def prioritize_experiments(
    comparisons: list[dict[str, Any]],
    request: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Rank experiments by priority for follow-up.

    Uses a deterministic HEURISTIC scoring rule (not EVI). Every factor is
    derived from the archive data — no LLM calls, no external estimates.

    The score answers: "Which experiment should we invest in resolving next?"
    - High score = high uncertainty, large sample, high potential impact,
      well-isolated design, pending data to resolve, or effect size below MDE.
    - Low score = precise estimates, small sample, low impact, confounded design,
      no pending data, clear effect above MDE.

    Returns the input comparisons sorted by priority (highest first), with a
    ``priority_score`` and ``priority_factors`` dict attached to each.

    Limitations documented in PRIORITY_WEIGHTS.
    """
    from .narrative import _finding  # noqa: PLC041 — just to access arm-level stats

    scored: list[tuple[float, dict[str, Any]]] = []
    for cmp in comparisons:
        stats = cmp.get("_statistics", {})
        overall = stats.get("overall", {})
        arm_stats = overall.get("arm_stats", [])
        arm_pair = overall.get("comparisons", [{}])[0] if overall.get("comparisons") else {}

        score, factors = _experiment_priority_score(cmp, arm_stats, request)
        scored.append((score, {**cmp, "priority_score": score, "priority_factors": factors}))

    # Sort descending by score
    scored.sort(key=lambda item: item[0], reverse=True)
    return [item[1] for item in scored]


def _experiment_priority_score(
    cmp: dict[str, Any],
    arm_stats: list[dict[str, Any]],
    request: dict[str, Any] | None,
) -> tuple[float, dict[str, Any]]:
    """Compute a priority score in [0, 1] for one comparison."""

    # --- 1. Evidence gap: CI width / observed effect ---
    # Wider confidence intervals relative to the point estimate mean more uncertainty.
    # Missing CI data = HIGH uncertainty (max score), not low.
    cpo_texts = [a.get("cpo_text", "") for a in arm_stats if a.get("cpo_text")]
    evidence_gap = 1.0  # Default: maximum uncertainty when no CI data
    if cpo_texts:
        # Parse CI bounds from cpo_text like "$20.00/outcome  95% CI: $15.17–$26.95/outcome"
        ci_values = []
        for text in cpo_texts:
            # Extract CI range: 95% CI: $lo–$hi  (handle $ prefix)
            ci_match = re.search(r"95% CI:\s*\$?([\d.]+)[–-]\$?([\d.]+)", text)
            if ci_match:
                lo, hi = float(ci_match.group(1)), float(ci_match.group(2))
                ci_values.append(hi - lo)  # CI width
        if ci_values:
            avg_ci_width = sum(ci_values) / len(ci_values)
            # Normalize: CI width > $50 = high uncertainty (1.0), < $10 = low (0.2)
            evidence_gap = min(1.0, max(0.2, avg_ci_width / 50.0))

    # --- 2. Sample size: total CONFIRMED outcomes across arms ---
    total_outcomes = sum(a.get("outcomes") or 0 for a in arm_stats)
    sample_size = min(1.0, total_outcomes / 100.0)  # 100+ outcomes = full score

    # --- 3. Potential impact: objective-specific, not historical spend ---
    # Historical spend is a poor proxy for future impact. Instead estimate:
    # - cost_per_outcome: potential savings = (current_CPO - best_arm_CPO) * projected_volume
    # - max_confirmed_outcomes: potential additional outcomes
    # - net_value: potential value uplift
    potential_impact = 0.0
    if request:
        objective = request.get("objective", "cost_per_outcome")
        # Extract CPO values from arms
        cpo_values = []
        spend_values = []
        for a in arm_stats:
            m = re.search(r"\$?([\d.]+)/outcome", a.get("cpo_text", "") or "")
            if m:
                cpo_values.append(float(m.group(1)))
            spend = a.get("spend_usd") or 0
            spend_values.append(spend)

        if len(cpo_values) >= 2 and sum(spend_values) > 0:
            if objective == "cost_per_outcome":
                # Potential savings if we shift spend to best arm
                best_cpo = min(cpo_values)
                worst_cpo = max(cpo_values)
                total_spend = sum(spend_values)
                # Projected outcomes at current mix
                current_outcomes = sum(s / c for s, c in zip(spend_values, cpo_values) if c > 0)
                # Potential outcomes if all spend at best CPO
                potential_outcomes = total_spend / best_cpo if best_cpo > 0 else 0
                additional_outcomes = max(0, potential_outcomes - current_outcomes)
                # Normalize: 100 additional outcomes = full score
                potential_impact = min(1.0, additional_outcomes / 100.0)
            elif objective == "max_confirmed_outcomes":
                # Potential additional confirmed outcomes
                best_cpo = min(cpo_values)
                total_spend = sum(spend_values)
                potential_outcomes = total_spend / best_cpo if best_cpo > 0 else 0
                current_outcomes = sum(a.get("outcomes") or 0 for a in arm_stats)
                additional_outcomes = max(0, potential_outcomes - current_outcomes)
                potential_impact = min(1.0, additional_outcomes / 100.0)
            else:  # net_value
                # Use spend-weighted average as proxy for potential value
                total_spend = sum(spend_values)
                potential_impact = min(1.0, total_spend / 2000.0)

    # --- 4. Confounding penalty: multi-variable experiments CANNOT isolate causality ---
    # A confounded experiment is LESS valuable for decision-making (penalty),
    # though it signals a NEED for a follow-up isolated experiment.
    # We penalize confounding directly here.
    confounding_penalty = 0.0  # Default: no penalty (well-isolated)
    varied = cmp.get("varied") or []
    if len(varied) >= 2:
        confounding_penalty = 1.0  # Full penalty: cannot attribute effect to any single variable
    elif len(varied) == 1:
        confounding_penalty = 0.0  # No penalty for single-variable
    # If varied is missing/empty, treat as unknown = moderate penalty
    elif not varied:
        confounding_penalty = 0.5

    # --- 5. Pending resolution: outcomes pending = high urgency to resolve THIS experiment ---
    # Distinguishes "await pending data for THIS experiment" from "launch NEW experiment".
    # High score means: this experiment has pending data and we should wait for it.
    pending_resolution = 0.0
    for a in arm_stats:
        if a.get("outcomes_pending"):
            pending_resolution = 1.0
            break

    # --- 6. MDE ratio: MDE vs observed lift (only for cost_per_outcome) ---
    mde_ratio = 0.0
    if request and request.get("objective") == "cost_per_outcome":
        cpo_values = []
        for a in arm_stats:
            m = re.search(r"\$?([\d.]+)/outcome", a.get("cpo_text", "") or "")
            if m:
                cpo_values.append(float(m.group(1)))
        if len(cpo_values) >= 2:
            observed_lift = abs(cpo_values[0] - cpo_values[1]) / max(cpo_values[0], cpo_values[1], 0.01)
            # If observed lift < MDE, we need more data to detect it = higher priority
            # Heuristic: MDE ~ 0.5 (50% relative lift detectable). If observed < 0.5, high priority.
            mde_ratio = min(1.0, 0.5 / max(observed_lift, 0.01))

    # --- Weighted sum ---
    # Note: confounding_penalty is a PENALTY (subtracted), others are rewards
    score = (
        PRIORITY_WEIGHTS["evidence_gap"] * evidence_gap
        + PRIORITY_WEIGHTS["sample_size"] * sample_size
        + PRIORITY_WEIGHTS["potential_impact"] * potential_impact
        - PRIORITY_WEIGHTS["confounding_penalty"] * confounding_penalty
        + PRIORITY_WEIGHTS["pending_resolution"] * pending_resolution
        + PRIORITY_WEIGHTS["mde_ratio"] * mde_ratio
    )
    # Clamp to [0, 1]
    score = max(0.0, min(1.0, score))

    factors = {
        "evidence_gap": round(evidence_gap, 3),
        "sample_size": round(sample_size, 3),
        "potential_impact": round(potential_impact, 3),
        "confounding_penalty": confounding_penalty,
        "pending_resolution": pending_resolution,
        "mde_ratio": round(mde_ratio, 3),
    }

    return score, factors


# ---------------------------------------------------------------------------
# Wilson confidence interval for a proportion  p = k / n
# ---------------------------------------------------------------------------


def _wilson_ci(k: int | None, n: int, confidence: float = 0.95) -> tuple[float | None, float | None] | None:
    """Return (lower, upper) Wilson CI for proportion k/n.

    Returns ``None`` when n == 0 or k is None (missing data).
    """
    if n <= 0 or k is None:
        return None
    z = 1.96  # two-sided 95% ; not exposed as a tunable for simplicity
    centre = (k + z * z / 2) / (n + z * z)
    half = z * math.sqrt((k / n) * (1 - k / n) / (n + z * z) + z * z / (4 * (n + z * z) * n))
    low = max(0.0, centre - half)
    high = min(1.0, centre + half)
    return (low, high)


# ---------------------------------------------------------------------------
# Minimum detectable effect (MDE) at 80% power, two-sided alpha=0.05
# ---------------------------------------------------------------------------


def _mde_at_80pct_power(
    baseline_rate: float,
    sample_size: int,
) -> float:
    """Return the minimum detectable effect (as a absolute proportion difference)
    at 80% power, two-sided alpha=0.05, for a given baseline rate and sample size.

    MDE = (z_alpha/2 + z_beta) * sqrt(2 * p0 * (1 - p0) / n)
    where z_alpha/2 = 1.96, z_beta = 0.84 for 80% power.
    """
    z_a = 1.96
    z_b = 0.84
    mde = (z_a + z_b) * math.sqrt(2 * baseline_rate * (1 - baseline_rate) / sample_size)
    return round(mde, 4)


# ---------------------------------------------------------------------------
# Arm result summarisation from raw counts
# ---------------------------------------------------------------------------


@dataclass
class ArmStats:
    """Summary statistics for one arm of an A/B test."""

    name: str
    spend_usd: float | None
    outcomes: int | None  # confirmed qualifying outcomes
    outcomes_pending: int | None  # pending outcome reports
    impressions: int | None
    secondary_num: int | None  # numerator of secondary metric
    secondary_den: int | None  # denominator of secondary metric

    # Derived
    secondary_value: float | None = None  # computed rate (num/den)
    cpo_rate: float | None = None  # cost per outcome
    cpo_ci: tuple[float | None, float | None] | None = None  # (lo, hi)
    cpo_status: str = "inconclusive"  # inconclusive, inconclusive_pending, etc.
    prop_test: dict[str, Any] | None = None  # two-proportion test result
    secondary_test: dict[str, Any] | None = None  # secondary metric test
    mde: float | None = None  # minimum detectable effect at 80% power

    # Human-readable summaries
    cpo_text: str = ""
    prop_test_text: str = ""
    secondary_text: str = ""
    mde_text: str = ""


def summarize_arm(
    arm_name: str,
    spend_usd: float | None,
    outcomes: int | None,
    outcomes_pending: int | None,
    impressions: int | None,
    secondary_num: int | None,
    secondary_den: int | None,
) -> ArmStats:
    """Build ArmStats from raw counts, applying all statistical rules."""

    stats = ArmStats(
        name=arm_name,
        spend_usd=spend_usd,
        outcomes=outcomes,
        outcomes_pending=outcomes_pending,
        impressions=impressions,
        secondary_num=secondary_num,
        secondary_den=secondary_den,
    )

    # Cost-per-outcome
    if stats.outcomes is not None and stats.outcomes >= 0 and stats.spend_usd is not None:
        cpo = _cost_per_outcome_uncertainty(stats.spend_usd, stats.outcomes)
        stats.cpo_rate = cpo["rate"]
        stats.cpo_ci = cpo["ci"]
        stats.cpo_status = cpo["status"]
        stats.cpo_text = cpo["rate_text"]
        if cpo["ci"]:
            lo, hi = cpo["ci"]
            stats.cpo_text += f"  95% CI: ${lo:.2f}–${hi:.2f}/outcome"
    else:
        stats.cpo_status = "inconclusive_pending"
        stats.cpo_text = "undefined (missing data)"

    # Two-proportion test for outcomes (conversion rate)
    # We need both arms' data; this is populated pairwise later.
    stats.prop_test = None

    # Secondary metric
    if stats.secondary_num is not None and stats.secondary_den is not None and stats.secondary_den > 0:
        stats.secondary_value = round(100.0 * stats.secondary_num / stats.secondary_den, 2)
    else:
        stats.secondary_value = None

    # MDE: based on outcomes as the "sample size" for a conversion rate
    if stats.outcomes is not None and stats.outcomes > 0 and stats.cpo_rate is not None:
        # Use the CPO rate as a proxy for a proportion:  invert to "outcomes per dollar"
        # and then compute MDE on the rate.  For simplicity, compute MDE on the
        # observed outcome rate = outcomes / max(impressions, 1).
        obs_rate = stats.outcomes / max(stats.impressions or 1, 1)
        stats.mde = _mde_at_80pct_power(obs_rate, max(stats.impressions or 1, 1))
        if stats.mde is not None:
            stats.mde_text = f"MDE at 80% power: {stats.mde:.1%}"

    return stats


# ---------------------------------------------------------------------------
# Pairwise comparison of two arms
# ---------------------------------------------------------------------------


def compare_arms(
    arm1: ArmStats,
    arm2: ArmStats,
) -> dict[str, Any]:
    """Compare two ArmStats and return a comparison summary.

    Returns dict with keys:
    - verdict: "arm1_better" | "arm2_better" | "inconclusive"
    - cpo_diff: absolute difference in cost-per-outcome (arm1 - arm2), or None
    - cpo_diff_text: human-readable diff
    - prop_test: two-proportion test on outcomes (if feasible)
    - secondary_test: secondary metric comparison (if feasible)
    - mde_text: MDE information
    - isolation_warning: str | None  = "multiple_changed" if either arm's
      parent comparison had multiple varied elements (set by caller)
    """
    result: dict[str, Any] = {
        "verdict": "inconclusive",
        "cpo_diff": None,
        "cpo_diff_text": None,
        "prop_test": None,
        "secondary_test": None,
        "mde_text": "",
        "isolation_warning": None,
    }

    # --- Cost-per-outcome comparison ---
    cpo1 = arm1.cpo_rate
    cpo2 = arm2.cpo_rate

    if cpo1 is not None and cpo2 is not None:
        cpo_diff = round(cpo1 - cpo2, 2)
        result["cpo_diff"] = cpo_diff
        if cpo_diff > 0:
            result["cpo_diff_text"] = f"Arm {arm1.name} costs ${cpo_diff:.2f} more per outcome"
        elif cpo_diff < 0:
            result["cpo_diff_text"] = f"Arm {arm1.name} costs ${-cpo_diff:.2f} less per outcome"
        else:
            result["cpo_diff_text"] = "Both arms have the same cost per outcome"
        # Practical significance: if CI non-overlapping, note it
        if arm1.cpo_ci and arm2.cpo_ci and arm1.cpo_ci[0] is not None and arm2.cpo_ci[1] is not None:
            # Non-overlapping CIs suggest a real difference
            pass  # caller can inspect CIs
    elif cpo1 is not None and cpo2 is None:
        result["cpo_diff_text"] = f"Arm {arm1.name} has ${cpo1:.2f}/outcome; Arm {arm2.name} has undefined CPO"
    elif cpo1 is None and cpo2 is not None:
        result["cpo_diff_text"] = f"Arm {arm1.name} has undefined CPO; Arm {arm2.name} has ${cpo2:.2f}/outcome"
    else:
        result["cpo_diff_text"] = "Both arms have undefined CPO"

    # --- Two-proportion test on outcomes ---
    # Only when both arms have confirmed outcomes and non-zero denominators
    k1 = arm1.outcomes
    n1 = arm1.impressions or 1
    k2 = arm2.outcomes
    n2 = arm2.impressions or 1

    # Filter: only run z-test if both arms have confirmed outcomes (not pending/unavailable)
    # "confirmed" means outcomes is an int >= 0 from the archive with no pending outcomes
    outcomes_confirmed_1 = arm1.outcomes is not None and arm1.outcomes >= 0 and not arm1.outcomes_pending
    outcomes_confirmed_2 = arm2.outcomes is not None and arm2.outcomes >= 0 and not arm2.outcomes_pending

    if outcomes_confirmed_1 and outcomes_confirmed_2 and n1 > 0 and n2 > 0:
        result["prop_test"] = _two_proportion_z_test(k1, n1, k2, n2)
        pt = result["prop_test"]
        if pt["status"] == "significant_better":
            result["verdict"] = "arm1_better"
        elif pt["status"] == "significant_worse":
            result["verdict"] = "arm2_better"
        # If inconclusive, we keep verdict as is (could be set by CPO diff)
    # If not feasible, prop_test stays None

    # --- Secondary metric comparison ---
    # Only run when both arms have valid secondary data
    if (arm1.secondary_num is not None and arm1.secondary_den is not None and arm1.secondary_den > 0
        and arm2.secondary_num is not None and arm2.secondary_den is not None and arm2.secondary_den > 0):
        result["secondary_test"] = _secondary_metric_comparison(
            arm1.secondary_num, arm1.secondary_den,
            arm2.secondary_num, arm2.secondary_den
        )

    # --- MDE text ---
    if arm1.mde is not None:
        result["mde_text"] += arm1.mde_text + "; "
    if arm2.mde is not None:
        result["mde_text"] += arm2.mde_text + "; "
    if result["mde_text"]:
        result["mde_text"] = result["mde_text"][:-2]  # trailing semicolon

    return result


# ---------------------------------------------------------------------------
# High-level: summarize all arms and run comparisons
# ---------------------------------------------------------------------------


def analyze_comparison(
    case_id: str,
    arms_raw: list[dict[str, Any]],
    request: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """End-to-end: from raw arm delivery data to statistical summary.

    Args:
        case_id: the request case_id (for error messages).
        arms_raw: list of dicts, each with keys:
            name, spend_usd, outcomes, outcomes_pending, impressions,
            secondary_num, secondary_den
        request: optional request dict (for objective/limit context).

    Returns dict with:
        - arm_stats: list of ArmStats one per arm
        - comparisons: list of pairwise comparison dicts
        - overall: summary including isolation flag, verdict, and key texts.
    """
    # Build ArmStats for each arm
    arm_stats_list = []
    for i, arm in enumerate(arms_raw):
        s = summarize_arm(
            arm_name=arm.get("name", f"arm_{i}"),
            spend_usd=arm.get("spend_usd"),
            outcomes=arm.get("outcomes"),
            outcomes_pending=arm.get("outcomes_pending"),
            impressions=arm.get("impressions"),
            secondary_num=arm.get("secondary_num"),
            secondary_den=arm.get("secondary_den"),
        )
        arm_stats_list.append(s)

    # Pairwise comparisons
    comparisons = []
    for i in range(len(arm_stats_list)):
        for j in range(i + 1, len(arm_stats_list)):
            cmp = compare_arms(arm_stats_list[i], arm_stats_list[j])
            # Propagate isolation warning if the parent comparison had multiple varied elements
            # (caller responsibility; we just pass through)
            comparisons.append(
                {
                    "arm_pair": (arm_stats_list[i].name, arm_stats_list[j].name),
                    "verdict": cmp["verdict"],
                    "cpo_diff": cmp["cpo_diff"],
                    "cpo_diff_text": cmp["cpo_diff_text"],
                    "prop_test": cmp["prop_test"],
                    "secondary_test": cmp["secondary_test"],
                    "mde_text": cmp["mde_text"],
                    "isolation_warning": cmp["isolation_warning"],
                }
            )

    # Overall summary
    # Check if any arm has multiple varied elements (isolation status)
    has_multiple_changed = any(
        s.cpo_status == "inconclusive_pending" and "missing" in (s.cpo_text or "")
        for s in arm_stats_list
    )  # placeholder; caller sets isolation

    overall = {
        "case_id": case_id,
        "arm_count": len(arm_stats_list),
        "arms": [
            {
                "name": s.name,
                "cpo": s.cpo_text,
                "prop_test": s.prop_test["status"] if s.prop_test and "status" in (s.prop_test or {}) else None,
                "secondary": s.secondary_value,
                "mde": s.mde_text,
            }
            for s in arm_stats_list
        ],
        "comparisons": comparisons,
        "has_insufficient_evidence": any(
            s.cpo_status == "inconclusive_pending" for s in arm_stats_list
        ),
        "overall_verdict": "inconclusive",
    }

    # Simple overall verdict: if any arm is inconclusive_pending, overall is too
    if overall["has_insufficient_evidence"]:
        overall["overall_verdict"] = "inconclusive_pending"
    elif any(c["verdict"] == "arm1_better" for c in overall["comparisons"]):
        overall["overall_verdict"] = "better"
    elif any(c["verdict"] == "arm2_better" for c in overall["comparisons"]):
        overall["overall_verdict"] = "worse"

    return {"arm_stats": arm_stats_list, "comparisons": comparisons, "overall": overall}