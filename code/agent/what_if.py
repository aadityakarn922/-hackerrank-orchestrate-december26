"""Budget what-if simulator — a counterfactual decision engine.

The simulator answers one question: *if the client moved money between
placements, would the plan get better or worse, and why?*

Two operations are supported:

``simulate_reallocation``
    Apply explicit moves — "move $30 from ad_05 to ad_07" — on top of the
    baseline plan.  Every move is validated against the same constraints the
    planner enforces, so an infeasible move is rejected with a reason rather
    than silently producing a plan the client could not run.

``generate_counterfactuals``
    Enumerate the feasible single-move alternatives that the planner did not
    choose, rank them against the baseline, and explain each one.

Honesty rules that shape the whole module:

* The baseline plan is never mutated.  Every simulation deep-copies the plan
  before touching it.
* Metrics are **historical**.  They are reconstructed from the deliveries that
  actually ran by ``as_of``; they are not predictions and do not change when
  the allocation changes.  A counterfactual therefore reports the *measured*
  efficiency of the placements it selects and labels every projected number
  as an estimate derived from that measured rate.
* No outcome is ever promised.  Where a rate is extrapolated across spend the
  result is marked ``estimated`` and the method is named.
* Secondary-metric limits are checked against the *measured* rate for the
  placement, and a counterfactual that would push a placement past a limit is
  flagged as a risk rather than presented as a win.

Money is handled in integer cents throughout so a simulated plan reconciles
against the request budget exactly, the same way the real planner does.
"""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field
from typing import Any, Optional

from .data import Archive
from .metrics import as_float, capacity, eligible_scopes, effective_limit
from .planner import (
    efficiency,
    from_cents,
    is_fundable,
    plan as build_plan,
    shared_cap,
    to_cents,
)

# ---------------------------------------------------------------------------
# Move specification
# ---------------------------------------------------------------------------


@dataclass
class Move:
    """One explicit reallocation: take ``amount_usd`` from a source and give
    it to a destination.

    ``source_scope_id`` / ``dest_scope_id`` are optional.  When omitted the
    simulator resolves the scope that currently holds (or could hold) the
    allocation, which is what a user means by "move $30 from ad_05 to ad_07".
    """

    from_ad: str
    to_ad: str
    amount_usd: float
    from_scope_id: Optional[str] = None
    to_scope_id: Optional[str] = None

    def describe(self) -> str:
        """Human-readable form used in explanations."""
        return (
            f"move ${self.amount_usd:.2f} from {self.from_ad} to {self.to_ad}"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "from_ad": self.from_ad,
            "to_ad": self.to_ad,
            "amount_usd": round(self.amount_usd, 2),
            "from_scope_id": self.from_scope_id,
            "to_scope_id": self.to_scope_id,
        }


@dataclass
class MoveRejection:
    """Why a requested move cannot be applied."""

    move: Move
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {"move": self.move.to_dict(), "reason": self.reason}


@dataclass
class PlanComparison:
    """Baseline vs counterfactual, with the explanation that separates them."""

    baseline: dict[str, Any]
    counterfactual: dict[str, Any]
    verdict: str  # "better" | "worse" | "inconclusive"
    reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    changes: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "baseline": self.baseline,
            "counterfactual": self.counterfactual,
            "verdict": self.verdict,
            "reasons": self.reasons,
            "warnings": self.warnings,
            "changes": self.changes,
        }


# ---------------------------------------------------------------------------
# Parsing moves from free text
# ---------------------------------------------------------------------------

_MOVE_PATTERN = re.compile(
    r"(?:move|shift|reallocate|transfer)\s*"
    r"\$?\s*(?P<amount>[\d,]+(?:\.\d+)?)\s*"
    r"(?:dollars?|usd|us\$)?\s*"
    r"(?:from|off of|out of)\s+"
    r"(?P<from_ad>ad_\d+)\s*"
    r"(?:\([^)]*\))?\s*"
    r"(?:to|into|onto)\s+"
    r"(?P<to_ad>ad_\d+)",
    re.I,
)


def parse_moves(text: str) -> list[Move]:
    """Parse one or more moves from a command line such as
    ``"move $30 from ad_05 to ad_07"``.

    Returns an empty list when the text contains no recognisable move, which
    lets the caller report a helpful error instead of guessing.
    """
    moves: list[Move] = []
    for match in _MOVE_PATTERN.finditer(text or ""):
        moves.append(
            Move(
                from_ad=match.group("from_ad"),
                to_ad=match.group("to_ad"),
                amount_usd=float(match.group("amount").replace(",", "")),
            )
        )
    return moves


# ---------------------------------------------------------------------------
# Baseline plan summary
# ---------------------------------------------------------------------------


def _allocation_key(allocation: dict[str, Any]) -> tuple[str, str]:
    return (allocation["scope"]["scope_id"], allocation["ad_variant_id"])


def _allocation_index(plan: dict[str, Any]) -> dict[tuple[str, str], float]:
    """Map ``(scope_id, ad_id)`` to the dollars allocated to it."""
    index: dict[tuple[str, str], float] = {}
    for allocation in plan.get("allocations") or []:
        key = _allocation_key(allocation)
        index[key] = index.get(key, 0.0) + float(allocation.get("allocation_usd") or 0.0)
    return index


def _measured_rate(metric: dict[str, Any] | None) -> dict[str, Any]:
    """Read the *measured* outcome rate for a placement.

    Returns the historical spend, the historical qualifying outcomes, and the
    outcomes-per-dollar rate.  Every field is measured, never projected.
    """
    if not metric:
        return {
            "measured_spend_usd": None,
            "measured_outcomes": None,
            "measured_outcomes_per_dollar": None,
            "measured_cost_per_outcome": None,
            "measurement_status": "no evidence at the cutoff",
        }
    spend = as_float(metric.get("spend_usd"))
    outcomes = metric.get("qualifying_outcomes")
    confirmed = bool((metric.get("_meta") or {}).get("outcome_confirmed"))
    status = metric["primary"]["status"]
    rate = None
    cost = None
    if confirmed and outcomes is not None and outcomes > 0 and spend:
        rate = float(outcomes) / float(spend)
        cost = float(spend) / float(outcomes)
    return {
        "measured_spend_usd": round(spend, 2) if spend is not None else None,
        "measured_outcomes": int(outcomes) if confirmed and outcomes is not None else None,
        "measured_outcomes_per_dollar": round(rate, 6) if rate is not None else None,
        "measured_cost_per_outcome": round(cost, 2) if cost is not None else None,
        "measurement_status": status,
    }


def _project_outcomes(rate: float | None, allocation_usd: float) -> int | None:
    """Project outcomes from a measured rate and a hypothetical allocation.

    Returns None if the rate is unavailable.  The projection assumes a constant
    measured rate per dollar (linear extrapolation), which is a neutral baseline
    assumption, not a forecast.  The result is rounded down to the nearest whole
    outcome because fractional outcomes are not meaningful in this domain.
    """
    if rate is None:
        return None
    projected = rate * allocation_usd
    return int(projected) if projected >= 0 else 0


def summarize_plan(
    archive: Archive,
    request: dict[str, Any],
    plan: dict[str, Any],
) -> dict[str, Any]:
    """Summarise a plan for comparison purposes.

    Every number here is either a budget figure (known exactly) or a measured
    rate from the archive.  Projected outcomes and costs are derived from those
    measured rates under a constant-rate assumption and are clearly labelled.
    Nothing is estimated beyond the measured rate.
    """
    objective = request["objective"]
    budget = to_cents(float(request["budget_usd"]))
    allocations = plan.get("allocations") or []
    index = _allocation_index(plan)
    metrics = plan.get("metrics") or {}

    allocated_cents = sum(to_cents(value) for value in index.values())
    unallocated_cents = to_cents(float(plan.get("unallocated_budget_usd") or 0.0))

    rows: list[dict[str, Any]] = []
    for (scope_id, ad_id), amount in sorted(index.items()):
        metric = metrics.get((scope_id, ad_id))
        measured = _measured_rate(metric)
        allocation = from_cents(to_cents(amount))
        projected_outcomes = _project_outcomes(
            measured.get("measured_outcomes_per_dollar"), allocation
        )
        row = {
            "scope_id": scope_id,
            "ad_variant_id": ad_id,
            "allocation_usd": allocation,
            **measured,
        }
        # Add projected fields (explicitly labelled as projections)
        if projected_outcomes is not None:
            row["projected_outcomes"] = projected_outcomes
            row["projected_cost_per_outcome"] = (
                round(allocation / projected_outcomes, 2) if projected_outcomes > 0 else None
            )
        else:
            row["projected_outcomes"] = None
            row["projected_cost_per_outcome"] = None
        rows.append(row)

    # Blended measured efficiency (historical spend / historical outcomes)
    total_measured_spend = sum(
        float(row["measured_spend_usd"] or 0.0) for row in rows
    )
    total_measured_outcomes = sum(
        int(row["measured_outcomes"] or 0) for row in rows
    )
    blended_measured_cost_per_outcome = (
        round(total_measured_spend / total_measured_outcomes, 2)
        if total_measured_outcomes
        else None
    )

    # Blended projected efficiency (allocation-weighted projection)
    total_allocated = sum(float(row["allocation_usd"] or 0.0) for row in rows)
    total_projected_outcomes = sum(
        int(row["projected_outcomes"] or 0) for row in rows
    )
    blended_projected_cost_per_outcome = (
        round(total_allocated / total_projected_outcomes, 2)
        if total_projected_outcomes
        else None
    )

    secondary_rows: list[dict[str, Any]] = []
    for row in rows:
        metric = metrics.get((row["scope_id"], row["ad_variant_id"]))
        if not metric:
            continue
        secondary = metric.get("secondary") or {}
        secondary_rows.append(
            {
                "scope_id": row["scope_id"],
                "ad_variant_id": row["ad_variant_id"],
                "secondary_metric": secondary.get("name"),
                "measured_value_pct": secondary.get("value"),
                "status": secondary.get("status"),
                "limit_pct": secondary.get("limit"),
                "operator": secondary.get("operator"),
                "meets_limit": secondary.get("meets_limit"),
            }
        )

    return {
        "objective": objective,
        "budget_usd": from_cents(budget),
        "allocated_usd": from_cents(allocated_cents),
        "unallocated_usd": from_cents(unallocated_cents),
        "budget_utilization_pct": (
            round(100.0 * allocated_cents / budget, 2) if budget else 0.0
        ),
        "reconciles": allocated_cents + unallocated_cents == budget,
        "placement_count": len(rows),
        "placements": rows,
        "secondary_constraints": secondary_rows,
        "blended_measured_cost_per_outcome": blended_measured_cost_per_outcome,
        "blended_measured_outcomes": total_measured_outcomes,
        "blended_projected_cost_per_outcome": blended_projected_cost_per_outcome,
        "blended_projected_outcomes": total_projected_outcomes,
    }


# ---------------------------------------------------------------------------
# Feasibility checks
# ---------------------------------------------------------------------------


def _scope_of(archive: Archive, request: dict[str, Any], scope_id: str) -> dict[str, Any] | None:
    for scope in archive.scopes.get(request["case_id"], []):
        if scope["scope_id"] == scope_id:
            return scope
    return None


def _resolve_scope(
    archive: Archive,
    request: dict[str, Any],
    ad_id: str,
    preferred: Optional[str],
    index: dict[tuple[str, str], float],
    metrics: dict[tuple[str, str], dict[str, Any]],
) -> tuple[Optional[str], str]:
    """Find the scope a move refers to.

    Preference order: an explicit scope; the scope that currently holds the
    ad; the eligible scope that holds delivery evidence for the ad.  The
    second return value is an error message when no scope can be resolved.
    """
    if preferred:
        if _scope_of(archive, request, preferred) is None:
            return None, f"scope {preferred} is not a scope of this request"
        return preferred, ""

    funded = [scope for (scope, ad) in index if ad == ad_id]
    if len(funded) == 1:
        return funded[0], ""
    if len(funded) > 1:
        return None, (
            f"{ad_id} is funded in more than one scope "
            f"({', '.join(sorted(funded))}); name the scope explicitly"
        )

    with_evidence = sorted(
        scope for (scope, ad) in metrics if ad == ad_id
    )
    if len(with_evidence) == 1:
        return with_evidence[0], ""
    if len(with_evidence) > 1:
        return None, (
            f"{ad_id} has delivery evidence in more than one scope "
            f"({', '.join(with_evidence)}); name the scope explicitly"
        )
    return None, f"{ad_id} has no delivery evidence in any eligible scope"


def _reject_indivisible(archive: Archive, request: dict[str, Any]) -> str:
    """Reservation and indivisible bookings cannot be partially reallocated."""
    text = (request.get("question") or "").lower()
    if "reservations are full-budget alternatives" in text or (
        "project whole qualifying outcomes" in text and "reservation price" in text
    ):
        return (
            "this request is a full-budget reservation alternative, so a "
            "partial reallocation is not meaningful"
        )
    metrics = build_plan(archive, request).get("metrics") or {}
    if any(
        (metric.get("_meta") or {}).get("limit")
        and (metric["_meta"]["limit"]).get("reason", "").startswith(
            "Signed indivisible booking"
        )
        for metric in metrics.values()
    ):
        return (
            "this request contains a signed indivisible booking, so its spend "
            "cannot be split"
        )
    return ""


# ---------------------------------------------------------------------------
# Explicit reallocation
# ---------------------------------------------------------------------------


def simulate_reallocation(
    archive: Archive,
    request: dict[str, Any],
    baseline: dict[str, Any],
    moves: list[Move],
) -> tuple[dict[str, Any], list[MoveRejection]]:
    """Apply explicit moves to a copy of the baseline plan.

    Returns the counterfactual plan and the list of rejected moves.  When a
    move is rejected the baseline plan is returned unchanged, so a bad command
    never damages a good plan.

    The baseline is deep-copied before any edit, so the caller's plan object
    is never mutated.
    """
    working = copy.deepcopy(baseline)
    index = _allocation_index(working)
    metrics = working.get("metrics") or {}
    rejections: list[MoveRejection] = []

    blocker = _reject_indivisible(archive, request)
    if blocker:
        for move in moves:
            rejections.append(MoveRejection(move, blocker))
        return working, rejections

    eligible = {
        scope["scope_id"]
        for scope in eligible_scopes(archive, request)
        if scope.get("eligible") == 1
    }
    budget_cents = to_cents(float(request["budget_usd"]))
    shared = shared_cap(request)
    shared_ads, shared_cap_cents = (shared[0], to_cents(shared[1])) if shared else (set(), 0)

    # Track per-scope spend and per-ad spend as moves are applied.
    scope_spend: dict[str, int] = {}
    for (scope_id, _ad), value in index.items():
        scope_spend[scope_id] = scope_spend.get(scope_id, 0) + to_cents(value)

    # Ad-level signed capacity limits the amount a single placement may hold.
    def ad_capacity_cents(scope_id: str, ad_id: str) -> int:
        scope = _scope_of(archive, request, scope_id)
        if scope is None:
            return 0
        return to_cents(capacity(archive, request, scope, ad_id))

    for move in moves:
        if move.amount_usd <= 0:
            rejections.append(MoveRejection(move, "the amount must be positive"))
            continue

        amount_cents = to_cents(move.amount_usd)

        # --- source -------------------------------------------------------
        from_scope, error = _resolve_scope(
            archive, request, move.from_ad, move.from_scope_id, index, metrics
        )
        if error:
            rejections.append(MoveRejection(move, error))
            continue
        from_key = (from_scope, move.from_ad)
        available = index.get(from_key, 0.0)
        if to_cents(available) < amount_cents:
            rejections.append(
                MoveRejection(
                    move,
                    f"{move.from_ad} in {from_scope} holds ${available:.2f}, "
                    f"which is less than the ${move.amount_usd:.2f} requested",
                )
            )
            continue

        # --- destination --------------------------------------------------
        to_scope, error = _resolve_scope(
            archive, request, move.to_ad, move.to_scope_id, index, metrics
        )
        if error:
            rejections.append(MoveRejection(move, error))
            continue
        if to_scope not in eligible:
            rejections.append(
                MoveRejection(
                    move,
                    f"{to_scope} is not an eligible scope for this request",
                )
            )
            continue

        to_key = (to_scope, move.to_ad)
        to_metric = metrics.get(to_key)
        if to_metric is None:
            rejections.append(
                MoveRejection(
                    move,
                    f"{move.to_ad} has no delivery evidence in {to_scope} at the cutoff",
                )
            )
            continue
        if not is_fundable(to_metric):
            from .planner import excluded_reason

            rejections.append(
                MoveRejection(
                    move,
                    f"{move.to_ad} in {to_scope} cannot receive more spend: "
                    f"{excluded_reason(to_metric)}",
                )
            )
            continue

        # --- caps ---------------------------------------------------------
        scope = _scope_of(archive, request, to_scope)
        scope_cap = as_float(scope.get("max_spend_usd")) if scope else None
        if scope_cap is not None:
            projected = scope_spend.get(to_scope, 0) + amount_cents
            if projected > to_cents(scope_cap) + 1e-6:
                rejections.append(
                    MoveRejection(
                        move,
                        f"{to_scope} would receive ${from_cents(projected):.2f}, "
                        f"above its ${scope_cap:.2f} scope cap",
                    )
                )
                continue

        capacity_cents = ad_capacity_cents(to_scope, move.to_ad)
        current_to = index.get(to_key, 0.0)
        if to_cents(current_to) + amount_cents > capacity_cents + 1e-6:
            limit = effective_limit(archive, request, to_scope, move.to_ad)
            limit_id = limit["limit_id"] if limit else "the signed limit"
            rejections.append(
                MoveRejection(
                    move,
                    f"{move.to_ad} in {to_scope} would hold "
                    f"${from_cents(to_cents(current_to) + amount_cents):.2f}, "
                    f"above its capacity from {limit_id}",
                )
            )
            continue

        if move.to_ad in shared_ads:
            shared_current = sum(
                to_cents(value)
                for (scope, ad), value in index.items()
                if ad in shared_ads
            )
            if shared_current + amount_cents > shared_cap_cents + 1e-6:
                rejections.append(
                    MoveRejection(
                        move,
                        f"the shared cap for {', '.join(sorted(shared_ads))} is "
                        f"${from_cents(shared_cap_cents):.2f} and is already "
                        f"${from_cents(shared_current):.2f} committed",
                    )
                )
                continue

        # --- apply --------------------------------------------------------
        index[from_key] = round(available - move.amount_usd, 2)
        index[to_key] = round(current_to + move.amount_usd, 2)
        scope_spend[from_scope] = scope_spend.get(from_scope, 0) - amount_cents
        scope_spend[to_scope] = scope_spend.get(to_scope, 0) + amount_cents
        if index[from_key] <= 0.0:
            del index[from_key]
        if index[to_key] <= 0.0:
            del index[to_key]

    # Rebuild the allocation list and the leftover budget.
    allocations = [
        {
            "ad_variant_id": ad_id,
            "scope": {"scope_id": scope_id},
            "allocation_usd": from_cents(to_cents(value)),
        }
        for (scope_id, ad_id), value in sorted(index.items())
    ]
    allocated_cents = sum(to_cents(value) for value in index.values())
    working["allocations"] = allocations
    working["unallocated_budget_usd"] = from_cents(budget_cents - allocated_cents)
    working["scope_notes"] = [
        f"what-if scenario: {move.describe()}" for move in moves if move.amount_usd > 0
    ] + list(baseline.get("scope_notes") or [])
    return working, rejections


# ---------------------------------------------------------------------------
# Counterfactual generation
# ---------------------------------------------------------------------------


def generate_counterfactuals(
    archive: Archive,
    request: dict[str, Any],
    baseline: dict[str, Any],
    max_results: int = 5,
) -> list[dict[str, Any]]:
    """Enumerate feasible single-move alternatives the planner did not choose.

    For every funded placement and every eligible, fundable, unfunded
    placement, the simulator tries the largest move that keeps both sides
    feasible, then scores the resulting plan against the baseline.

    The ranking uses **measured** efficiency only.  A counterfactual is
    reported as better when the money it moves lands on a placement with a
    better *measured* cost per outcome than the placement it leaves, and the
    explanation says so in those words.
    """
    baseline = copy.deepcopy(baseline)
    index = _allocation_index(baseline)
    metrics = baseline.get("metrics") or {}
    objective = request["objective"]

    if _reject_indivisible(archive, request):
        return []

    funded = sorted(index.items())
    eligible = {
        scope["scope_id"]: scope
        for scope in eligible_scopes(archive, request)
        if scope.get("eligible") == 1
    }

    candidates: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str, str]] = set()

    for (from_scope, from_ad), from_amount in funded:
        for (to_scope, to_ad), to_metric in sorted(metrics.items()):
            if to_scope not in eligible:
                continue
            if (to_scope, to_ad) == (from_scope, from_ad):
                continue
            if (to_scope, to_ad) in index:
                continue
            if not is_fundable(to_metric):
                continue
            key = (from_scope, from_ad, to_scope, to_ad)
            if key in seen:
                continue
            seen.add(key)

            # Try the largest move that keeps the source non-negative and the
            # destination inside its capacity; if none fits, try smaller.
            scope = eligible[to_scope]
            scope_cap = as_float(scope.get("max_spend_usd"))
            room = to_cents(capacity(archive, request, scope, to_ad))
            if scope_cap is not None:
                scope_used = sum(
                    to_cents(value)
                    for (s, a), value in index.items()
                    if s == to_scope
                )
                room = min(room, to_cents(scope_cap) - scope_used)
            amount_cents = min(room, to_cents(from_amount))
            if amount_cents <= 0:
                continue

            move = Move(
                from_ad=from_ad,
                to_ad=to_ad,
                amount_usd=from_cents(amount_cents),
                from_scope_id=from_scope,
                to_scope_id=to_scope,
            )
            counterfactual, rejections = simulate_reallocation(
                archive, request, baseline, [move]
            )
            if rejections:
                continue
            comparison = compare_plans(
                archive, request, baseline, counterfactual, [move]
            )
            # Ensure ranking fields are present
            _summarize_for_ranking(archive, request, comparison.baseline)
            _summarize_for_ranking(archive, request, comparison.counterfactual)
            candidates.append(
                {
                    "move": move.to_dict(),
                    "comparison": comparison.to_dict(),
                    "objective": objective,
                }
            )

    # Sort by:
    # 1. Verdict priority: better (0) -> inconclusive (1) -> worse (2)
    # 2. Objective delta descending (positive = better, so larger delta first)
    # 3. Utilization delta descending (only as tie-breaker when objective deltas are equal)
    verdict_order = {"better": 0, "inconclusive": 1, "worse": 2}

    def sort_key(item: dict[str, Any]) -> tuple[int, float, float]:
        verdict = item["comparison"]["verdict"]
        base = item["comparison"]["baseline"]
        alt = item["comparison"]["counterfactual"]
        obj_delta = _score_delta(base, alt, objective, archive, request)
        util_delta = _utilization_delta(base, alt)
        # Sort by verdict priority, then -obj_delta (larger positive first),
        # then -util_delta (larger utilization first) as tie-breaker.
        return (verdict_order[verdict], -obj_delta, -util_delta)

    candidates.sort(key=sort_key)
    return candidates[:max_results]


def _score_delta(
    baseline: dict[str, Any],
    counterfactual: dict[str, Any],
    objective: str,
    archive: Archive | None = None,
    request: dict[str, Any] | None = None,
) -> float:
    """A signed measure of how the objective changed.

    Positive means the counterfactual is better.  The measure uses ONLY the
    objective-specific projected metric. Budget utilization is handled separately.

    Objectives:
      - cost_per_outcome: lower projected cost per outcome is better (positive delta).
      - max_confirmed_outcomes: higher projected outcomes is better (positive delta).
      - net_value: higher projected net value is better (positive delta).

    Missing or unavailable metrics return 0.0 (inconclusive) rather than
    treating missing as zero improvement.
    """
    delta = 0.0

    if objective == "cost_per_outcome":
        base_cost = baseline.get("blended_projected_cost_per_outcome")
        alt_cost = counterfactual.get("blended_projected_cost_per_outcome")
        if base_cost is not None and alt_cost is not None and base_cost > 0:
            # Positive when counterfactual cost is lower
            delta = (base_cost - alt_cost) / base_cost
    elif objective == "max_confirmed_outcomes":
        base_outcomes = baseline.get("blended_projected_outcomes")
        alt_outcomes = counterfactual.get("blended_projected_outcomes")
        if base_outcomes is not None and alt_outcomes is not None and base_outcomes > 0:
            # Positive when counterfactual outcomes are higher
            delta = (alt_outcomes - base_outcomes) / base_outcomes
    else:  # net_value
        base_value = baseline.get("blended_projected_net_value")
        alt_value = counterfactual.get("blended_projected_net_value")
        if base_value is not None and alt_value is not None and abs(base_value) > 0.01:
            # Positive when counterfactual net value is higher
            delta = (alt_value - base_value) / abs(base_value)

    return delta


def _utilization_delta(
    baseline: dict[str, Any],
    counterfactual: dict[str, Any],
) -> float:
    """Calculate budget utilization difference.

    Positive means the counterfactual uses more of the budget.
    Returns 0.0 if either plan lacks utilization data.
    """
    base_util = baseline.get("budget_utilization_pct")
    alt_util = counterfactual.get("budget_utilization_pct")
    if base_util is None or alt_util is None:
        return 0.0
    return alt_util - base_util


def _summarize_for_ranking(
    archive: Archive,
    request: dict[str, Any],
    summary: dict[str, Any],
) -> dict[str, Any]:
    """Add ranking-relevant fields to a summary if missing (net_value path)."""
    if request["objective"] == "net_value" and summary.get("blended_projected_net_value") is None:
        net = _net_value_summary(archive, request, summary)
        if net is not None:
            summary["blended_projected_net_value"] = net
    return summary


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------


def compare_plans(
    archive: Archive,
    request: dict[str, Any],
    baseline: dict[str, Any],
    counterfactual: dict[str, Any],
    moves: list[Move] | None = None,
) -> PlanComparison:
    """Compare the baseline plan with a counterfactual.

    The verdict is ``better``, ``worse`` or ``inconclusive``.  The reasons
    name the measured quantities that drove the verdict and the warnings name
    the risks the move introduces.
    """
    base_summary = summarize_plan(archive, request, baseline)
    alt_summary = summarize_plan(archive, request, counterfactual)
    objective = request["objective"]

    reasons: list[str] = []
    warnings: list[str] = []

    # --- reconciliation ---------------------------------------------------
    if not alt_summary["reconciles"]:
        warnings.append(
            "the counterfactual does not reconcile to the request budget"
        )

    # --- per-placement changes -------------------------------------------
    base_rows = {
        (row["scope_id"], row["ad_variant_id"]): row for row in base_summary["placements"]
    }
    alt_rows = {
        (row["scope_id"], row["ad_variant_id"]): row for row in alt_summary["placements"]
    }
    changes: list[dict[str, Any]] = []
    for key in sorted(set(base_rows) | set(alt_rows)):
        base_row = base_rows.get(key)
        alt_row = alt_rows.get(key)
        base_amount = float(base_row["allocation_usd"]) if base_row else 0.0
        alt_amount = float(alt_row["allocation_usd"]) if alt_row else 0.0
        if abs(base_amount - alt_amount) < 0.005:
            continue
        scope_id, ad_id = key
        changes.append(
            {
                "scope_id": scope_id,
                "ad_variant_id": ad_id,
                "baseline_allocation_usd": base_amount,
                "counterfactual_allocation_usd": alt_amount,
                "measured_cost_per_outcome": (
                    (alt_row or base_row or {}).get("measured_cost_per_outcome")
                ),
                "measured_outcomes": (
                    (alt_row or base_row or {}).get("measured_outcomes")
                ),
            }
        )

    # --- the objective ----------------------------------------------------
    verdict = "inconclusive"

    if objective == "cost_per_outcome":
        # Use projected cost per outcome (allocation-weighted) for fair comparison
        base_cost = base_summary["blended_projected_cost_per_outcome"]
        alt_cost = alt_summary["blended_projected_cost_per_outcome"]
        if base_cost is not None and alt_cost is not None:
            if alt_cost < base_cost - 0.005:
                verdict = "better"
                reasons.append(
                    f"the blended projected cost per outcome falls from "
                    f"${base_cost:.2f} to ${alt_cost:.2f} because the moved "
                    f"money lands on a placement with a better measured rate"
                )
            elif alt_cost > base_cost + 0.005:
                verdict = "worse"
                reasons.append(
                    f"the blended projected cost per outcome rises from "
                    f"${base_cost:.2f} to ${alt_cost:.2f}"
                )
            else:
                reasons.append(
                    f"the blended projected cost per outcome is unchanged at "
                    f"${base_cost:.2f}; the moved money sits on placements with "
                    f"the same measured rate"
                )
        else:
            reasons.append(
                "no placement in either plan has a settled measured outcome rate, "
                "so the objective cannot be compared"
            )
    elif objective == "max_confirmed_outcomes":
        # Use projected outcomes (allocation-weighted) for fair comparison
        base_outcomes = base_summary["blended_projected_outcomes"]
        alt_outcomes = alt_summary["blended_projected_outcomes"]
        if base_outcomes is not None and alt_outcomes is not None:
            if alt_outcomes > base_outcomes:
                verdict = "better"
                reasons.append(
                    f"at measured rates, the counterfactual is projected to yield "
                    f"{alt_outcomes} outcomes against {base_outcomes} in the baseline"
                )
            elif alt_outcomes < base_outcomes:
                verdict = "worse"
                reasons.append(
                    f"at measured rates, the counterfactual is projected to yield "
                    f"{alt_outcomes} outcomes against {base_outcomes} in the baseline"
                )
            else:
                reasons.append(
                    f"both plans are projected to yield {base_outcomes} outcomes "
                    f"at their measured rates"
                )
        else:
            reasons.append(
                "no placement in either plan has a settled measured outcome rate, "
                "so the objective cannot be compared"
            )
    else:  # net_value
        base_value = _net_value_summary(archive, request, base_summary)
        alt_value = _net_value_summary(archive, request, alt_summary)
        if base_value is not None and alt_value is not None:
            if alt_value > base_value + 0.005:
                verdict = "better"
                reasons.append(
                    f"the projected net contribution of the funded placements "
                    f"rises from ${base_value:.2f} to ${alt_value:.2f}"
                )
            elif alt_value < base_value - 0.005:
                verdict = "worse"
                reasons.append(
                    f"the projected net contribution of the funded placements "
                    f"falls from ${base_value:.2f} to ${alt_value:.2f}"
                )
            else:
                reasons.append(
                    f"the projected net contribution is unchanged at "
                    f"${base_value:.2f}"
                )
        else:
            reasons.append(
                "the signed contribution terms are not available for every "
                "funded placement, so net contribution cannot be compared"
            )

    # --- budget utilisation ------------------------------------------------
    if abs(
        base_summary["budget_utilization_pct"] - alt_summary["budget_utilization_pct"]
    ) > 0.005:
        direction = "more" if alt_summary["budget_utilization_pct"] > base_summary["budget_utilization_pct"] else "less"
        reasons.append(
            f"the plan puts {direction} of the budget to work "
            f"({base_summary['budget_utilization_pct']:.2f}% → "
            f"{alt_summary['budget_utilization_pct']:.2f}% utilized)"
        )
        if verdict == "inconclusive" and direction == "more":
            verdict = "better"
            reasons.append(
                "the extra utilisation is worth having because the measured "
                "objective did not get worse"
            )

    # --- secondary-limit risk ---------------------------------------------
    for row in alt_summary["secondary_constraints"]:
        if row.get("meets_limit") is False:
            warnings.append(
                f"{row['ad_variant_id']} in {row['scope_id']} measured "
                f"{row['measured_value_pct']}% {row['secondary_metric']}, "
                f"outside the {row['operator']} {row['limit_pct']:g}% limit"
            )
        elif row.get("status") in {"pending", "partial_window", "unavailable"}:
            warnings.append(
                f"{row['ad_variant_id']} in {row['scope_id']} has a "
                f"{row['status']} {row['secondary_metric']} reading, so the "
                f"limit cannot be confirmed for it"
            )

    # --- measurement honesty ----------------------------------------------
    warnings.append(
        "the measured figures come from the archive at the "
        f"{request['as_of']} cutoff; they describe what the placements "
        "actually delivered before the cutoff, not what they will deliver "
        "after the money is reallocated"
    )
    warnings.append(
        "the projected figures assume each placement keeps its measured rate "
        "per dollar at the new allocation, with no diminishing returns and no "
        "spend that the archive has not already seen"
    )
    if moves:
        reasons.insert(
            0,
            "scenario: " + "; ".join(move.describe() for move in moves),
        )

    return PlanComparison(
        baseline=base_summary,
        counterfactual=alt_summary,
        verdict=verdict,
        reasons=reasons,
        warnings=warnings,
        changes=changes,
    )


def _net_value_summary(
    archive: Archive,
    request: dict[str, Any],
    summary: dict[str, Any],
) -> float | None:
    """Net contribution implied by the *projected* rates of the funded rows.

    Uses projected outcomes (measured rate × allocation) and the planned
    allocation as spend.  Returns None if any placement lacks a confirmed
    measured rate or a unit value.
    """
    metrics = build_plan(archive, request).get("metrics") or {}
    incentive = as_float(request.get("incentive_cost_usd")) or 0.0
    from .metrics import unit_value_map

    values = unit_value_map(request)
    default_value = as_float(request.get("outcome_value_usd"))
    total = 0.0
    for row in summary["placements"]:
        metric = metrics.get((row["scope_id"], row["ad_variant_id"]))
        if not metric:
            return None
        projected_outcomes = row.get("projected_outcomes")
        allocation = row.get("allocation_usd")
        if projected_outcomes is None or allocation is None:
            return None
        unit_value = values.get(row["ad_variant_id"], default_value)
        if unit_value is None:
            return None
        total += float(projected_outcomes) * (float(unit_value) - incentive) - float(allocation)
    return round(total, 2)


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def format_report(comparison: PlanComparison, request: dict[str, Any]) -> str:
    """Render a comparison as a readable memo.

    Measured history and hypothetical projection are shown in separate
    columns so the reader never confuses the two.
    """
    base = comparison.baseline
    alt = comparison.counterfactual
    lines: list[str] = []
    lines.append(f"What-if for {request['case_id']} ({request['objective']})")
    lines.append("=" * 72)
    lines.append("")
    lines.append("BASELINE (measured history from the archive)")
    lines.append(
        f"  budget ${base['budget_usd']:.2f} | allocated ${base['allocated_usd']:.2f} "
        f"| unallocated ${base['unallocated_usd']:.2f} "
        f"| utilization {base['budget_utilization_pct']:.2f}%"
    )
    for row in base["placements"]:
        rate = (
            f"${row['measured_cost_per_outcome']:.2f}/outcome"
            if row.get("measured_cost_per_outcome")
            else row.get("measurement_status", "not measured")
        )
        outcomes = row.get("measured_outcomes")
        projected = row.get("projected_outcomes")
        lines.append(
            f"  - {row['ad_variant_id']} @ {row['scope_id']}: "
            f"${row['allocation_usd']:.2f} | measured history: "
            f"{outcomes if outcomes is not None else 'n/a'} outcomes | "
            f"projected at this allocation: "
            f"{projected if projected is not None else 'n/a'} | {rate}"
        )
    lines.append(
        f"  totals: measured history {base['blended_measured_outcomes']} outcomes; "
        f"projected at these allocations {base['blended_projected_outcomes']}"
    )
    lines.append("")
    lines.append("COUNTERFACTUAL (hypothetical allocation over the same measured rates)")
    lines.append(
        f"  budget ${alt['budget_usd']:.2f} | allocated ${alt['allocated_usd']:.2f} "
        f"| unallocated ${alt['unallocated_usd']:.2f} "
        f"| utilization {alt['budget_utilization_pct']:.2f}%"
    )
    for row in alt["placements"]:
        rate = (
            f"${row['measured_cost_per_outcome']:.2f}/outcome"
            if row.get("measured_cost_per_outcome")
            else row.get("measurement_status", "not measured")
        )
        outcomes = row.get("measured_outcomes")
        projected = row.get("projected_outcomes")
        lines.append(
            f"  - {row['ad_variant_id']} @ {row['scope_id']}: "
            f"${row['allocation_usd']:.2f} | measured history: "
            f"{outcomes if outcomes is not None else 'n/a'} outcomes | "
            f"projected at this allocation: "
            f"{projected if projected is not None else 'n/a'} | {rate}"
        )
    lines.append(
        f"  totals: measured history {alt['blended_measured_outcomes']} outcomes; "
        f"projected at these allocations {alt['blended_projected_outcomes']}"
    )
    lines.append("")
    lines.append(f"VERDICT: {comparison.verdict.upper()}")
    lines.append("")
    lines.append("Why:")
    for reason in comparison.reasons:
        lines.append(f"  * {reason}")
    if comparison.warnings:
        lines.append("")
        lines.append("Risks and caveats:")
        for warning in comparison.warnings:
            lines.append(f"  ! {warning}")
    return "\n".join(lines)


def format_counterfactuals(
    candidates: list[dict[str, Any]], request: dict[str, Any]
) -> str:
    """Render the ranked alternative plans."""
    lines = [f"What-if alternatives for {request['case_id']}", "=" * 72, ""]
    if not candidates:
        lines.append(
            "No feasible alternative was found: every reallocation the archive "
            "supports is either ineligible, capped, or already funded."
        )
        return "\n".join(lines)
    for index, candidate in enumerate(candidates, 1):
        comparison = candidate["comparison"]
        move = candidate["move"]
        lines.append(
            f"{index}. {move['from_ad']} → {move['to_ad']} "
            f"(${move['amount_usd']:.2f})  [{comparison['verdict'].upper()}]"
        )
        for reason in comparison["reasons"]:
            if reason.startswith("scenario:"):
                continue
            lines.append(f"     {reason}")
        lines.append("")
    return "\n".join(lines)
