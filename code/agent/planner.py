"""Budget allocation under eligibility, caps, and the secondary limit.

Three decision shapes appear in the December request set:

* ordinary divisible placements, where the planner water-fills the cheapest
  eligible ads;
* shared-cap rollouts, where two ads draw from one combined signed ceiling;
* full-booking alternatives, where the client buys exactly one reservation or
  indivisible block and the projected outcome count (not a partial spend)
  decides the winner.

The first shape uses a greedy efficiency sort.  The other two are explicit
branches so the projection arithmetic is visible and auditable.  Money is
handled in integer cents so the submitted CSV reconciles exactly.
"""

from __future__ import annotations

import math
import re
from typing import Any

from .data import Archive
from .metrics import (
    all_metrics,
    as_float,
    capacity,
    eligible_scopes,
    signed_contribution,
)

OBJECTIVE_LABELS = {
    "cost_per_outcome": "cost per qualifying outcome",
    "max_confirmed_outcomes": "confirmed outcomes",
    "net_value": "net contribution",
}


def to_cents(value: float) -> int:
    return int(round(float(value) * 100))


def from_cents(cents: int) -> float:
    return round(cents / 100.0, 2)


def efficiency(metric: dict[str, Any], objective: str) -> float:
    """Lower is better.  Rankings match the worked samples."""
    primary = metric["primary"]["value"]
    spend = metric.get("spend_usd") or 0.0
    if objective == "cost_per_outcome":
        return float(primary)
    if objective == "max_confirmed_outcomes":
        # Prefer more confirmed outcomes; break ties on cheaper spend.
        return -float(primary) + (spend / 1_000_000.0)
    # net_value: rank by net contribution per dollar of observed spend.
    if spend <= 0:
        return -float(primary)
    return -(float(primary) / spend)


def is_fundable(metric: dict[str, Any]) -> bool:
    """A candidate must be settled, must clear the protected metric, and must
    actually have moved the objective.

    Funding an ad that produced zero qualifying outcomes, or that destroyed
    net value, would spend the client's money for no return.  "Never force
    spending when evidence does not support an allocation" means those
    placements stay unallocated.

    Additional uncertainty-aware rules (Feature 4):
    - CPO with very wide confidence intervals or pending outcomes is treated
      as insufficient evidence, not fundable.
    - Zero outcomes with spend is never fundable (conservation of money).
    - Pending outcome reports must resolve before funding.
    """
    primary = metric["primary"]
    if primary["status"] != "confirmed" or primary["value"] is None:
        return False
    if primary["name"] == "cost_per_outcome" and float(primary["value"]) <= 0:
        return False
    if primary["name"] == "max_confirmed_outcomes" and int(primary["value"] or 0) <= 0:
        return False
    if primary["name"] == "net_value" and float(primary["value"] or 0) <= 0:
        return False

    # --- Uncertainty-aware checks (Feature 4) ---
    # CPO with pending outcomes cannot be funded
    if metric["_meta"].get("outcome_pending") and not metric["_meta"].get("outcome_confirmed"):
        return False

    # Very wide CPO CI: if CI width exceeds 5x the point estimate, treat as uncertain
    cpo_text = metric.get("cpo_text", "")
    if cpo_text and "95% CI" in cpo_text:
        import re
        ci_match = re.search(r"95% CI:\s*\$?([\d.]+)[–-]\$?([\d.]+)/outcome", cpo_text)
        if ci_match:
            lo, hi = float(ci_match.group(1)), float(ci_match.group(2))
            point = float(primary["value"])
            if point > 0 and (hi - lo) > 5 * point:
                # CI is very wide relative to point estimate → insufficient evidence
                return False

    # Zero outcomes with spend: never fund (conservation of money rule)
    if metric.get("qualifying_outcomes") == 0 and metric.get("spend_usd", 0) > 0:
        return False

    return (
        metric["secondary"]["status"] == "confirmed"
        and metric["secondary"]["meets_limit"] is True
        and metric["_meta"]["capacity"] > 0
    )


def excluded_reason(metric: dict[str, Any]) -> str:
    """Short, human-readable reason a candidate cannot be funded today."""
    primary = metric["primary"]
    if primary["status"] == "pending":
        return "primary outcome is still pending"
    if primary["status"] == "unavailable":
        # A measured zero is not a missing report.  Say which one it is.
        if metric.get("qualifying_outcomes") == 0 and metric.get("spend_usd"):
            return (
                f"${float(metric['spend_usd']):.2f} settled at 0 qualifying outcomes"
            )
        return "no usable primary outcome at the cutoff"
    if primary["name"] == "max_confirmed_outcomes" and int(primary["value"] or 0) <= 0:
        return "settled at 0 confirmed outcomes"
    if primary["name"] == "net_value" and float(primary["value"] or 0) <= 0:
        return f"net contribution is ${float(primary['value'] or 0):.2f}"

    # --- Uncertainty-aware reasons (Feature 4) ---
    # These take priority as they are the primary funding gates
    cpo_text = metric.get("cpo_text", "")
    if cpo_text and "95% CI" in cpo_text:
        import re
        ci_match = re.search(r"95% CI:\s*\$?([\d.]+)[–-]\$?([\d.]+)/outcome", cpo_text)
        if ci_match:
            lo, hi = float(ci_match.group(1)), float(ci_match.group(2))
            point = float(primary["value"])
            if point > 0 and (hi - lo) > 5 * point:
                ci_width = hi - lo
                return (f"CPO ${point:.2f}/outcome has very wide 95% CI (${lo:.2f}–${hi:.2f}/outcome, "
                        f"width ${ci_width:.2f}) — insufficient evidence for funding")

    # Pending outcomes: waiting for data resolution
    if metric["_meta"].get("outcome_pending") and not metric["_meta"].get("outcome_confirmed"):
        return "primary outcome has pending reports; funding pending data resolution"

    # Zero outcomes with spend: conservation of money
    if metric.get("qualifying_outcomes") == 0 and metric.get("spend_usd", 0) > 0:
        return (f"${float(metric['spend_usd']):.2f} spent at 0 qualifying outcomes; "
                "money conservation rule prevents funding")

    # Very wide CPO CI (mild): CI wider than point estimate
    if cpo_text and "95% CI" in cpo_text:
        import re
        ci_match = re.search(r"95% CI:\s*\$?([\d.]+)[–-]\$?([\d.]+)/outcome", cpo_text)
        if ci_match:
            lo, hi = float(ci_match.group(1)), float(ci_match.group(2))
            point = float(primary["value"])
            if point > 0 and (hi - lo) > point:
                return f"CPO ${point:.2f}/outcome but 95% CI spans ${lo:.2f}–${hi:.2f}/outcome"

    # Secondary metric checks (after uncertainty gates)
    if metric["secondary"]["status"] == "pending":
        return f"{metric['secondary']['name']} is still pending"
    if metric["secondary"]["status"] == "partial_window":
        return f"{metric['secondary']['name']} covers only part of its window"
    if metric["secondary"]["status"] == "unavailable":
        return f"{metric['secondary']['name']} is unavailable"
    if metric["secondary"]["meets_limit"] is False:
        return f"{metric['secondary']['name']} misses the {metric['secondary']['limit']}% limit"

    return "not fundable"


# ---------------------------------------------------------------------------
# Special decision shapes
# ---------------------------------------------------------------------------

def is_reservation_case(request: dict[str, Any]) -> bool:
    """Full-budget alternatives that are ranked on projected contribution."""
    text = (request.get("question") or "").lower()
    return "reservations are full-budget alternatives" in text or (
        "project whole qualifying outcomes" in text
        and "reservation price" in text
    )


def is_indivisible_case(metrics: dict[tuple[str, str], dict[str, Any]]) -> bool:
    """One-of-two fixed block quotes ranked on projected outcomes."""
    return any(
        (metric["_meta"].get("limit") or {}).get("reason", "").startswith(
            "Signed indivisible booking"
        )
        for metric in metrics.values()
    )


def _project_metric(
    metric: dict[str, Any],
    request: dict[str, Any],
    kind: str,
) -> dict[str, Any]:
    """Replace observed fields with the request's projection arithmetic.

    ``kind`` is ``reservation`` (net contribution) or ``indivisible``
    (projected count).  The historical delivery stays in ``_meta`` so the
    evidence table can still cite the record behind the rate.
    """
    meta = metric["_meta"]
    limit = meta.get("limit")
    price = as_float(limit.get("max_spend_usd")) if limit else None
    historical_spend = as_float(metric.get("spend_usd")) or 0.0
    historical_outcomes = metric.get("qualifying_outcomes")
    incentive = as_float(request.get("incentive_cost_usd")) or 0.0
    contribution = signed_contribution(limit)

    projection: dict[str, Any] = {
        "reservation_price_usd": round(price, 2) if price is not None else None,
        "historical_spend_usd": round(historical_spend, 2),
        "historical_outcomes": historical_outcomes,
        "incentive_cost_usd": incentive,
        "signed_contribution_per_order_usd": contribution,
    }

    projected: int | None = None
    if (
        price is not None
        and historical_spend > 0
        and historical_outcomes is not None
    ):
        projected = int(math.floor(price * historical_outcomes / historical_spend))
        projection["historical_outcomes_per_dollar"] = round(
            historical_outcomes / historical_spend, 6
        )
        projection["projected_outcomes"] = projected

    meta["projection"] = projection
    meta["capacity"] = price if price is not None else 0.0

    if projected is None:
        metric["primary"] = {
            "name": "net_value" if kind == "reservation" else "max_confirmed_outcomes",
            "unit": "USD" if kind == "reservation" else "count",
            "value": None,
            "status": "unavailable",
        }
        return metric

    if kind == "reservation":
        if contribution is None:
            metric["primary"] = {
                "name": "net_value",
                "unit": "USD",
                "value": None,
                "status": "unavailable",
            }
        else:
            net = projected * (contribution - incentive) - price
            metric["primary"] = {
                "name": "net_value",
                "unit": "USD",
                "value": round(net, 2),
                "status": "projected",
            }
    else:
        metric["primary"] = {
            "name": "max_confirmed_outcomes",
            "unit": "count",
            "value": projected,
            "status": "projected",
        }

    metric["spend_usd"] = round(price, 2) if price is not None else 0.0
    metric["qualifying_outcomes"] = projected
    metric["projection"] = projection
    return metric


def _special_plan(
    archive: Archive,
    request: dict[str, Any],
    metrics: dict[tuple[str, str], dict[str, Any]],
    kind: str,
) -> dict[str, Any]:
    """Choose exactly one full booking and leave the rest unallocated."""
    budget_cents = to_cents(float(request["budget_usd"]))
    incentive = as_float(request.get("incentive_cost_usd")) or 0.0
    candidates: list[tuple[tuple[str, str], dict[str, Any], float]] = []
    rejected: list[str] = []

    for key, metric in metrics.items():
        _project_metric(metric, request, kind)
        price = as_float(metric["_meta"].get("projection", {}).get("reservation_price_usd"))
        primary = metric["primary"]
        if primary["status"] != "projected" or primary["value"] is None:
            rejected.append(f"{metric['ad_variant_id']}: projection is unavailable")
            continue
        if metric["secondary"]["status"] != "confirmed":
            rejected.append(
                f"{metric['ad_variant_id']}: {metric['secondary']['name']} is "
                f"{metric['secondary']['status']}"
            )
            continue
        if metric["secondary"]["meets_limit"] is not True:
            rejected.append(
                f"{metric['ad_variant_id']}: {metric['secondary']['name']} misses "
                f"the {metric['secondary']['limit']:g}% limit"
            )
            continue
        if price is None or price <= 0:
            rejected.append(f"{metric['ad_variant_id']}: no signed booking price")
            continue
        if to_cents(price) > budget_cents:
            rejected.append(
                f"{metric['ad_variant_id']}: ${price:g} booking exceeds the "
                f"${float(request['budget_usd']):g} budget"
            )
            continue
        if kind == "reservation" and float(primary["value"]) <= 0:
            rejected.append(
                f"{metric['ad_variant_id']}: projected net contribution is not positive"
            )
            continue
        if kind == "indivisible" and int(primary["value"]) <= 0:
            rejected.append(f"{metric['ad_variant_id']}: projected count is zero")
            continue
        candidates.append((key, metric, float(price)))

    candidates.sort(
        key=lambda item: (
            -float(item[1]["primary"]["value"]),
            item[2],
            item[0][0],
            item[0][1],
        )
    )

    if not candidates:
        return {
            "allocations": [],
            "unallocated_budget_usd": from_cents(budget_cents),
            "metrics": metrics,
            "scope_notes": rejected[:4] or ["no full booking clears every condition"],
        }

    key, metric, price = candidates[0]
    amount = min(to_cents(price), budget_cents)
    allocations = [
        {
            "ad_variant_id": key[1],
            "scope": {"scope_id": key[0]},
            "allocation_usd": from_cents(amount),
        }
    ]
    notes = [
        f"{other[1]['ad_variant_id']} projected "
        + (
            f"${float(other[1]['primary']['value']):.2f} net contribution"
            if kind == "reservation"
            else f"{int(other[1]['primary']['value'])} outcomes"
        )
        + f" at a ${other[2]:g} booking"
        for other in candidates[1:]
    ] + rejected[:3]
    return {
        "allocations": allocations,
        "unallocated_budget_usd": from_cents(budget_cents - amount),
        "metrics": metrics,
        "scope_notes": notes,
    }


# ---------------------------------------------------------------------------
# Shared-cap rollouts
# ---------------------------------------------------------------------------

def shared_cap(request: dict[str, Any]) -> tuple[set[str], float] | None:
    """Resolve a combined cap named in the question.

    The question gives the version history explicitly, for example
    ``The shared cap ... on 2026-09-29 was $133 ... on 2026-10-05 is $110``.
    Only the latest version effective by ``as_of`` binds.
    """
    text = request.get("question") or ""
    match = re.search(
        r"shared cap covers\s+(ad_\d+)\s+and\s+(ad_\d+)\s+together", text, re.I
    )
    if not match:
        return None
    ads = {match.group(1), match.group(2)}
    versions = re.findall(
        r"shared cap published and effective on\s+(\d{4}-\d{2}-\d{2})\s+"
        r"(?:was|is)\s+\$\s?([\d,.]+)",
        text,
        re.I,
    )
    valid = [
        (day, float(amount.replace(",", "")))
        for day, amount in versions
        if day <= request["as_of"]
    ]
    if not valid:
        return None
    return ads, max(valid, key=lambda item: item[0])[1]


# ---------------------------------------------------------------------------
# Planner
# ---------------------------------------------------------------------------

def plan(archive: Archive, request: dict[str, Any]) -> dict[str, Any]:
    """Return allocations, leftover budget, metrics, and decision notes."""
    metrics = all_metrics(archive, request)
    objective = request["objective"]

    if is_reservation_case(request):
        return _special_plan(archive, request, metrics, "reservation")
    if is_indivisible_case(metrics):
        return _special_plan(archive, request, metrics, "indivisible")

    budget = to_cents(float(request["budget_usd"]))
    shared = shared_cap(request)
    shared_ads, shared_left = (shared[0], to_cents(shared[1])) if shared else (set(), 0)

    candidates = [
        (key, metric)
        for key, metric in metrics.items()
        if is_fundable(metric)
    ]
    candidates.sort(key=lambda item: (efficiency(item[1], objective), item[0][0], item[0][1]))

    remaining = budget
    scope_left: dict[str, int] = {}
    ad_left: dict[tuple[str, str], int] = {}
    allocations: list[dict[str, Any]] = []
    for key, metric in candidates:
        scope_id, ad_id = key
        scope = metric["_meta"]["scope"]
        scope_cap = scope.get("max_spend_usd")
        if scope_id not in scope_left:
            scope_left[scope_id] = budget if scope_cap is None else to_cents(scope_cap)
        if key not in ad_left:
            ad_left[key] = to_cents(metric["_meta"]["capacity"])
        caps = [ad_left[key], scope_left[scope_id], remaining]
        if ad_id in shared_ads:
            caps.append(shared_left)
        amount = min(caps)
        if amount <= 0:
            continue
        allocations.append(
            {
                "ad_variant_id": ad_id,
                "scope": {"scope_id": scope_id},
                "allocation_usd": from_cents(amount),
            }
        )
        ad_left[key] -= amount
        scope_left[scope_id] -= amount
        remaining -= amount
        if ad_id in shared_ads:
            shared_left -= amount
        if remaining == 0:
            break

    # Explain why any eligible scope received nothing, for the rationale.
    funded_scopes = {a["scope"]["scope_id"] for a in allocations}
    notes: list[str] = []
    if shared:
        notes.append(
            f"The ${shared[1]:g} shared cap covers {', '.join(sorted(shared_ads))} "
            f"together, so the combined rollout cannot exceed it."
        )
    for scope in eligible_scopes(archive, request):
        if scope["scope_id"] in funded_scopes:
            continue
        within = [(key, metric) for key, metric in metrics.items() if key[0] == scope["scope_id"]]
        if not within:
            notes.append(f"{scope.get('region') or scope['scope_id']} has no delivery evidence at the cutoff")
            continue
        if capacity(archive, request, scope, within[0][0][1]) <= 0:
            notes.append(f"{scope.get('region') or scope['scope_id']} has no spend capacity today")
            continue
        reasons = sorted({excluded_reason(metric) for _, metric in within})
        notes.append(f"{scope.get('region') or scope['scope_id']}: " + "; ".join(reasons))

    return {
        "allocations": allocations,
        "unallocated_budget_usd": from_cents(remaining),
        "metrics": metrics,
        "scope_notes": notes,
    }


def metric_list(result: dict[str, Any]) -> list[dict[str, Any]]:
    """Strip internal metadata and order metrics deterministically."""
    ordered = []
    for key in sorted(result["metrics"], key=lambda k: (k[0], k[1])):
        metric = dict(result["metrics"][key])
        metric.pop("_meta", None)
        ordered.append(metric)
    return ordered