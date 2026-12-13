"""Metric reconstruction at a request's ``as_of`` cutoff.

The rules encoded here are the contract from ``problem_statement.md``:

* only reports published (and, where applicable, settled) by ``as_of`` count;
* spend is the sum of delivery rows visible at the cutoff;
* a missing denominator / zero outcome makes a rate unavailable;
* signed ad limits are versioned by ``effective_on``; the latest version
  effective and reported by the cutoff is the one that binds.
"""

from __future__ import annotations

import re
from typing import Any

from .data import Archive
from .statistics import _cost_per_outcome_uncertainty


def unit_value_map(request: dict[str, Any]) -> dict[str, float]:
    """Per-ad signed contribution terms stated directly in the request.

    A few net-value requests put the signed contribution in the question
    instead of the ``outcome_value_usd`` column, for example
    ``$22 per qualifying unit for ad_09 and $25 for ad_11``.  Returning a map
    keeps the metric code honest: each ad is valued on its own signed terms.
    """
    if as_float(request.get("outcome_value_usd")) is not None:
        return {}
    text = request.get("question") or ""
    values: dict[str, float] = {}
    for amount, ad_id in re.findall(
        r"\$\s?([\d.]+)(?:\s+per\s+qualifying\s+unit)?\s+for\s+(ad_\d+)",
        text,
        re.I,
    ):
        values[ad_id] = float(amount)
    return values


def signed_contribution(limit: dict[str, Any] | None) -> float | None:
    """Read the signed per-order contribution from a finance-terms limit."""
    if not limit:
        return None
    match = re.search(
        r"contribution(?:\s+is)?\s+\$\s?([\d.]+)\s+per\s+qualifying\s+order",
        limit.get("reason") or "",
        re.I,
    )
    return float(match.group(1)) if match else None


def as_float(value: Any) -> float | None:
    """Convert a database/CSV value to float, treating blanks as missing."""
    if value is None or value == "":
        return None
    return float(value)


def round2(value: float | None) -> float | None:
    """Round money and percentages to two decimals (banker's rounding)."""
    return None if value is None else round(value, 2)


def eligible_scopes(archive: Archive, request: dict[str, Any]) -> list[dict[str, Any]]:
    """Client scopes that may receive spend for this request."""
    return [s for s in archive.scopes.get(request["case_id"], []) if s.get("eligible") == 1]


def visible_deliveries(archive: Archive, request: dict[str, Any], scope_id: str) -> list[dict[str, Any]]:
    """Deliveries for a scope that happened at or before the decision date."""
    return [d for d in archive.deliveries.get(scope_id, []) if d["delivery_date"] <= request["as_of"]]


def delivery_combos(archive: Archive, request: dict[str, Any]) -> dict[tuple[str, str], list[dict[str, Any]]]:
    """Map ``(scope_id, ad_id)`` to the deliveries visible at the cutoff."""
    combos: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for scope in eligible_scopes(archive, request):
        for delivery in visible_deliveries(archive, request, scope["scope_id"]):
            combos.setdefault((scope["scope_id"], delivery["ad_id"]), []).append(delivery)
    return combos


def _report_is_confirmed(report: dict[str, Any], cutoff: str) -> bool:
    if report["reported_on"] > cutoff:
        return False
    settles = report.get("settles_on")
    return not settles or settles <= cutoff


def outcome_total(archive: Archive, request: dict[str, Any], deliveries: list[dict[str, Any]]) -> dict[str, Any]:
    """Sum the qualifying outcome for the success event, at the cutoff."""
    total = 0
    confirmed = False
    pending = False
    report_ids: list[str] = []
    for delivery in deliveries:
        for report in archive.outcomes.get(delivery["delivery_id"], []):
            if report["event"] != request["success_event"]:
                continue
            if _report_is_confirmed(report, request["as_of"]):
                total += int(report["count"] or 0)
                confirmed = True
                report_ids.append(report["report_id"])
            else:
                pending = True
    return {"total": total, "confirmed": confirmed, "pending": pending, "report_ids": report_ids}


def secondary_value(archive: Archive, request: dict[str, Any], deliveries: list[dict[str, Any]]) -> dict[str, Any]:
    """Resolve the client's secondary metric to a settled value when possible."""
    metric = request["secondary_metric"]
    confirmed: list[dict[str, Any]] = []
    partial: list[dict[str, Any]] = []
    pending: list[dict[str, Any]] = []
    for delivery in deliveries:
        for report in archive.secondary.get(delivery["delivery_id"], []):
            if report["metric"] != metric:
                continue
            numerator = report.get("numerator")
            denominator = report.get("denominator")
            if numerator is None or not denominator:
                pending.append(report)
                continue
            if report["reported_on"] > request["as_of"]:
                pending.append(report)
                continue
            settles = report.get("settles_on")
            if settles and settles > request["as_of"]:
                partial.append(report)
            else:
                confirmed.append(report)

    def value_of(report: dict[str, Any]) -> float:
        return 100.0 * float(report["numerator"]) / float(report["denominator"])

    if confirmed:
        report = max(confirmed, key=lambda r: (r["reported_on"], r["report_id"]))
        return {
            "value": value_of(report),
            "status": "confirmed",
            "report": report,
            "numerator": report["numerator"],
            "denominator": report["denominator"],
        }
    if partial:
        report = max(partial, key=lambda r: (r["reported_on"], r["report_id"]))
        return {
            "value": value_of(report),
            "status": "partial_window",
            "report": report,
            "numerator": report["numerator"],
            "denominator": report["denominator"],
        }
    if pending:
        report = max(pending, key=lambda r: (r["reported_on"], r["report_id"]))
        return {"value": None, "status": "pending", "report": report, "numerator": None, "denominator": None}
    return {"value": None, "status": "unavailable", "report": None, "numerator": None, "denominator": None}


def effective_limit(archive: Archive, request: dict[str, Any], scope_id: str, ad_id: str) -> dict[str, Any] | None:
    """Latest signed ad limit that is both effective and known at the cutoff.

    Versions that only take effect after ``as_of`` are deliberately ignored:
    the plan may only use capacity that is live on the decision date.
    """
    rows = [
        limit
        for limit in archive.limits.get((scope_id, ad_id), [])
        if limit["effective_on"] <= request["as_of"] and limit["reported_on"] <= request["as_of"]
    ]
    if not rows:
        return None
    return max(rows, key=lambda limit: (limit["effective_on"], limit["reported_on"]))


def capacity(archive: Archive, request: dict[str, Any], scope: dict[str, Any], ad_id: str) -> float:
    """USD available to one ad/scope pair: scope cap ∩ signed limit ∩ budget.

    A ``NULL`` scope cap means the scope has no explicit cap, so the request
    budget bounds it.  Signed ad limits still apply.
    """
    budget = float(request["budget_usd"])
    scope_cap = as_float(scope.get("max_spend_usd"))
    limit = effective_limit(archive, request, scope["scope_id"], ad_id)
    caps = [budget]
    if scope_cap is not None:
        caps.append(scope_cap)
    if limit is not None:
        caps.append(as_float(limit.get("max_spend_usd")) or 0.0)
    return max(0.0, min(caps))


def build_metric(
    archive: Archive,
    request: dict[str, Any],
    scope: dict[str, Any],
    ad_id: str,
    deliveries: list[dict[str, Any]],
    unit_value: float | None = None,
) -> dict[str, Any]:
    """Compute one ``decision_metrics_json`` object plus internal metadata."""
    spend = sum(as_float(d.get("spend_usd")) or 0.0 for d in deliveries)
    outcomes = outcome_total(archive, request, deliveries)
    secondary = secondary_value(archive, request, deliveries)
    objective = request["objective"]
    if unit_value is None:
        unit_value = as_float(request.get("outcome_value_usd")) or 0.0
    incentive = as_float(request.get("incentive_cost_usd")) or 0.0

    if objective == "cost_per_outcome":
        if outcomes["confirmed"] and outcomes["total"] > 0:
            value, status = spend / outcomes["total"], "confirmed"
        elif outcomes["confirmed"]:
            value, status = None, "unavailable"
        else:
            value, status = None, "pending" if outcomes["pending"] else "unavailable"
        unit = "USD"
    elif objective == "max_confirmed_outcomes":
        value = outcomes["total"] if outcomes["confirmed"] else None
        status = "confirmed" if outcomes["confirmed"] else ("pending" if outcomes["pending"] else "unavailable")
        unit = "count"
    elif objective == "net_value":
        value = outcomes["total"] * (unit_value - incentive) - spend
        status = "confirmed" if outcomes["confirmed"] else ("pending" if outcomes["pending"] else "unavailable")
        unit = "USD"
    else:  # pragma: no cover - the contract fixes three objectives
        raise ValueError(f"unknown objective: {objective}")

    limit = float(request["secondary_limit_pct"])
    if secondary["status"] in {"confirmed", "partial_window"} and secondary["value"] is not None:
        if request["secondary_operator"] == "<=":
            meets = secondary["value"] <= limit
        else:
            meets = secondary["value"] >= limit
    else:
        meets = None

    secondary_out = {
        "name": request["secondary_metric"],
        "unit": "percent",
        "value": round2(secondary["value"]),
        "status": secondary["status"],
        "limit": limit,
        "operator": request["secondary_operator"],
        "meets_limit": meets,
    }
    # Cost-per-outcome uncertainty interval (Feature 4: uncertainty-aware decisions)
    cpo_text = ""
    if objective == "cost_per_outcome" and outcomes["confirmed"] and outcomes["total"] > 0:
        cpo_res = _cost_per_outcome_uncertainty(spend, outcomes["total"])
        rate = cpo_res["rate"]
        if cpo_res["ci"] and cpo_res["ci"][0] is not None and cpo_res["ci"][1] is not None:
            lo, hi = cpo_res["ci"]
            cpo_text = f"${rate:.2f}/outcome  95% CI: ${lo:.2f}–${hi:.2f}/outcome"
        elif cpo_res["rate"] is not None:
            cpo_text = f"${cpo_res['rate']:.2f}/outcome"
        else:
            cpo_text = "undefined (zero outcomes)"

    metric = {
        "ad_variant_id": ad_id,
        "scope": {"scope_id": scope["scope_id"]},
        "spend_usd": round2(spend),
        "qualifying_outcomes": outcomes["total"] if outcomes["confirmed"] else None,
        "primary": {
            "name": objective,
            "unit": unit,
            "value": round2(value) if unit == "USD" else value,
            "status": status,
        },
        "secondary": secondary_out,
        "cpo_text": cpo_text,
    }
    metric["_meta"] = {
        "scope": scope,
        "deliveries": deliveries,
        "outcome_report_ids": outcomes["report_ids"],
        "outcome_pending": outcomes["pending"],
        "outcome_confirmed": outcomes["confirmed"],
        "secondary_report": secondary["report"],
        "secondary_report_id": secondary["report"]["report_id"] if secondary["report"] else None,
        "capacity": capacity(archive, request, scope, ad_id),
        "limit": effective_limit(archive, request, scope["scope_id"], ad_id),
        "unit_value_usd": unit_value,
        "incentive_cost_usd": incentive,
    }
    return metric


def all_metrics(archive: Archive, request: dict[str, Any]) -> dict[tuple[str, str], dict[str, Any]]:
    """Compute every eligible ad/scope metric for one request."""
    metrics: dict[tuple[str, str], dict[str, Any]] = {}
    scopes = {scope["scope_id"]: scope for scope in eligible_scopes(archive, request)}
    values = unit_value_map(request)
    for (scope_id, ad_id), deliveries in delivery_combos(archive, request).items():
        scope = scopes[scope_id]
        metrics[(scope_id, ad_id)] = build_metric(
            archive,
            request,
            scope,
            ad_id,
            deliveries,
            unit_value=values.get(ad_id),
        )
    return metrics
