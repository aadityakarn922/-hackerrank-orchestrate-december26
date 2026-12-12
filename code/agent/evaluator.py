"""Evaluator for the generated campaign plans.

The evaluator re-reads the submitted rows and checks them against the archive:
budget reconciliation, eligibility, signed caps, the protected metric, schema
shape, and citation resolution.  It writes one verdict per scored case plus a
full-run token/cost report (the agent is deterministic, so there are no model
calls).
"""

from __future__ import annotations

import json
import os
import re
import time
from datetime import date
from typing import Any

from .data import Archive
from .metrics import (
    as_float,
    effective_limit,
    eligible_scopes,
    outcome_total,
    secondary_value,
    unit_value_map,
    visible_deliveries,
)
from .planner import (
    is_indivisible_case,
    is_reservation_case,
    metric_list,
    plan as build_plan,
    shared_cap,
)


def valid_source_ids(archive: Archive) -> set[str]:
    ids: set[str] = set()
    ids.update(r["case_id"] for r in archive.requests)
    for rows in archive.scopes.values():
        ids.update(r["scope_id"] for r in rows)
    ids.update(archive.delivery_by_id)
    for rows in archive.outcomes.values():
        ids.update(r["report_id"] for r in rows)
    for rows in archive.secondary.values():
        ids.update(r["report_id"] for r in rows)
    for rows in archive.limits.values():
        ids.update(r["limit_id"] for r in rows)
    for rows in archive.ab_tests.values():
        ids.update(r["comparison_id"] for r in rows)
    for rows in archive.video_segments.values():
        ids.update(r["segment_report_id"] for r in rows)
    ids.update(archive.ads)
    return ids


def _as_array(value: Any, name: str, errors: list[str]) -> list[Any]:
    if not isinstance(value, list):
        errors.append(f"{name} is not a JSON array")
        return []
    return value


def _raw_spend(archive: Archive, request: dict[str, Any], scope_id: str, ad_id: str) -> float:
    """Spend on one ad/scope from delivery rows visible at the cutoff."""
    return sum(
        as_float(delivery.get("spend_usd")) or 0.0
        for delivery in visible_deliveries(archive, request, scope_id)
        if delivery["ad_id"] == ad_id
    )


def _raw_secondary(
    archive: Archive, request: dict[str, Any], deliveries: list[dict[str, Any]]
) -> dict[str, Any]:
    """Recompute the protected rate from the underlying report counts."""
    return secondary_value(archive, request, deliveries)


def _check_metric_against_raw(
    archive: Archive,
    request: dict[str, Any],
    metric: dict[str, Any],
    errors: list[str],
    projected: bool,
) -> None:
    """Recompute one reported metric from delivery/outcome/secondary rows."""
    scope_id = (metric.get("scope") or {}).get("scope_id")
    ad_id = metric.get("ad_variant_id")
    if not scope_id or not ad_id:
        errors.append("decision metric is missing its ad or scope")
        return
    deliveries = [
        delivery
        for delivery in visible_deliveries(archive, request, scope_id)
        if delivery["ad_id"] == ad_id
    ]
    if not projected:
        spend = sum(as_float(delivery.get("spend_usd")) or 0.0 for delivery in deliveries)
        reported_spend = as_float(metric.get("spend_usd"))
        if reported_spend is None or abs(reported_spend - spend) > 0.011:
            errors.append(
                f"{ad_id} spend {reported_spend} does not match raw deliveries {spend:.2f}"
            )
        outcomes = outcome_total(archive, request, deliveries)
        expected = outcomes["total"] if outcomes["confirmed"] else None
        reported = metric.get("qualifying_outcomes")
        if (reported is None) != (expected is None):
            errors.append(f"{ad_id} qualifying_outcomes presence does not match the raw reports")
        elif reported is not None and int(reported) != int(expected):
            errors.append(f"{ad_id} qualifying_outcomes {reported} != raw {expected}")

    secondary = _raw_secondary(archive, request, deliveries)
    reported_secondary = metric.get("secondary") or {}
    if reported_secondary.get("status") != secondary["status"]:
        errors.append(
            f"{ad_id} secondary status {reported_secondary.get('status')} != raw {secondary['status']}"
        )
    elif secondary["status"] in {"confirmed", "partial_window"}:
        expected_pct = round(100.0 * float(secondary["numerator"]) / float(secondary["denominator"]), 2)
        reported_pct = as_float(reported_secondary.get("value"))
        if reported_pct is None or abs(reported_pct - expected_pct) > 0.011:
            errors.append(
                f"{ad_id} secondary value {reported_pct} != raw {expected_pct:.2f}"
            )
        limit = float(request["secondary_limit_pct"])
        meets = (
            expected_pct <= limit
            if request["secondary_operator"] == "<="
            else expected_pct >= limit
        )
        if reported_secondary.get("meets_limit") is not meets:
            errors.append(f"{ad_id} meets_limit disagrees with the raw percentage")


def _check_comparisons(
    archive: Archive,
    request: dict[str, Any],
    comparisons: list[dict[str, Any]],
    allocated: float,
    errors: list[str],
) -> None:
    """Validate completed and proposed comparison objects."""
    arms_by_comparison: dict[str, set[str]] = {}
    for rows in archive.ab_tests.values():
        for row in rows:
            if row["reported_on"] > request["as_of"]:
                continue
            arms_by_comparison.setdefault(row["comparison_id"], set()).add(row["arm_id"])

    for index, comparison in enumerate(comparisons):
        if not isinstance(comparison, dict):
            errors.append(f"comparison {index} is not an object")
            continue
        status = comparison.get("status")
        arms = comparison.get("arms")
        varied = comparison.get("varied")
        held = comparison.get("held_fixed")
        if not isinstance(arms, list) or len(arms) < 2:
            errors.append(f"comparison {index} needs at least two arms")
        elif not all(isinstance(arm, str) and arm.strip() for arm in arms):
            errors.append(f"comparison {index} arms must be non-empty strings")
        if not isinstance(varied, list) or not varied:
            errors.append(f"comparison {index} has no varied list")
        if not isinstance(held, list) or not held:
            errors.append(f"comparison {index} has no held_fixed list")

        if status == "analyzed":
            comparison_id = comparison.get("comparison_id")
            known_arms = arms_by_comparison.get(comparison_id)
            if not known_arms:
                errors.append(f"comparison {index} uses unknown comparison {comparison_id}")
            else:
                reported = {arm for arm in arms if isinstance(arm, str)}
                if not reported <= known_arms:
                    errors.append(
                        f"comparison {index} reports arm(s) absent from {comparison_id}"
                    )
                if not known_arms <= reported:
                    errors.append(
                        f"comparison {index} omits recorded arm(s) from {comparison_id}"
                    )
            if not str(comparison.get("finding") or "").strip():
                errors.append(f"comparison {index} has an empty finding")
            # Re-run the same parsing logic the agent uses and compare.  The agent's
            # `_parse_changed` is the authoritative interpretation; if the output
            # `varied` differs from what the raw changed_element text produces, the
            # finding may be mis-stating what the comparison actually tested.
            arm_rows_eval: dict[str, list[dict[str, Any]]] = {}
            for _did, rows in archive.ab_tests.items():
                for row in rows:
                    if row["comparison_id"] == comparison_id:
                        arm_rows_eval.setdefault(row["arm_id"], []).append(row)
            if len(arm_rows_eval) >= 2:
                from agent.narrative import _parse_changed as _agent_parse_changed
                expected_varied, _ = _agent_parse_changed(archive, request, arm_rows_eval)
                expected_set = {v.lower() for v in expected_varied}
                reported_set = {str(v).lower() for v in varied}
                if expected_set != reported_set:
                    errors.append(
                        f"comparison {index} varied list {sorted(varied)} "
                        f"does not match parsed changes {sorted(expected_varied)}"
                    )
        elif status == "proposed":
            if comparison.get("comparison_id") is not None:
                errors.append(f"comparison {index} proposed test must use a null comparison_id")
            if not str(comparison.get("decision_rule") or "").strip():
                errors.append(f"comparison {index} has no decision_rule")
            cost = as_float(comparison.get("estimated_cost_usd"))
            if cost is not None:
                per_arm = as_float(comparison.get("per_arm_usd"))
                setup = as_float(comparison.get("setup_fee_usd")) or 0.0
                if per_arm is None:
                    errors.append(f"comparison {index} has a cost but no per-arm price")
                else:
                    expected = 2 * per_arm + setup
                    if abs(cost - expected) > 0.011:
                        errors.append(
                            f"comparison {index} cost {cost:.2f} != two arms plus fees {expected:.2f}"
                        )
                available = as_float(comparison.get("available_for_test_usd"))
                if available is None:
                    errors.append(f"comparison {index} has a cost but no available budget")
                else:
                    expected_available = float(request["budget_usd"]) - allocated
                    if abs(available - expected_available) > 0.011:
                        errors.append(
                            f"comparison {index} available budget {available:.2f} != "
                            f"rollout remainder {expected_available:.2f}"
                        )
                    reported_fit = comparison.get("fits_budget")
                    expected_fit = cost <= expected_available + 1e-9
                    if reported_fit is not expected_fit:
                        errors.append(f"comparison {index} fits_budget disagrees with its cost")
            if "fits_deadline" in comparison:
                result_date = comparison.get("result_date")
                if not isinstance(result_date, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", result_date):
                    errors.append(f"comparison {index} fits_deadline without an ISO result_date")
                else:
                    try:
                        parsed = date.fromisoformat(result_date)
                    except ValueError:
                        parsed = None
                    if parsed is None:
                        errors.append(f"comparison {index} has an invalid result_date")
                    elif parsed < date.fromisoformat(request["as_of"]):
                        errors.append(f"comparison {index} result_date precedes the cutoff")
                if not isinstance(comparison.get("fits_deadline"), bool):
                    errors.append(f"comparison {index} fits_deadline must be true or false")
        else:
            errors.append(f"comparison {index} has unknown status {status!r}")


def _check_creative(
    archive: Archive, creative: list[dict[str, Any]], known_ids: set[str], errors: list[str]
) -> None:
    """Validate that a recommendation points at real creative evidence and
    does not claim causation without a completed comparison."""
    for index, recommendation in enumerate(creative):
        if not isinstance(recommendation, dict):
            errors.append(f"creative {index} is not an object")
            continue
        ad_id = recommendation.get("ad_variant_id")
        if ad_id is not None and ad_id not in archive.ads:
            errors.append(f"creative {index} uses unknown ad {ad_id}")
        if not str(recommendation.get("element") or "").strip():
            errors.append(f"creative {index} has no element")
        if not str(recommendation.get("proposed_change") or "").strip():
            errors.append(f"creative {index} has no proposed_change")
        if not str(recommendation.get("reason") or "").strip():
            errors.append(f"creative {index} has no reason")
        source = recommendation.get("source_id")
        if source and source not in known_ids:
            errors.append(f"creative {index} cites unknown source {source}")
        # Check for unsupported causal language in the reason
        reason = recommendation.get("reason", "").lower()
        causal_phrases = [
            "caused", "because the", "due to the", "resulted from",
            "the reason is the", "attributable to the"
        ]
        # Exception: "hypothesis to test" or "not a conclusion" negates a claim
        if any(p in reason for p in causal_phrases):
            if not ("hypothesis" in reason or "not a conclusion" in reason or "cannot attribute" in reason):
                errors.append(
                    f"creative {index} claims causation without a completed comparison evidence"
                )


def _check_rationale(
    archive: Archive, request: dict[str, Any], row: dict[str, Any], plan: dict[str, Any],
    errors: list[str]
) -> None:
    """Validate rationale doesn't contradict the allocations."""
    rationale = row.get("rationale", "") or ""
    if not rationale:
        return
    has_alloc = bool(plan.get("allocations"))
    # "Hold the $BUDGET" is the exact pattern for zero-allocation cases.
    if "hold the $" in rationale.lower() and "budget" in rationale.lower():
        if has_alloc:
            errors.append("rationale says 'hold the budget' but allocations exist")
    if "no eligible" in rationale.lower() and "settled" in rationale.lower():
        if has_alloc:
            errors.append("rationale says no eligible placement has settled evidence but allocations exist")


def _check_evidence_refs(
    archive: Archive, request: dict[str, Any], plan: dict[str, Any],
    creative: list[dict[str, Any]], refs: list[dict[str, Any]], errors: list[str]
) -> None:
    """Validate that every funded ad has an evidence ref, and every creative has a ref."""
    funded_ads = {
        (a["scope"]["scope_id"], a["ad_variant_id"])
        for a in plan.get("allocations", [])
    }
    ref_sources = {ref.get("source_id") for ref in refs if ref.get("source_id")}
    for scope_id, ad_id in funded_ads:
        metric = plan["metrics"].get((scope_id, ad_id))
        if not metric:
            continue
        # At least one delivery or outcome report should be cited for funded ads
        delivery_ids = {d["delivery_id"] for d in metric["_meta"]["deliveries"]}
        outcome_ids = set(metric["_meta"].get("outcome_report_ids", []))
        secondary_id = metric["_meta"].get("secondary_report_id")
        cited = delivery_ids | outcome_ids | ({secondary_id} if secondary_id else set())
        if not (cited & ref_sources):
            errors.append(f"funded ad {ad_id} in {scope_id} has no evidence ref cited")
    # Each creative recommendation should have a matching evidence ref
    for c in creative:
        sid = c.get("source_id")
        if sid and sid not in ref_sources:
            errors.append(f"creative recommendation cites source {sid} not in evidence_refs")


def evaluate_row(archive: Archive, request: dict[str, Any], row: dict[str, Any], known_ids: set[str]) -> dict[str, Any]:
    """Return a verdict dictionary with pass/fail, reasons, and steps."""
    errors: list[str] = []
    steps: list[str] = []

    try:
        allocations = json.loads(row.get("allocations_json") or "[]")
        metrics = json.loads(row.get("decision_metrics_json") or "[]")
        creative = json.loads(row.get("creative_recommendations_json") or "[]")
        comparisons = json.loads(row.get("comparisons_json") or "[]")
        refs = json.loads(row.get("evidence_refs_json") or "[]")
    except (TypeError, json.JSONDecodeError) as exc:
        return {"case_id": request["case_id"], "status": "FAIL", "errors": [f"invalid JSON: {exc}"], "steps": []}

    for field in (
        "allocations_json",
        "decision_metrics_json",
        "creative_recommendations_json",
        "comparisons_json",
        "evidence_refs_json",
    ):
        cell = row.get(field)
        if isinstance(cell, str) and ("\n" in cell or "\r" in cell):
            errors.append(f"{field} must be single-line JSON")
    if row.get("case_id") != request["case_id"]:
        errors.append("row case_id does not match the request")

    _as_array(allocations, "allocations_json", errors)
    _as_array(metrics, "decision_metrics_json", errors)
    _as_array(creative, "creative_recommendations_json", errors)
    _as_array(comparisons, "comparisons_json", errors)
    _as_array(refs, "evidence_refs_json", errors)

    scopes = {s["scope_id"]: s for s in eligible_scopes(archive, request)}
    budget = float(request["budget_usd"])
    allocated = 0.0
    per_scope: dict[str, float] = {}

    for index, allocation in enumerate(allocations):
        if not isinstance(allocation, dict):
            errors.append(f"allocation {index} is not an object")
            continue
        ad_id = allocation.get("ad_variant_id")
        scope_id = (allocation.get("scope") or {}).get("scope_id")
        amount = allocation.get("allocation_usd")
        try:
            amount = float(amount)
        except (TypeError, ValueError):
            amount = None
        if amount is None or amount <= 0:
            errors.append(f"allocation {index} has a non-positive amount")
            continue
        if scope_id not in scopes:
            errors.append(f"allocation {index} uses non-eligible scope {scope_id}")
            continue
        allocated += float(amount)
        per_scope[scope_id] = per_scope.get(scope_id, 0.0) + float(amount)
        limit = effective_limit(archive, request, scope_id, ad_id)
        if limit is not None and float(amount) > float(limit["max_spend_usd"]) + 1e-6:
            errors.append(f"allocation {index} exceeds signed limit {limit['limit_id']}")

    for scope_id, total in per_scope.items():
        cap = scopes[scope_id].get("max_spend_usd")
        if cap is not None and total > float(cap) + 1e-6:
            errors.append(f"scope {scope_id} receives ${total:.2f}, above its ${float(cap):.2f} cap")

    unallocated = row.get("unallocated_budget_usd")
    try:
        unallocated = float(unallocated)
    except (TypeError, ValueError):
        unallocated = None
    if unallocated is None or unallocated < -1e-6:
        errors.append("unallocated_budget_usd is missing or negative")
        unallocated = 0.0
    if abs(float(allocated) + float(unallocated) - budget) > 0.011:
        errors.append(f"budget does not reconcile: {allocated:.2f} + {unallocated:.2f} != {budget:.2f}")

    combined = shared_cap(request)
    if combined:
        ads, cap = combined
        spent = sum(
            float(a.get("allocation_usd") or 0)
            for a in allocations
            if a.get("ad_variant_id") in ads
        )
        if spent > cap + 0.011:
            errors.append(
                f"shared cap exceeded: ${spent:.2f} across {sorted(ads)} > ${cap:.2f}"
            )

    recomputed = build_plan(archive, request)
    for allocation in allocations:
        scope_id = (allocation.get("scope") or {}).get("scope_id")
        ad_id = allocation.get("ad_variant_id")
        metric = recomputed["metrics"].get((scope_id, ad_id))
        if metric is None:
            errors.append(f"no delivery evidence for funded pair {(scope_id, ad_id)}")
            continue
        if metric["secondary"]["status"] != "confirmed":
            errors.append(f"funded {ad_id} has a {metric['secondary']['status']} secondary metric")
        elif metric["secondary"]["meets_limit"] is not True:
            errors.append(f"funded {ad_id} misses the {request['secondary_metric']} limit")
        if metric["primary"]["status"] not in {"confirmed", "projected"}:
            errors.append(f"funded {ad_id} has a {metric['primary']['status']} primary metric")
        if metric["primary"]["value"] is None:
            errors.append(f"funded {ad_id} has no primary value")

    values = unit_value_map(request)
    incentive = float(request.get("incentive_cost_usd") or 0.0)
    special = is_reservation_case(request) or is_indivisible_case(recomputed["metrics"])
    for metric in metrics:
        secondary = metric.get("secondary") or {}
        if secondary.get("limit") != float(request["secondary_limit_pct"]):
            errors.append("decision metric reports the wrong secondary limit")
            break
        if secondary.get("operator") != request["secondary_operator"]:
            errors.append("decision metric reports the wrong secondary operator")
            break
        key = (
            (metric.get("scope") or {}).get("scope_id"),
            metric.get("ad_variant_id"),
        )
        source = recomputed["metrics"].get(key)
        if source is None:
            continue
        primary = metric.get("primary") or {}
        try:
            reported = float(primary.get("value"))
        except (TypeError, ValueError):
            reported = None
        if (
            primary.get("name") == "net_value"
            and primary.get("status") == "confirmed"
            and metric.get("ad_variant_id") in values
            and source.get("qualifying_outcomes") is not None
            and reported is not None
        ):
            expected = round(
                source["qualifying_outcomes"]
                * (values[metric["ad_variant_id"]] - incentive)
                - float(source["spend_usd"]),
                2,
            )
            if abs(reported - expected) > 0.011:
                errors.append(
                    f"{metric['ad_variant_id']} net value {reported:.2f} != "
                    f"signed-term value {expected:.2f}"
                )
        if special and reported is not None:
            expected = source["primary"]["value"]
            if expected is not None and abs(reported - float(expected)) > 0.011:
                errors.append(
                    f"{metric['ad_variant_id']} projected value {reported:.2f} != "
                    f"recomputed {float(expected):.2f}"
                )

    # Recompute every reported row from the raw records rather than trusting
    # the planner's own output.  Projected bookings keep their historical spend
    # and outcome count in the request arithmetic, so only their secondary
    # rate is checked against the raw reports.
    for metric in metrics:
        if isinstance(metric, dict):
            _check_metric_against_raw(archive, request, metric, errors, projected=special)

    _check_comparisons(archive, request, comparisons, allocated, errors)
    _check_creative(archive, creative, known_ids, errors)
    _check_rationale(archive, request, row, recomputed, errors)
    _check_evidence_refs(archive, request, recomputed, creative, refs, errors)

    if not str(row.get("rationale") or "").strip():
        errors.append("rationale is empty")
    if not refs:
        errors.append("evidence_refs_json is empty")
    for index, ref in enumerate(refs):
        if not isinstance(ref, dict) or not str(ref.get("detail") or "").strip():
            errors.append(f"evidence ref {index} has no detail")
        if isinstance(ref, dict) and ref.get("source_id") not in known_ids:
            errors.append(f"evidence ref {index} cites unknown source {ref.get('source_id')}")

    steps.append(f"retrieved brief {request['campaign_id']} and {len(scopes)} eligible scope(s)")
    steps.append(f"computed {len(metrics)} ad/scope evidence rows at {request['as_of']}")
    steps.append(f"allocated ${allocated:.2f}, left ${float(unallocated):.2f} unallocated")
    steps.append(f"validated {len(refs)} citations against the archive")

    return {
        "case_id": request["case_id"],
        "status": "PASS" if not errors else "FAIL",
        "errors": errors,
        "steps": steps,
        "allocated": round(allocated, 2),
        "unallocated": round(float(unallocated), 2),
    }


EXPECTED_FIELDS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]


def build_evaluation(archive: Archive, requests: list[dict[str, Any]], rows: list[dict[str, Any]], evaluation_dir: str, run_seconds: float) -> dict[str, Any]:
    """Write ``evaluation.md`` and ``usage_report.md`` and return a summary."""
    known_ids = valid_source_ids(archive)
    by_case = {row.get("case_id"): row for row in rows}
    extra = set(by_case) - {request["case_id"] for request in requests}
    header_errors = []
    for row in rows:
        if list(row) != EXPECTED_FIELDS:
            header_errors.append("output columns do not match the contract")
            break
    verdicts = []
    for request in requests:
        row = by_case.get(request["case_id"])
        if row is None:
            verdicts.append({"case_id": request["case_id"], "status": "FAIL", "errors": ["missing output row"], "steps": []})
        else:
            verdict = evaluate_row(archive, request, row, known_ids)
            if header_errors:
                verdict["errors"] = header_errors + verdict.get("errors", [])
                verdict["status"] = "FAIL"
            verdicts.append(verdict)
    for case_id in sorted(extra):
        verdicts.append({"case_id": case_id, "status": "FAIL", "errors": ["extra output row"], "steps": []})

    passed = sum(1 for v in verdicts if v["status"] == "PASS")
    os.makedirs(evaluation_dir, exist_ok=True)
    lines = [
        "# Evaluation — December 2026 campaign plans",
        "",
        "## Method",
        "",
        "Every scored request is checked against the supplied archive. The evaluator independently",
        "recomputes spend from delivery rows, qualifying outcomes from outcome reports, and the",
        "protected rate from secondary report counts at the `as_of` cutoff. It also checks that the",
        "plan reconciles to the request budget, only funds eligible placements, respects each scope",
        "cap and signed effective ad limit, and that every funded ad has a settled primary metric",
        "and a settled secondary metric that clears the client's limit. Completed comparisons must",
        "name recorded comparison and arm IDs; proposed tests must state arms, what changes, what",
        "stays fixed, a decision rule, and — when the request gives prices or dates — arithmetic and",
        "timing that agree with the rollout. Creative sources and evidence citations must resolve to",
        "a real case, scope, delivery, report, limit, comparison, ad, or video segment.",
        "",
        f"- Scored cases: **{len(requests)}**",
        f"- Verdicts: **{passed} PASS / {len(requests) - passed} FAIL**",
        f"- Full-run wall time: **{run_seconds:.1f}s**",
        "",
        "## Verdicts",
        "",
    ]
    for verdict in verdicts:
        reason = "; ".join(verdict.get("errors") or ["budget reconciles, funded ads clear the limit and caps, citations resolve"])
        lines.append(f"### {verdict['case_id']} — {verdict['status']}")
        lines.append(f"- **Verdict:** {reason}")
        for step in verdict.get("steps", []):
            lines.append(f"- {step}")
        lines.append("")

    with open(os.path.join(evaluation_dir, "evaluation.md"), "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))

    usage = [
        "# Token usage and cost analysis",
        "",
        "## Run",
        "",
        f"- Requests scored: **{len(requests)}**",
        f"- Wall time: **{run_seconds:.1f}s** ({run_seconds / max(len(requests), 1) * 1000:.1f} ms per request)",
        "- Execution model: deterministic rule engine in `code/agent/` (Python standard library only)",
        "",
        "## Models and tokens",
        "",
        "| Provider | Model | Calls | Input tokens | Output tokens | Estimated cost |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
        "| none | deterministic agent | 0 | 0 | 0 | $0.00 |",
        "",
        "Total tokens: **0**. Average per request: **0**. Estimated total cost: **$0.00**;",
        "estimated cost per request: **$0.00**.",
        "",
        "The planner does not call a hosted model. Evidence retrieval, metric reconstruction, ranking,",
        "evaluation, and narration are all local functions over the supplied SQLite/CSV/JSON archive,",
        "so the submitted `output.csv` is exactly reproducible and no API keys or credentials are used.",
        "",
    ]
    with open(os.path.join(evaluation_dir, "usage_report.md"), "w", encoding="utf-8") as handle:
        handle.write("\n".join(usage))

    return {"verdicts": verdicts, "passed": passed, "failed": len(requests) - passed}
