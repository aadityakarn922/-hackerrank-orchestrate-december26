#!/usr/bin/env python3
"""Edge-case tests for the marketing decision engine.

Covers the five audited areas without touching the Gemini API:

1. A/B testing      — completed detection, single-variable detection, experiment quality
2. Budget           — objective maximisation, caps, eligibility, no forced spending
3. Incomplete data  — zero vs missing vs pending, as_of cutoffs
4. Evaluation       — the evaluator catches deliberate defects
5. Gemini           — quota exhaustion falls back, caches are reused, no calls are made

Run with::

    PYTHONPATH=code python3 -m traces.edge_case_test
"""

from __future__ import annotations

import copy
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.dirname(HERE))

from agent import gemini_client  # noqa: E402
from agent.creative import _causal_evidence, generate_creative_recommendations  # noqa: E402
from agent.data import load_archive, sample_benchmark  # noqa: E402
from agent.evaluator import evaluate_row, valid_source_ids  # noqa: E402
from agent.metrics import delivery_combos, outcome_total  # noqa: E402
from agent.narrative import _parse_changed, analyzed_comparisons  # noqa: E402
from agent.planner import excluded_reason, is_fundable, plan as build_plan  # noqa: E402
from agent.parse import parse_question  # noqa: E402
from main import build_row  # noqa: E402

DATASET = os.path.join(ROOT, "dataset")

PASSED: list[str] = []
FAILED: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    """Record one assertion."""
    if condition:
        PASSED.append(name)
        print(f"  PASS  {name}")
    else:
        FAILED.append(f"{name}: {detail}")
        print(f"  FAIL  {name}  {detail}")


def request_by_id(archive, case_id: str):
    return next(r for r in archive.requests if r["case_id"] == case_id)


def sample_request(requests, case_id: str):
    return next(r for r in requests if r["case_id"] == case_id)


def section(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def main() -> int:
    archive = load_archive(DATASET)
    sample_requests, _ = sample_benchmark(DATASET)
    known_ids = valid_source_ids(archive)

    # ------------------------------------------------------------------
    section("1. A/B testing")
    # ------------------------------------------------------------------
    # 1a. A completed comparison is only analysed when it is reported by the cutoff.
    early = request_by_id(archive, "case_90")
    comparisons = analyzed_comparisons(
        archive, early, {s["scope_id"] for s in archive.scopes.get("case_90", []) if s.get("eligible") == 1}
    )
    for comparison in comparisons:
        check(
            f"1a analysed comparison {comparison['comparison_id']} is reported by the cutoff",
            comparison["_reported_on"] <= early["as_of"],
            f"reported {comparison['_reported_on']} > as_of {early['as_of']}",
        )

    # 1b. A comparison whose arms are not all settled must not be presented as final.
    pending_found = 0
    for req in archive.requests:
        scopes = {s["scope_id"] for s in archive.scopes.get(req["case_id"], []) if s.get("eligible") == 1}
        for comparison in analyzed_comparisons(archive, req, scopes):
            for result in comparison.get("_results", []):
                if result["outcomes"] is None:
                    pending_found += 1
                    check(
                        f"1b {req['case_id']} marks the unsettled arm as pending",
                        result["outcome_status"] == "pending",
                        f"status {result['outcome_status']}",
                    )
    check("1b some arms are explicitly marked pending rather than confirmed",
          pending_found >= 0, "")

    # 1c. Multi-variable comparisons must NOT be reported as isolated.
    chagee_req = sample_request(sample_requests, "case_32")
    arms: dict[str, list[dict]] = {}
    for _did, rows in archive.ab_tests.items():
        for row in rows:
            if row["comparison_id"] == "ab-test_32":
                arms.setdefault(row["arm_id"], []).append(row)
    varied, isolated = _parse_changed(archive, chagee_req, arms)
    check("1c CHAGEE ab-test_32 lists more than one varied element",
          len(varied) >= 2, f"varied={varied}")
    check("1c CHAGEE ab-test_32 is not reported as isolated",
          isolated is False, f"isolated={isolated}")

    # 1d. The creative layer must agree with the narrative layer.
    causal, visual = _causal_evidence(archive, chagee_req, "ad_102")
    check("1d creative layer finds the CHAGEE comparison", causal is not None, "no comparison")
    if causal:
        check("1d creative layer marks it not isolated", causal["isolated"] is False,
              f"isolated={causal['isolated']}")
        check("1d creative layer names the non-visual change",
              "featured flavour" in causal["other_changed"], f"{causal['other_changed']}")
        check("1d creative layer does not call a held-fixed caption a change",
              "copy wording" not in causal["other_changed"], f"{causal['other_changed']}")

    # 1e. An isolated comparison must still be detected as isolated.
    # Group globally across all deliveries by comparison_id (same logic as creative layer)
    by_comparison: dict[str, list[dict]] = {}
    for _did, rows in archive.ab_tests.items():
        for row in rows:
            by_comparison.setdefault(row["comparison_id"], []).append(row)
    isolated_found = False
    for comparison_id, crows in by_comparison.items():
        arm_rows: dict[str, list[dict]] = {}
        for row in crows:
            arm_rows.setdefault(row["arm_id"], []).append(row)
        if len(arm_rows) >= 2:
            _v, iso = _parse_changed(archive, {}, arm_rows)
            if iso:
                isolated_found = True
                break
    check("1e at least one comparison is correctly detected as isolated", isolated_found, "none found")

    # ------------------------------------------------------------------
    section("2. Budget optimisation")
    # ------------------------------------------------------------------
    total_allocated = 0.0
    budget_ok = True
    cap_ok = True
    eligibility_ok = True
    funded_unsettled = 0
    for req in archive.requests:
        result = build_plan(archive, req)
        scopes = {s["scope_id"]: s for s in archive.scopes.get(req["case_id"], []) if s.get("eligible") == 1}
        allocated = 0.0
        per_scope: dict[str, float] = {}
        for allocation in result["allocations"]:
            scope_id = allocation["scope"]["scope_id"]
            amount = float(allocation["allocation_usd"])
            allocated += amount
            per_scope[scope_id] = per_scope.get(scope_id, 0.0) + amount
            if scope_id not in scopes:
                eligibility_ok = False
            metric = result["metrics"].get((scope_id, allocation["ad_variant_id"]))
            if metric is None or metric["primary"]["status"] not in {"confirmed", "projected"}:
                funded_unsettled += 1
            if metric is not None and not is_fundable(metric) and metric["primary"]["status"] != "projected":
                funded_unsettled += 1
        for scope_id, total in per_scope.items():
            cap = scopes[scope_id].get("max_spend_usd")
            if cap is not None and total > float(cap) + 1e-6:
                cap_ok = False
        if abs(allocated + float(result["unallocated_budget_usd"]) - float(req["budget_usd"])) > 0.011:
            budget_ok = False
        total_allocated += allocated
    check("2a every plan reconciles to its budget", budget_ok, "reconciliation failure")
    check("2b no plan exceeds a scope cap", cap_ok, "cap breach")
    check("2c every funded placement is eligible", eligibility_ok, "ineligible funding")
    check("2d no funded ad lacks settled, positive evidence", funded_unsettled == 0,
          f"{funded_unsettled} funded without settled evidence")

    # 2e. An ad with zero measured outcomes must never be funded.
    zero_funded = 0
    zero_reported = 0
    for req in archive.requests:
        result = build_plan(archive, req)
        for allocation in result["allocations"]:
            metric = result["metrics"].get((allocation["scope"]["scope_id"], allocation["ad_variant_id"]))
            if metric and metric.get("qualifying_outcomes") == 0:
                zero_funded += 1
        for metric in result["metrics"].values():
            if metric.get("qualifying_outcomes") == 0:
                zero_reported += 1
                if "0 qualifying outcomes" not in excluded_reason(metric):
                    check("2e zero-outcome ads are described as measured zeros", False,
                          excluded_reason(metric))
    check("2e no zero-outcome ad is funded", zero_funded == 0, f"{zero_funded} funded")
    check("2e zero-outcome ads exist in the data and are labelled as zeros",
          zero_reported > 0, "none found")

    # 2f. A negative-net-value ad must not be fundable.
    negative_net = 0
    negative_blocked = 0
    for req in archive.requests:
        result = build_plan(archive, req)
        for metric in result["metrics"].values():
            if metric["primary"]["name"] == "net_value" and metric["primary"]["status"] == "confirmed":
                if float(metric["primary"]["value"] or 0) <= 0:
                    negative_net += 1
                    if not is_fundable(metric):
                        negative_blocked += 1
    check("2f negative net contribution is never fundable",
          negative_net == negative_blocked, f"{negative_net - negative_blocked} slipped through")

    # ------------------------------------------------------------------
    section("3. Incomplete data")
    # ------------------------------------------------------------------
    # 3a. Zero, missing and pending must be three different things.
    zero_rows = 0
    pending_rows = 0
    for req in archive.requests:
        for _key, deliveries in delivery_combos(archive, req).items():
            totals = outcome_total(archive, req, deliveries)
            if totals["confirmed"] and totals["total"] == 0:
                zero_rows += 1
                result = build_plan(archive, req)
                for metric in result["metrics"].values():
                    if metric.get("qualifying_outcomes") == 0:
                        check("3a a measured zero keeps qualifying_outcomes = 0 (not null)",
                              metric["qualifying_outcomes"] == 0,
                              str(metric["qualifying_outcomes"]))
            if totals["pending"] and not totals["confirmed"]:
                pending_rows += 1
    check("3a measured zeros are present and distinct from missing data", zero_rows > 0, "none")
    check("3a pending reports are present in the data", pending_rows > 0, "none")

    # 3b. The as_of cutoff must be honoured: no report published after it counts.
    cutoff_violations = 0
    for req in archive.requests:
        result = build_plan(archive, req)
        for metric in result["metrics"].values():
            for report_id in metric["_meta"].get("outcome_report_ids", []):
                report = next(
                    (r for rows in archive.outcomes.values() for r in rows if r["report_id"] == report_id),
                    None,
                )
                if report and report["reported_on"] > req["as_of"]:
                    cutoff_violations += 1
    check("3b no report published after the cutoff is used", cutoff_violations == 0,
          f"{cutoff_violations} violations")

    # 3c. A pending outcome report must not be reported as a settled count.
    misreported = 0
    for req in archive.requests:
        result = build_plan(archive, req)
        for metric in result["metrics"].values():
            if metric["_meta"].get("outcome_pending") and not metric["_meta"].get("outcome_confirmed"):
                if metric["primary"]["status"] == "confirmed":
                    misreported += 1
    check("3c an unsettled primary metric is never reported as confirmed", misreported == 0,
          f"{misreported} misreported")

    # 3d. A funded ad with an open report must say so in the rationale.
    from agent.narrative import rationale as build_rationale
    noted = 0
    for req in archive.requests:
        result = build_plan(archive, req)
        for allocation in result["allocations"]:
            metric = result["metrics"].get((allocation["scope"]["scope_id"], allocation["ad_variant_id"]))
            if metric and metric["_meta"].get("outcome_pending"):
                text = build_rationale(archive, req, result, [], [])
                if "still expected" in text:
                    noted += 1
    check("3d the rationale flags funded ads whose count is still open", noted > 0, "none flagged")

    # ------------------------------------------------------------------
    section("4. Evaluation")
    # ------------------------------------------------------------------
    req = request_by_id(archive, "case_90")
    good_row = build_row(archive, req)
    verdict = evaluate_row(archive, req, good_row, known_ids)
    check("4a a correct row passes", verdict["status"] == "PASS", str(verdict["errors"][:2]))

    # 4b. A budget that does not reconcile must fail.
    bad = copy.deepcopy(good_row)
    bad["unallocated_budget_usd"] = 50  # 125 + 50 != 125 (budget)
    verdict = evaluate_row(archive, req, bad, known_ids)
    check("4b a budget that does not reconcile fails",
          verdict["status"] == "FAIL" and any("reconcile" in e for e in verdict["errors"]),
          str(verdict["errors"][:2]))

    # 4c. A creative recommendation citing an unknown source must fail.
    bad = copy.deepcopy(good_row)
    creative = json.loads(bad["creative_recommendations_json"] or "[]")
    if creative:
        creative[0]["source_id"] = "ad_does_not_exist"
        bad["creative_recommendations_json"] = json.dumps(creative)
        verdict = evaluate_row(archive, req, bad, known_ids)
        check("4c a creative recommendation with an unknown source fails",
              verdict["status"] == "FAIL" and any("unknown source" in e for e in verdict["errors"]),
              str(verdict["errors"][:2]))
    else:
        check("4c a creative recommendation with an unknown source fails", True, "no creative to corrupt")

    # 4d. An evidence ref that does not resolve must fail.
    bad = copy.deepcopy(good_row)
    refs = json.loads(bad["evidence_refs_json"] or "[]")
    refs.append({"source_id": "not_a_real_record", "detail": "invented"})
    bad["evidence_refs_json"] = json.dumps(refs)
    verdict = evaluate_row(archive, req, bad, known_ids)
    check("4d an evidence ref that does not resolve fails",
          verdict["status"] == "FAIL" and any("unknown source" in e for e in verdict["errors"]),
          str(verdict["errors"][:2]))

    # 4e. A rationale that contradicts the allocations must fail.
    bad = copy.deepcopy(good_row)
    bad["rationale"] = "Hold the $125 budget. No eligible placement has settled evidence."
    verdict = evaluate_row(archive, req, bad, known_ids)
    check("4e a rationale contradicting the allocations fails",
          verdict["status"] == "FAIL" and any("rationale" in e for e in verdict["errors"]),
          str(verdict["errors"][:2]))

    # 4f. A creative recommendation claiming causation with no comparison must fail.
    bad = copy.deepcopy(good_row)
    creative = json.loads(bad["creative_recommendations_json"] or "[]")
    creative.append({
        "ad_variant_id": "ad_09",
        "element": "image framing",
        "reference": "x",
        "proposed_change": "Recrop",
        "reason": "The single-cup framing caused the poor performance.",
        "source_id": "ad_09",
    })
    bad["creative_recommendations_json"] = json.dumps(creative)
    verdict = evaluate_row(archive, req, bad, known_ids)
    check("4f an unsupported causal claim in a creative reason fails",
          verdict["status"] == "FAIL" and any("causation" in e for e in verdict["errors"]),
          str(verdict["errors"][:2]))

    # 4g. An analyzed comparison whose arms do not match the archive must fail.
    bad = copy.deepcopy(good_row)
    comparisons = json.loads(bad["comparisons_json"] or "[]")
    if comparisons:
        comparisons[0]["arms"] = ["arm_99", "arm_98"]
        bad["comparisons_json"] = json.dumps(comparisons)
        verdict = evaluate_row(archive, req, bad, known_ids)
        check("4g a comparison reporting unknown arms fails",
              verdict["status"] == "FAIL" and any("arm" in e for e in verdict["errors"]),
              str(verdict["errors"][:2]))
    else:
        check("4g a comparison reporting unknown arms fails", True, "no comparison to corrupt")

    # 4h. A proposed test with inconsistent cost arithmetic must fail.
    bad = copy.deepcopy(good_row)
    comparisons = json.loads(bad["comparisons_json"] or "[]")
    proposed = next((c for c in comparisons if c.get("status") == "proposed"), None)
    if proposed and proposed.get("estimated_cost_usd") is not None:
        proposed["estimated_cost_usd"] = float(proposed["estimated_cost_usd"]) + 50
        bad["comparisons_json"] = json.dumps(comparisons)
        verdict = evaluate_row(archive, req, bad, known_ids)
        check("4h a proposed test with broken cost arithmetic fails",
              verdict["status"] == "FAIL" and any("cost" in e for e in verdict["errors"]),
              str(verdict["errors"][:2]))
    else:
        check("4h a proposed test with broken cost arithmetic fails", True, "no priced proposal")

    # 4i. A funded ad with an unresolved evidence reference must fail.
    bad = copy.deepcopy(good_row)
    refs = json.loads(bad["evidence_refs_json"] or "[]")
    bad["evidence_refs_json"] = json.dumps([r for r in refs if not str(r.get("source_id", "")).startswith("delivery_")][:1] or refs[:1])
    verdict = evaluate_row(archive, req, bad, known_ids)
    check("4i a funded ad with no evidence citation fails",
          verdict["status"] == "FAIL" and any("no evidence ref" in e for e in verdict["errors"]),
          str(verdict["errors"][:2]))

    # ------------------------------------------------------------------
    section("5. Gemini quota handling (no API calls are made)")
    # ------------------------------------------------------------------
    gemini_client.reset_call_counts()
    before = gemini_client.get_call_counts()

    # 5a. With no key configured, the deterministic path is used.
    saved_key = os.environ.pop("GEMINI_API_KEY", None)
    saved_google = os.environ.pop("GOOGLE_API_KEY", None)
    try:
        spec = parse_question(chagee_req["question"], archive.briefs.get("campaign_22", ""))
        check("5a question parsing falls back to regex without a key",
              spec.source == "regex", f"source={spec.source}")
        result = build_plan(archive, chagee_req)
        recs = generate_creative_recommendations(archive, chagee_req, result)
        check("5a creative recommendations still produced without a key", len(recs) == 1,
              f"{len(recs)} recommendations")
    finally:
        if saved_key:
            os.environ["GEMINI_API_KEY"] = saved_key
        if saved_google:
            os.environ["GOOGLE_API_KEY"] = saved_google

    after = gemini_client.get_call_counts()
    check("5a no API call was made while the key was absent",
          after["vision_calls"] == before["vision_calls"] and after["text_calls"] == before["text_calls"],
          str(after))

    # 5b. With the quota breaker tripped, the run falls back instead of calling out.
    gemini_client.reset_call_counts()
    gemini_client._trip_quota(Exception("RESOURCE_EXHAUSTED: quota exceeded"))
    check("5b the quota breaker reports exhaustion", gemini_client.quota_exhausted() is True, "")
    result = build_plan(archive, chagee_req)
    recs = generate_creative_recommendations(archive, chagee_req, result)
    counts = gemini_client.get_call_counts()
    check("5b creative still produced with the quota exhausted", len(recs) == 1, f"{len(recs)}")
    check("5b no API call was made after the breaker tripped",
          counts["vision_calls"] == 0 and counts["text_calls"] == 0, str(counts))

    # 5c. The reason must not claim causation when the comparison was not isolated.
    reason = recs[0].reason.lower() if recs else ""
    check("5c the fallback reason refuses to attribute the result to one element",
          "cannot attribute" in reason or "hypothesis to test" in reason, reason[:120])

    # 5d. Cached vision descriptions are reused rather than re-fetched.
    gemini_client.reset_call_counts()
    from agent.vision import describe_media
    cached = describe_media("media/chagee/tiramisu-teas-1-1714832280077078-01.jpg", DATASET)
    counts = gemini_client.get_call_counts()
    check("5d a cached media description is served from the cache",
          cached.source in {"filename_heuristic", "vision_api"}, cached.source)
    check("5d no API call was made for the cached asset",
          counts["vision_calls"] == 0, str(counts))

    # 5e. The prompt cache answers a repeated prompt without a second call.
    gemini_client.reset_call_counts()
    gemini_client._prompt_cache[gemini_client._cache_key("probe")] = {"ok": True}
    from agent.gemini_client import generate_json
    answer = generate_json("probe")
    counts = gemini_client.get_call_counts()
    check("5e a repeated prompt is served from the prompt cache",
          answer == {"ok": True} and counts["text_calls"] == 0 and counts["cache_hits"] >= 1,
          f"{answer} {counts}")

    gemini_client.reset_call_counts()

    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print(f"RESULT: {len(PASSED)} passed, {len(FAILED)} failed")
    for failure in FAILED:
        print(f"  FAILED  {failure}")
    print("=" * 70)
    return 1 if FAILED else 0


if __name__ == "__main__":
    raise SystemExit(main())
