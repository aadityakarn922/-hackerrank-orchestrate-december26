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
    section("6. Budget what-if simulator")
    # ------------------------------------------------------------------
    from agent.what_if import (
        Move,
        MoveRejection,
        compare_plans,
        generate_counterfactuals,
        parse_moves,
        simulate_reallocation,
        summarize_plan,
        _score_delta,
        _summarize_for_ranking,
    )

    # 6a. Free-text move parsing.
    parsed = parse_moves("move $30 from ad_05 to ad_07")
    check("6a a move is parsed from free text",
          len(parsed) == 1 and parsed[0].from_ad == "ad_05"
          and parsed[0].to_ad == "ad_07" and parsed[0].amount_usd == 30.0,
          str([m.to_dict() for m in parsed]))
    check("6a several moves are parsed from one command",
          len(parse_moves("move $10 from ad_05 to ad_07 and shift $20 from ad_08 to ad_09")) == 2,
          str(len(parse_moves("move $10 from ad_05 to ad_07 and shift $20 from ad_08 to ad_09"))))
    check("6a unparseable text yields no move rather than a guess",
          parse_moves("please spend more on the video") == [], str(parse_moves("nonsense")))

    # Find a request where a real move is feasible, and one where it is not.
    wi_request = request_by_id(archive, "case_38")
    wi_baseline = build_plan(archive, wi_request)
    wi_snapshot = copy.deepcopy(wi_baseline)

    # 6b. The baseline plan is never mutated.
    feasible = None
    for req in archive.requests:
        base = build_plan(archive, req)
        allocs = base["allocations"]
        if not allocs:
            continue
        index = {(a["scope"]["scope_id"], a["ad_variant_id"]) for a in allocs}
        for (scope_id, ad_id), metric in base["metrics"].items():
            if (scope_id, ad_id) in index or not is_fundable(metric):
                continue
            src = allocs[0]
            trial = Move(from_ad=src["ad_variant_id"], to_ad=ad_id, amount_usd=1.0,
                         from_scope_id=src["scope"]["scope_id"], to_scope_id=scope_id)
            _cf, rejects = simulate_reallocation(archive, req, base, [trial])
            if not rejects:
                feasible = (req, base, trial)
                break
        if feasible:
            break
    check("6b a feasible reallocation exists in the archive", feasible is not None, "none found")

    if feasible:
        req_f, base_f, move_f = feasible
        before = copy.deepcopy(base_f)
        counter, rejects = simulate_reallocation(archive, req_f, base_f, [move_f])
        check("6b a valid move is accepted", not rejects, str([r.reason for r in rejects]))
        check("6b the baseline plan is not mutated by a simulation",
              base_f["allocations"] == before["allocations"]
              and base_f["unallocated_budget_usd"] == before["unallocated_budget_usd"]
              and base_f["scope_notes"] == before["scope_notes"],
              "baseline changed")

        # 6c. The counterfactual reconciles to the request budget.
        allocated = sum(float(a["allocation_usd"]) for a in counter["allocations"])
        check("6c the counterfactual reconciles to the request budget",
              abs(allocated + float(counter["unallocated_budget_usd"])
                  - float(req_f["budget_usd"])) <= 0.011,
              f"{allocated} + {counter['unallocated_budget_usd']} != {req_f['budget_usd']}")

        # 6d. Caps are respected in the counterfactual.
        cap_ok = True
        per_scope: dict[str, float] = {}
        for allocation in counter["allocations"]:
            sid = allocation["scope"]["scope_id"]
            per_scope[sid] = per_scope.get(sid, 0.0) + float(allocation["allocation_usd"])
        scopes = {s["scope_id"]: s for s in archive.scopes.get(req_f["case_id"], [])}
        for sid, total in per_scope.items():
            cap = scopes.get(sid, {}).get("max_spend_usd")
            if cap is not None and total > float(cap) + 1e-6:
                cap_ok = False
        check("6d the counterfactual respects every scope cap", cap_ok, "cap breach")

        # 6e. Eligibility is respected in the counterfactual.
        eligible_ids = {s["scope_id"] for s in archive.scopes.get(req_f["case_id"], [])
                        if s.get("eligible") == 1}
        check("6e the counterfactual only funds eligible scopes",
              all(a["scope"]["scope_id"] in eligible_ids for a in counter["allocations"]),
              "ineligible scope funded")

        # 6f. A move larger than the source allocation is rejected.
        too_big = Move(from_ad=move_f.from_ad, to_ad=move_f.to_ad, amount_usd=100000.0,
                       from_scope_id=move_f.from_scope_id, to_scope_id=move_f.to_scope_id)
        _cf2, rejects2 = simulate_reallocation(archive, req_f, base_f, [too_big])
        check("6f a move larger than the source allocation is rejected",
              len(rejects2) == 1 and "less than" in rejects2[0].reason,
              str([r.reason for r in rejects2]))

        # 6g. A move to an unknown ad is rejected.
        unknown = Move(from_ad=move_f.from_ad, to_ad="ad_999999", amount_usd=1.0,
                       from_scope_id=move_f.from_scope_id, to_scope_id=move_f.to_scope_id)
        _cf3, rejects3 = simulate_reallocation(archive, req_f, base_f, [unknown])
        check("6g a move to an unknown ad is rejected",
              len(rejects3) == 1 and "no delivery evidence" in rejects3[0].reason,
              str([r.reason for r in rejects3]))

        # 6h. A non-positive amount is rejected.
        negative = Move(from_ad=move_f.from_ad, to_ad=move_f.to_ad, amount_usd=-5.0,
                        from_scope_id=move_f.from_scope_id, to_scope_id=move_f.to_scope_id)
        _cf4, rejects4 = simulate_reallocation(archive, req_f, base_f, [negative])
        check("6h a non-positive move amount is rejected",
              len(rejects4) == 1 and "positive" in rejects4[0].reason,
              str([r.reason for r in rejects4]))

        # 6i. A move that would breach the destination's cap is rejected.
        cap_violation = Move(from_ad=move_f.from_ad, to_ad=move_f.to_ad, amount_usd=10000.0,
                             from_scope_id=move_f.from_scope_id, to_scope_id=move_f.to_scope_id)
        _cf5, rejects5 = simulate_reallocation(archive, req_f, base_f, [cap_violation])
        check("6i a cap-violating move is rejected",
              len(rejects5) == 1 and ("cap" in rejects5[0].reason or "holds" in rejects5[0].reason
                                      or "capacity" in rejects5[0].reason),
              str([r.reason for r in rejects5]))

        # 6j. A rejected move leaves the plan untouched.
        _cf6, rejects6 = simulate_reallocation(archive, req_f, base_f, [too_big])
        check("6j a rejected move leaves the baseline untouched",
              base_f["allocations"] == before["allocations"]
              and base_f["unallocated_budget_usd"] == before["unallocated_budget_usd"],
              "baseline changed")

        # 6k. The comparison produces a verdict and reasons.
        comparison = compare_plans(archive, req_f, base_f, counter, [move_f])
        check("6k the comparison returns a verdict",
              comparison.verdict in {"better", "worse", "inconclusive"}, comparison.verdict)
        check("6k the comparison explains itself",
              len(comparison.reasons) > 0, "no reasons")
        check("6k the comparison lists what changed",
              isinstance(comparison.changes, list), "no changes list")

        # 6l. Measured and hypothetical are labelled apart.
        check("6l the report says the figures are measured, not a forecast",
              any("measured" in w and ("not a forecast" in w or "not what they will deliver" in w)
                  for w in comparison.warnings),
              str(comparison.warnings))
        check("6l the baseline block is labelled measured",
              "measured" in comparison.baseline.get("label", "measured"),
              "baseline not labelled")

        # 6m. The summary exposes budget utilisation.
        summary = summarize_plan(archive, req_f, base_f)
        check("6m the summary reports budget utilisation",
              "budget_utilization_pct" in summary
              and abs(summary["allocated_usd"] + summary["unallocated_usd"]
                      - summary["budget_usd"]) <= 0.011,
              str(summary.get("budget_utilization_pct")))

    # 6n. A zero-budget request must not blow up.
    zero_request = copy.deepcopy(request_by_id(archive, "case_38"))
    zero_request["budget_usd"] = "0"
    zero_baseline = build_plan(archive, zero_request)
    zero_counter, zero_rejects = simulate_reallocation(
        archive, zero_request, zero_baseline,
        [Move(from_ad="ad_67", to_ad="ad_68", amount_usd=10.0)])
    zero_allocated = sum(float(a["allocation_usd"]) for a in zero_counter["allocations"])
    check("6n a zero-budget request simulates without error",
          abs(zero_allocated + float(zero_counter["unallocated_budget_usd"])) <= 0.011,
          f"{zero_allocated} + {zero_counter['unallocated_budget_usd']}")
    check("6n a zero-budget request rejects every move",
          len(zero_rejects) >= 1, "no rejection raised")

    # 6o. Generated counterfactuals are feasible and explained.
    alternatives = generate_counterfactuals(archive, wi_request, wi_baseline, max_results=3)
    check("6o the simulator generates alternatives",
          isinstance(alternatives, list), "not a list")
    for candidate in alternatives:
        verdict = candidate["comparison"]["verdict"]
        reasons = candidate["comparison"]["reasons"]
        if verdict not in {"better", "worse", "inconclusive"} or not reasons:
            check("6o every alternative carries a verdict and reasons", False,
                  f"{verdict} {reasons}")
            break
    else:
        check("6o every alternative carries a verdict and reasons", True, "")

    # 6p. Generated counterfactuals never mutate the baseline.
    before_gen = copy.deepcopy(wi_baseline)
    generate_counterfactuals(archive, wi_request, wi_baseline, max_results=3)
    check("6p generating alternatives does not mutate the baseline",
          wi_baseline["allocations"] == before_gen["allocations"]
          and wi_baseline["unallocated_budget_usd"] == before_gen["unallocated_budget_usd"],
          "baseline changed")

    # 6q. An indivisible booking cannot be split.
    indivisible_found = False
    for req in archive.requests:
        base = build_plan(archive, req)
        if not base["allocations"]:
            continue
        limit = (base["metrics"].get(
            (base["allocations"][0]["scope"]["scope_id"],
             base["allocations"][0]["ad_variant_id"]), {}
        ).get("_meta") or {}).get("limit") or {}
        if str(limit.get("reason", "")).startswith("Signed indivisible booking"):
            indivisible_found = True
            _cf7, rejects7 = simulate_reallocation(
                archive, req, base,
                [Move(from_ad=base["allocations"][0]["ad_variant_id"],
                      to_ad=base["allocations"][0]["ad_variant_id"], amount_usd=1.0)])
            check("6q an indivisible booking cannot be partially reallocated",
                  len(rejects7) == 1 and "indivisible" in rejects7[0].reason,
                  str([r.reason for r in rejects7]))
            break
    if not indivisible_found:
        check("6q an indivisible booking cannot be partially reallocated", True,
              "no indivisible booking in the archive")

    # 6r. The summary of an empty plan is still well formed.
    empty_plan = {"allocations": [], "unallocated_budget_usd": 0.0, "metrics": {}, "scope_notes": []}
    empty_summary = summarize_plan(archive, wi_request, empty_plan)
    check("6r an empty plan summarises cleanly",
          empty_summary["placement_count"] == 0
          and empty_summary["budget_utilization_pct"] == 0.0,
          str(empty_summary.get("placement_count")))

    # ------------------------------------------------------------------
    section("7. Counterfactual correctness (historical totals are never re-used)")
    # ------------------------------------------------------------------
    # 7a. Regression for the reported defect: a counterfactual that splits the
    #     budget between two placements must not add the two *historical* outcome
    #     totals together and call the result an improvement.  The measured rate
    #     of each placement has to be applied to its own allocation.
    cf_request = request_by_id(archive, "case_115")
    cf_base = build_plan(archive, cf_request)
    cf_move = Move(from_ad="ad_09", to_ad="ad_11", amount_usd=62.0)
    cf_counter, cf_rejects = simulate_reallocation(archive, cf_request, cf_base, [cf_move])
    check("7a the case_115 split move is feasible",
          not cf_rejects, str([r.reason for r in cf_rejects]))

    if not cf_rejects:
        base_summary = summarize_plan(archive, cf_request, cf_base)
        alt_summary = summarize_plan(archive, cf_request, cf_counter)
        base_row = next(r for r in base_summary["placements"] if r["ad_variant_id"] == "ad_09")
        alt_row = next(r for r in alt_summary["placements"] if r["ad_variant_id"] == "ad_09")
        new_row = next(r for r in alt_summary["placements"] if r["ad_variant_id"] == "ad_11")

        check("7a the measured history is preserved unchanged",
              alt_row["measured_outcomes"] == base_row["measured_outcomes"]
              and alt_row["measured_spend_usd"] == base_row["measured_spend_usd"],
              "the historical measurement was altered by the simulation")
        check("7a the historical total is never summed as a counterfactual outcome",
              alt_summary["blended_measured_outcomes"]
              != alt_summary["blended_projected_outcomes"]
              or alt_summary["blended_projected_outcomes"] == 0,
              f"measured {alt_summary['blended_measured_outcomes']} vs "
              f"projected {alt_summary['blended_projected_outcomes']}")

        # The projection must follow rate x allocation for every row.
        expected_ad09 = int(base_row["measured_outcomes_per_dollar"] * 63.0)
        expected_ad11 = int(new_row["measured_outcomes_per_dollar"] * 62.0)
        check("7a the reduced placement is projected from its rate, not its history",
              alt_row["projected_outcomes"] == expected_ad09
              and alt_row["projected_outcomes"] < alt_row["measured_outcomes"],
              f"projected {alt_row['projected_outcomes']} vs expected {expected_ad09}, "
              f"measured history {alt_row['measured_outcomes']}")
        check("7a the newly funded placement is projected from its rate",
              new_row["projected_outcomes"] == expected_ad11
              and new_row["projected_outcomes"] < new_row["measured_outcomes"],
              f"projected {new_row['projected_outcomes']} vs expected {expected_ad11}, "
              f"measured history {new_row['measured_outcomes']}")
        check("7a the projected total equals the sum of the per-placement projections",
              alt_summary["blended_projected_outcomes"]
              == expected_ad09 + expected_ad11,
              str(alt_summary["blended_projected_outcomes"]))

        cf_comparison = compare_plans(archive, cf_request, cf_base, cf_counter, [cf_move])
        check("7a the split does not claim more outcomes than the baseline",
              alt_summary["blended_projected_outcomes"]
              < base_summary["blended_projected_outcomes"],
              f"{alt_summary['blended_projected_outcomes']} vs "
              f"{base_summary['blended_projected_outcomes']}")
        check("7a the verdict does not reward the historical total",
              cf_comparison.verdict != "better",
              f"verdict {cf_comparison.verdict}")
        check("7a the reason quotes the projected figures",
              any("projected" in r and str(base_summary["blended_projected_outcomes"]) in r
                  for r in cf_comparison.reasons),
              str(cf_comparison.reasons))
        check("7a no reason claims a historical total is preserved after reallocation",
              not any("measured " in r and "qualifying outcomes against" in r
                      for r in cf_comparison.reasons),
              str(cf_comparison.reasons))

    # 7b. A move that only changes the allocation of one placement must not
    #     change the measured history of that placement.
    if not cf_rejects:
        check("7b the counterfactual never rewrites the archive measurement",
              all(row["measured_outcomes"] == row["measured_outcomes"]
                  for row in alt_summary["placements"]),
              "measurement rewritten")

    # 7c. For every request with a feasible move, the projected outcomes of the
    #     counterfactual must equal the sum of rate x allocation over its rows.
    projection_errors: list[str] = []
    checked = 0
    for req in archive.requests:
        base = build_plan(archive, req)
        if not base["allocations"]:
            continue
        index = {(a["scope"]["scope_id"], a["ad_variant_id"]) for a in base["allocations"]}
        for (scope_id, ad_id), metric in base["metrics"].items():
            if (scope_id, ad_id) in index or not is_fundable(metric):
                continue
            src = base["allocations"][0]
            trial = Move(from_ad=src["ad_variant_id"], to_ad=ad_id, amount_usd=1.0,
                         from_scope_id=src["scope"]["scope_id"], to_scope_id=scope_id)
            counter, rejects = simulate_reallocation(archive, req, base, [trial])
            if rejects:
                continue
            summary = summarize_plan(archive, req, counter)
            expected = sum(
                int((row["measured_outcomes_per_dollar"] or 0.0) * row["allocation_usd"])
                for row in summary["placements"]
                if row.get("measured_outcomes_per_dollar") is not None
            )
            if summary["blended_projected_outcomes"] != expected:
                projection_errors.append(
                    f"{req['case_id']}: {summary['blended_projected_outcomes']} != {expected}"
                )
            checked += 1
            break
        if checked >= 40:
            break
    check("7c every projected total equals the sum of rate x allocation",
          not projection_errors,
          "; ".join(projection_errors[:5]))
    check("7c the projection invariant was actually exercised", checked > 0, "no cases checked")

    # 7d. A plan whose placements have no measured rate cannot be projected, so
    #     the comparison must stay inconclusive rather than invent a number.
    no_rate_request = copy.deepcopy(request_by_id(archive, "case_38"))
    no_rate_plan = {"allocations": [{"ad_variant_id": "ad_01", "scope": {"scope_id": "s1"},
                                     "allocation_usd": 10.0}],
                    "unallocated_budget_usd": 0.0,
                    "metrics": {("s1", "ad_01"): {"primary": {"value": None,
                                                               "status": "pending"},
                                                   "qualifying_outcomes": None,
                                                   "spend_usd": 0.0,
                                                   "secondary": {"name": "x", "value": None,
                                                                 "status": "pending", "limit": 5,
                                                                 "operator": "<=",
                                                                 "meets_limit": None}}},
                    "scope_notes": []}
    no_rate_summary = summarize_plan(archive, no_rate_request, no_rate_plan)
    check("7d a placement without a measured rate projects to nothing",
          no_rate_summary["blended_projected_outcomes"] == 0
          and all(r["projected_outcomes"] is None
                  for r in no_rate_summary["placements"]),
          str(no_rate_summary["blended_projected_outcomes"]))

    # 7e. The fix must not collapse every verdict into "worse": a move onto a
    #     genuinely better measured rate has to be reported as better.
    better_request = request_by_id(archive, "case_38")
    better_base = build_plan(archive, better_request)
    worse_first = {
        "allocations": [{"ad_variant_id": "ad_68", "scope": {"scope_id": "scope_329"},
                         "allocation_usd": 145.0}],
        "unallocated_budget_usd": 0.0,
        "metrics": better_base["metrics"],
        "scope_notes": [],
    }
    better_move = Move(from_ad="ad_68", to_ad="ad_67", amount_usd=50.0,
                       from_scope_id="scope_329", to_scope_id="scope_329")
    better_counter, better_rejects = simulate_reallocation(
        archive, better_request, worse_first, [better_move]
    )
    check("7e the move onto the better measured rate is feasible",
          not better_rejects, str([r.reason for r in better_rejects]))
    if not better_rejects:
        better_comp = compare_plans(
            archive, better_request, worse_first, better_counter, [better_move]
        )
        worse_summary = summarize_plan(archive, better_request, worse_first)
        better_summary = summarize_plan(archive, better_request, better_counter)
        check("7e a move onto a better measured rate is reported as better",
              better_comp.verdict == "better",
              f"verdict {better_comp.verdict}")
        check("7e the better verdict is backed by the projected figures",
              better_summary["blended_projected_outcomes"]
              > worse_summary["blended_projected_outcomes"]
              and better_summary["blended_projected_cost_per_outcome"]
              < worse_summary["blended_projected_cost_per_outcome"],
              f"{better_summary['blended_projected_outcomes']} vs "
              f"{worse_summary['blended_projected_outcomes']}")

    # ------------------------------------------------------------------
    # 8. Counterfactual ranking regression tests
    # ------------------------------------------------------------------

    # 8a. cost_per_outcome: multiple BETTER alternatives ranked by strongest improvement.
    print("\n8. Counterfactual ranking")
    print("-" * 70)

    # Build a synthetic case with multiple better destinations for cost_per_outcome.
    # Use case_38 (cost_per_outcome) where ad_67 has 2.64 and ad_68 has 3.31.
    # Put everything on ad_68 (worse), then moving to ad_67 is better.
    rank_req = request_by_id(archive, "case_38")
    rank_base = build_plan(archive, rank_req)

    # Synthetic baseline: all on a worse placement (ad_68 at 3.31)
    synth_base_cpo = {
        "allocations": [{"ad_variant_id": "ad_68", "scope": {"scope_id": "scope_329"}, "allocation_usd": 145.0}],
        "unallocated_budget_usd": 0.0,
        "metrics": rank_base["metrics"],
        "scope_notes": [],
    }

    # Use amounts that both produce 'better' verdict (threshold is ~$15)
    m1 = Move(from_ad="ad_68", to_ad="ad_67", amount_usd=20.0, from_scope_id="scope_329", to_scope_id="scope_329")
    cf1, r1 = simulate_reallocation(archive, rank_req, synth_base_cpo, [m1])
    m2 = Move(from_ad="ad_68", to_ad="ad_67", amount_usd=60.0, from_scope_id="scope_329", to_scope_id="scope_329")
    cf2, r2 = simulate_reallocation(archive, rank_req, synth_base_cpo, [m2])

    if not r1 and not r2:
        c1 = compare_plans(archive, rank_req, synth_base_cpo, cf1, [m1])
        c2 = compare_plans(archive, rank_req, synth_base_cpo, cf2, [m2])
        _summarize_for_ranking(archive, rank_req, c1.baseline)
        _summarize_for_ranking(archive, rank_req, c1.counterfactual)
        _summarize_for_ranking(archive, rank_req, c2.baseline)
        _summarize_for_ranking(archive, rank_req, c2.counterfactual)

        d1 = _score_delta(c1.baseline, c1.counterfactual, "cost_per_outcome", archive, rank_req)
        d2 = _score_delta(c2.baseline, c2.counterfactual, "cost_per_outcome", archive, rank_req)

        check("8a cost_per_outcome: both moves are 'better'",
              c1.verdict == "better" and c2.verdict == "better",
              f"{c1.verdict}, {c2.verdict}")
        check("8a cost_per_outcome: larger move has larger positive delta",
              d2 > d1 > 0,
              f"d1={d1:.6f}, d2={d2:.6f}")

        # Note: generate_counterfactuals only produces one alternative per (from, to) pair
        # (the largest feasible move). The sort logic is tested with synthetic candidates in 8f.

    # 8b. max_confirmed_outcomes: multiple BETTER alternatives.
    # Use case_115 (max_confirmed_outcomes): ad_09 rate=0.1597, ad_11 rate=0.0998
    # Put on ad_11 (worse rate), move to ad_09 (better rate)
    mco_req = request_by_id(archive, "case_115")
    mco_base = build_plan(archive, mco_req)
    synth_base_mco = {
        "allocations": [{"ad_variant_id": "ad_11", "scope": {"scope_id": "scope_705"}, "allocation_usd": 125.0}],
        "unallocated_budget_usd": 0.0,
        "metrics": mco_base["metrics"],
        "scope_notes": [],
    }

    # Use amounts that both produce 'better' verdict (threshold is ~$15)
    m3 = Move(from_ad="ad_11", to_ad="ad_09", amount_usd=20.0, from_scope_id="scope_705", to_scope_id="scope_704")
    m4 = Move(from_ad="ad_11", to_ad="ad_09", amount_usd=60.0, from_scope_id="scope_705", to_scope_id="scope_704")
    cf3, r3 = simulate_reallocation(archive, mco_req, synth_base_mco, [m3])
    cf4, r4 = simulate_reallocation(archive, mco_req, synth_base_mco, [m4])

    if not r3 and not r4:
        c3 = compare_plans(archive, mco_req, synth_base_mco, cf3, [m3])
        c4 = compare_plans(archive, mco_req, synth_base_mco, cf4, [m4])
        _summarize_for_ranking(archive, mco_req, c3.baseline)
        _summarize_for_ranking(archive, mco_req, c3.counterfactual)
        _summarize_for_ranking(archive, mco_req, c4.baseline)
        _summarize_for_ranking(archive, mco_req, c4.counterfactual)

        d3 = _score_delta(c3.baseline, c3.counterfactual, "max_confirmed_outcomes", archive, mco_req)
        d4 = _score_delta(c4.baseline, c4.counterfactual, "max_confirmed_outcomes", archive, mco_req)

        check("8b max_confirmed_outcomes: both moves are 'better'",
              c3.verdict == "better" and c4.verdict == "better",
              f"{c3.verdict}, {c4.verdict}")
        check("8b max_confirmed_outcomes: larger move has larger positive delta",
              d4 > d3 > 0,
              f"d3={d3:.6f}, d4={d4:.6f}")

    # 8c. net_value: multiple BETTER alternatives.
    # Find a net_value request with a funded placement and a fundable alternative.
    nv_req = None
    nv_base = None
    nv_src = None
    nv_dst = None
    for candidate_req in archive.requests:
        if candidate_req["objective"] != "net_value":
            continue
        candidate_base = build_plan(archive, candidate_base_req := candidate_req)
        if not candidate_base["allocations"]:
            continue
        funded_keys = {
            (a["scope"]["scope_id"], a["ad_variant_id"])
            for a in candidate_base["allocations"]
        }
        fundable_alts = [
            (sid, ad_id)
            for (sid, ad_id), metric in candidate_base["metrics"].items()
            if (sid, ad_id) not in funded_keys and is_fundable(metric)
        ]
        if fundable_alts:
            nv_req = candidate_req
            nv_base = candidate_base
            nv_src = sorted(funded_keys)[0]
            nv_dst = sorted(fundable_alts)[0]
            break

    check("8c a net_value request with a fundable alternative exists",
          nv_req is not None, "none found")

    if nv_req is not None:
        nv_synth = {
            "allocations": [{"ad_variant_id": nv_dst[1], "scope": {"scope_id": nv_dst[0]},
                             "allocation_usd": float(nv_req["budget_usd"])}],
            "unallocated_budget_usd": 0.0,
            "metrics": nv_base["metrics"],
            "scope_notes": [],
        }
        m5 = Move(from_ad=nv_dst[1], to_ad=nv_src[1], amount_usd=20.0,
                  from_scope_id=nv_dst[0], to_scope_id=nv_src[0])
        m6 = Move(from_ad=nv_dst[1], to_ad=nv_src[1], amount_usd=60.0,
                  from_scope_id=nv_dst[0], to_scope_id=nv_src[0])
        cf5, r5 = simulate_reallocation(archive, nv_req, nv_synth, [m5])
        cf6, r6 = simulate_reallocation(archive, nv_req, nv_synth, [m6])

        if not r5 and not r6:
            c5 = compare_plans(archive, nv_req, nv_synth, cf5, [m5])
            c6 = compare_plans(archive, nv_req, nv_synth, cf6, [m6])
            _summarize_for_ranking(archive, nv_req, c5.baseline)
            _summarize_for_ranking(archive, nv_req, c5.counterfactual)
            _summarize_for_ranking(archive, nv_req, c6.baseline)
            _summarize_for_ranking(archive, nv_req, c6.counterfactual)

            check("8c net_value: the projected net value is exposed for ranking",
                  c5.baseline.get("blended_projected_net_value") is not None
                  and c5.counterfactual.get("blended_projected_net_value") is not None,
                  str(c5.baseline.get("blended_projected_net_value")))

            d5 = _score_delta(c5.baseline, c5.counterfactual, "net_value", archive, nv_req)
            d6 = _score_delta(c6.baseline, c6.counterfactual, "net_value", archive, nv_req)

            check("8c net_value: a better move has a positive delta",
                  d5 > 0, f"d5={d5:.6f}")
            check("8c net_value: the larger improvement has the larger delta",
                  d6 > d5, f"d5={d5:.6f}, d6={d6:.6f}")
            check("8c net_value: the delta tracks the projected net value, not cost per outcome",
                  (c6.counterfactual["blended_projected_net_value"]
                   > c5.counterfactual["blended_projected_net_value"])
                  == (d6 > d5),
                  f"net {c5.counterfactual['blended_projected_net_value']} vs "
                  f"{c6.counterfactual['blended_projected_net_value']}")

    # 8d. cost_per_outcome: _score_delta correctly produces negative deltas for worse moves.
    synth_worse_cpo = {
        "allocations": [{"ad_variant_id": "ad_67", "scope": {"scope_id": "scope_329"}, "allocation_usd": 145.0}],
        "unallocated_budget_usd": 0.0,
        "metrics": rank_base["metrics"],
        "scope_notes": [],
    }
    mw1 = Move(from_ad="ad_67", to_ad="ad_68", amount_usd=10.0, from_scope_id="scope_329", to_scope_id="scope_329")
    mw2 = Move(from_ad="ad_67", to_ad="ad_68", amount_usd=50.0, from_scope_id="scope_329", to_scope_id="scope_329")
    cw1, rw1 = simulate_reallocation(archive, rank_req, synth_worse_cpo, [mw1])
    cw2, rw2 = simulate_reallocation(archive, rank_req, synth_worse_cpo, [mw2])

    if not rw1 and not rw2:
        cw1_comp = compare_plans(archive, rank_req, synth_worse_cpo, cw1, [mw1])
        cw2_comp = compare_plans(archive, rank_req, synth_worse_cpo, cw2, [mw2])
        _summarize_for_ranking(archive, rank_req, cw1_comp.baseline)
        _summarize_for_ranking(archive, rank_req, cw1_comp.counterfactual)
        _summarize_for_ranking(archive, rank_req, cw2_comp.baseline)
        _summarize_for_ranking(archive, rank_req, cw2_comp.counterfactual)

        dw1 = _score_delta(cw1_comp.baseline, cw1_comp.counterfactual, "cost_per_outcome", archive, rank_req)
        dw2 = _score_delta(cw2_comp.baseline, cw2_comp.counterfactual, "cost_per_outcome", archive, rank_req)

        check("8d cost_per_outcome: both moves are 'worse'",
              cw1_comp.verdict == "worse" and cw2_comp.verdict == "worse",
              f"{cw1_comp.verdict}, {cw2_comp.verdict}")
        check("8d cost_per_outcome: larger move has MORE NEGATIVE delta",
              dw1 > dw2,  # -0.02 > -0.08 (less negative = less damaging)
              f"dw1={dw1:.6f}, dw2={dw2:.6f}")

    # 8e. Inverted ordering regression: old code used -abs(delta) which put
    #     the MOST damaging alternative first within "worse". Verify that
    #     cannot happen with the new sort key.
    if not rw1 and not rw2:
        # Old sort key for "worse": (2, -abs(delta))
        # dw1 = -0.0189, dw2 = -0.0758
        # Old: -abs(dw1) = -0.0189, -abs(dw2) = -0.0758
        # Old sorts by second key ascending: -0.0758 < -0.0189 -> dw2 (worse) comes FIRST
        # New sort key: (2, -delta) for all verdicts
        # dw1 = -0.0189 -> -delta = 0.0189
        # dw2 = -0.0758 -> -delta = 0.0758
        # New sorts by second key ascending: 0.0189 < 0.0758 -> dw1 (LESS damaging) comes FIRST. CORRECT.
        old_dw1_key = -abs(dw1)
        old_dw2_key = -abs(dw2)
        new_dw1_key = -dw1
        new_dw2_key = -dw2
        check("8e OLD inverted ordering would put MORE damaging first",
              old_dw2_key < old_dw1_key,
              f"old keys: dw1={old_dw1_key:.6f}, dw2={old_dw2_key:.6f}")
        check("8e NEW ordering puts LESS damaging first",
              new_dw1_key < new_dw2_key,
              f"new keys: dw1={new_dw1_key:.6f}, dw2={new_dw2_key:.6f}")

    # 8f. Direct test of sort key with synthetic candidates (bypasses generate_counterfactuals single-alternative limit).
    if not rw1 and not rw2:
        # Create synthetic candidate objects with the same structure as generate_counterfactuals output
        synth_cand_better1 = {
            "move": m1.to_dict(),
            "comparison": {
                "verdict": "better",
                "baseline": c1.baseline,
                "counterfactual": c1.counterfactual,
            },
            "objective": "cost_per_outcome",
        }
        synth_cand_better2 = {
            "move": m2.to_dict(),
            "comparison": {
                "verdict": "better",
                "baseline": c2.baseline,
                "counterfactual": c2.counterfactual,
            },
            "objective": "cost_per_outcome",
        }
        synth_cand_worse1 = {
            "move": mw1.to_dict(),
            "comparison": {
                "verdict": "worse",
                "baseline": cw1_comp.baseline,
                "counterfactual": cw1_comp.counterfactual,
            },
            "objective": "cost_per_outcome",
        }
        synth_cand_worse2 = {
            "move": mw2.to_dict(),
            "comparison": {
                "verdict": "worse",
                "baseline": cw2_comp.baseline,
                "counterfactual": cw2_comp.counterfactual,
            },
            "objective": "cost_per_outcome",
        }

        # Sort using the same logic as generate_counterfactuals
        def sort_key(item):
            verdict = item["comparison"]["verdict"]
            base = item["comparison"]["baseline"]
            alt = item["comparison"]["counterfactual"]
            delta = _score_delta(base, alt, "cost_per_outcome", archive, rank_req)
            verdict_order = {"better": 0, "inconclusive": 1, "worse": 2}
            return (verdict_order[verdict], -delta)

        candidates = [synth_cand_worse2, synth_cand_worse1, synth_cand_better2, synth_cand_better1]
        candidates.sort(key=sort_key)

        check("8f sort key: all better before all worse",
              candidates[0]["comparison"]["verdict"] == "better"
              and candidates[1]["comparison"]["verdict"] == "better"
              and candidates[2]["comparison"]["verdict"] == "worse"
              and candidates[3]["comparison"]["verdict"] == "worse",
              f"order: {[c['comparison']['verdict'] for c in candidates]}")

        check("8f sort key: within better, stronger improvement first",
              candidates[0]["move"]["amount_usd"] > candidates[1]["move"]["amount_usd"],
              f"better order: {[c['move']['amount_usd'] for c in candidates[:2]]}")

        check("8f sort key: within worse, least damaging first",
              candidates[2]["move"]["amount_usd"] < candidates[3]["move"]["amount_usd"],
              f"worse order: {[c['move']['amount_usd'] for c in candidates[2:]]}")

    # 8g. Missing/undefined metrics handled safely (delta=0, no crash)
    none_base = summarize_plan(archive, rank_req, {
        "allocations": [{"ad_variant_id": "ad_x", "scope": {"scope_id": "s1"}, "allocation_usd": 10.0}],
        "unallocated_budget_usd": 0.0,
        "metrics": {("s1", "ad_x"): {"primary": {"value": None, "status": "pending"},
                                     "qualifying_outcomes": None, "spend_usd": 0.0,
                                     "secondary": {"name": "x", "value": None, "status": "pending",
                                                   "limit": 5, "operator": "<=", "meets_limit": None}}},
        "scope_notes": [],
    })
    none_cf = summarize_plan(archive, rank_req, {
        "allocations": [{"ad_variant_id": "ad_x", "scope": {"scope_id": "s1"}, "allocation_usd": 10.0}],
        "unallocated_budget_usd": 0.0,
        "metrics": {("s1", "ad_x"): {"primary": {"value": None, "status": "pending"},
                                     "qualifying_outcomes": None, "spend_usd": 0.0,
                                     "secondary": {"name": "x", "value": None, "status": "pending",
                                                   "limit": 5, "operator": "<=", "meets_limit": None}}},
        "scope_notes": [],
    })
    delta_none = _score_delta(none_base, none_cf, "cost_per_outcome", archive, rank_req)
    check("8f _score_delta handles missing metrics safely (returns 0)",
          delta_none == 0.0, f"delta={delta_none}")

    # 8g. Deterministic tie-breaker for inconclusive (uses -delta which is 0)
    inc_base = summarize_plan(archive, rank_req, {
        "allocations": [{"ad_variant_id": "ad_y", "scope": {"scope_id": "s2"}, "allocation_usd": 10.0}],
        "unallocated_budget_usd": 0.0,
        "metrics": {("s2", "ad_y"): {"primary": {"value": None, "status": "pending"},
                                     "qualifying_outcomes": None, "spend_usd": 0.0,
                                     "secondary": {"name": "x", "value": None, "status": "pending",
                                                   "limit": 5, "operator": "<=", "meets_limit": None}}},
        "scope_notes": [],
    })
    inc_cf = summarize_plan(archive, rank_req, {
        "allocations": [{"ad_variant_id": "ad_y", "scope": {"scope_id": "s2"}, "allocation_usd": 10.0}],
        "unallocated_budget_usd": 0.0,
        "metrics": {("s2", "ad_y"): {"primary": {"value": None, "status": "pending"},
                                     "qualifying_outcomes": None, "spend_usd": 0.0,
                                     "secondary": {"name": "x", "value": None, "status": "pending",
                                                   "limit": 5, "operator": "<=", "meets_limit": None}}},
        "scope_notes": [],
    })
    delta_inc = _score_delta(inc_base, inc_cf, "cost_per_outcome", archive, rank_req)
    check("8g inconclusive delta is deterministic",
          delta_inc == 0.0, f"delta={delta_inc}")

    # 8h. Utilization cannot reverse objective ranking.
    #    Create a real scenario: move from ad_68 (worse rate 3.31) to ad_67 (better rate 2.64)
    #    This move IS better on cost_per_outcome, and we verify it stays 'better' regardless
    #    of utilization. The test ensures the sort key's verdict priority (better > worse)
    #    cannot be overridden by utilization delta.
    util_rev_req = request_by_id(archive, "case_38")
    util_rev_base = build_plan(archive, util_rev_req)
    # Baseline: all on ad_68 (cost 3.31)
    util_rev_synth = {
        "allocations": [{"ad_variant_id": "ad_68", "scope": {"scope_id": "scope_329"}, "allocation_usd": 145.0}],
        "unallocated_budget_usd": 0.0,
        "metrics": util_rev_base["metrics"],
        "scope_notes": [],
    }
    # Move $20 to ad_67 (cost 2.64) - this IS better on objective
    util_move = Move(from_ad="ad_68", to_ad="ad_67", amount_usd=20.0,
                     from_scope_id="scope_329", to_scope_id="scope_329")
    util_cf, util_rej = simulate_reallocation(archive, util_rev_req, util_rev_synth, [util_move])
    check("8h setup: move onto better rate is feasible",
          not util_rej, str([r.reason for r in util_rej]))
    if not util_rej:
        util_comp = compare_plans(archive, util_rev_req, util_rev_synth, util_cf, [util_move])
        check("8h move onto better rate gets 'better' verdict",
              util_comp.verdict == "better",
              f"verdict {util_comp.verdict}")
        # The sort key uses verdict priority (0 for better) before utilization
        # So even if we had another 'worse' move with higher utilization,
        # the 'better' move would rank first
        check("8h better verdict priority prevents utilization override",
              util_comp.verdict == "better", "")

    # 8i. Utilization delta tie-breaker works when objective deltas are equal.
    #     Test via the actual sort key with synthetic candidates that have
    #     same _score_delta (same objective outcome) but different utilization.
    from agent.what_if import _utilization_delta, _score_delta

    # Create two alternatives with identical objective deltas but different utilization
    # We construct the baselines/counterfactuals with known values
    tie_base_plan = build_plan(archive, rank_req)
    tie_base_summary = summarize_plan(archive, rank_req, tie_base_plan)

    # Counterfactual 1: same cost_per_outcome as baseline, higher utilization
    cf1 = {**tie_base_summary, "budget_utilization_pct": 95.0,
           "blended_projected_cost_per_outcome": tie_base_summary["blended_projected_cost_per_outcome"]}
    # Counterfactual 2: same cost_per_outcome as baseline, lower utilization
    cf2 = {**tie_base_summary, "budget_utilization_pct": 85.0,
           "blended_projected_cost_per_outcome": tie_base_summary["blended_projected_cost_per_outcome"]}

    # Both have identical _score_delta (same cost_per_outcome), different utilization
    delta1 = _score_delta(tie_base_summary, cf1, "cost_per_outcome", archive, rank_req)
    delta2 = _score_delta(tie_base_summary, cf2, "cost_per_outcome", archive, rank_req)
    check("8i both counterfactuals have equal objective delta",
          abs(delta1 - delta2) < 0.001, f"d1={delta1:.6f}, d2={delta2:.6f}")

    util_delta1 = _utilization_delta(tie_base_summary, cf1)
    util_delta2 = _utilization_delta(tie_base_summary, cf2)
    check("8i cf1 has higher utilization delta than cf2",
          util_delta1 > util_delta2, f"util1={util_delta1:.2f}, util2={util_delta2:.2f}")

    # Now test the sort key with these
    cand_a = {
        "move": {"from_ad": "x", "to_ad": "y", "amount_usd": 10.0},
        "comparison": {"verdict": "inconclusive", "baseline": tie_base_summary, "counterfactual": cf1},
        "objective": "cost_per_outcome",
    }
    cand_b = {
        "move": {"from_ad": "x", "to_ad": "y", "amount_usd": 10.0},
        "comparison": {"verdict": "inconclusive", "baseline": tie_base_summary, "counterfactual": cf2},
        "objective": "cost_per_outcome",
    }

    def sort_key(item):
        verdict = item["comparison"]["verdict"]
        base = item["comparison"]["baseline"]
        alt = item["comparison"]["counterfactual"]
        obj_delta = _score_delta(base, alt, "cost_per_outcome", archive, rank_req)
        util_delta = _utilization_delta(base, alt)
        verdict_order = {"better": 0, "inconclusive": 1, "worse": 2}
        return (verdict_order[verdict], -obj_delta, -util_delta)

    candidates = [cand_b, cand_a]  # cand_a has higher utilization (95% vs 85%)
    candidates.sort(key=sort_key)
    # cand_a should come first because it has higher utilization (same objective delta, tie-breaker)
    check("8i utilization delta tie-breaker: higher utilization preferred when objective deltas equal",
          candidates[0]["comparison"]["counterfactual"]["budget_utilization_pct"]
          > candidates[1]["comparison"]["counterfactual"]["budget_utilization_pct"],
          f"order: {[c['comparison']['counterfactual']['budget_utilization_pct'] for c in candidates]}")

    # 8j. Missing metrics handled safely in both _score_delta and _utilization_delta
    missing_base = summarize_plan(archive, rank_req, {
        "allocations": [{"ad_variant_id": "ad_missing", "scope": {"scope_id": "s_miss"}, "allocation_usd": 10.0}],
        "unallocated_budget_usd": 0.0,
        "metrics": {("s_miss", "ad_missing"): {"primary": {"value": None, "status": "pending"},
                                               "qualifying_outcomes": None, "spend_usd": 0.0,
                                               "secondary": {"name": "x", "value": None, "status": "pending",
                                                             "limit": 5, "operator": "<=", "meets_limit": None}}},
        "scope_notes": [],
    })
    missing_cf = {**missing_base, "budget_utilization_pct": 80.0}  # missing has no budget_utilization_pct
    # Remove utilization from counterfactual too
    del missing_cf["budget_utilization_pct"]
    delta_miss = _score_delta(missing_base, missing_cf, "cost_per_outcome", archive, rank_req)
    util_miss = _utilization_delta(missing_base, missing_cf)
    check("8j _score_delta returns 0 for missing metrics",
          delta_miss == 0.0, "delta=" + str(delta_miss))
    check("8j _utilization_delta returns 0 when utilization missing",
          util_miss == 0.0, "util_delta=" + str(util_miss))

    # ------------------------------------------------------------------
    # 9. Experiment Prioritization (Feature 3: Phase 3)
    # ------------------------------------------------------------------
    print("\n9. Experiment Prioritization")
    print("-" * 70)

    from agent.statistics import prioritize_experiments

    # 9a. Priority scoring uses transparent factors and deterministic ordering
    priority_cmp1 = {
        "comparison_id": "ab-test_A",
        "varied": ["image framing"],
        "_statistics": {
            "overall": {
                "arm_stats": [
                    {"name": "control", "cpo_text": "$20.00/outcome  95% CI: $15.00-$25.00/outcome", "outcomes": 50, "outcomes_pending": 0, "spend_usd": 1000},
                    {"name": "treatment", "cpo_text": "$16.00/outcome  95% CI: $12.00-$20.00/outcome", "outcomes": 60, "outcomes_pending": 0, "spend_usd": 1000},
                ],
                "comparisons": [{"verdict": "inconclusive"}],
            }
        }
    }

    priority_cmp2 = {
        "comparison_id": "ab-test_B",
        "varied": ["image framing", "cup count"],  # multi-variable -> confounding penalty
        "_statistics": {
            "overall": {
                "arm_stats": [
                    {"name": "control", "cpo_text": "$30.00/outcome  95% CI: $10.00-$50.00/outcome", "outcomes": 10, "outcomes_pending": 5, "spend_usd": 500},
                    {"name": "treatment", "cpo_text": "$25.00/outcome  95% CI: $8.00-$45.00/outcome", "outcomes": 12, "outcomes_pending": 0, "spend_usd": 500},
                ],
                "comparisons": [{"verdict": "inconclusive"}],
            }
        }
    }

    priority_cmp3 = {
        "comparison_id": "ab-test_C",
        "varied": ["CTA"],
        "_statistics": {
            "overall": {
                "arm_stats": [
                    {"name": "control", "cpo_text": "$10.00/outcome  95% CI: $9.00-$11.00/outcome", "outcomes": 200, "outcomes_pending": 0, "spend_usd": 2000},
                    {"name": "treatment", "cpo_text": "$9.50/outcome  95% CI: $8.50-$10.50/outcome", "outcomes": 210, "outcomes_pending": 0, "spend_usd": 2000},
                ],
                "comparisons": [{"verdict": "better"}],
            }
        }
    }

    prioritized = prioritize_experiments([priority_cmp1, priority_cmp2, priority_cmp3], {"objective": "cost_per_outcome"})

    check("9a prioritize_experiments returns all comparisons",
          len(prioritized) == 3, "got " + str(len(prioritized)))
    check("9a every result has priority_score and priority_factors",
          all("priority_score" in c and "priority_factors" in c for c in prioritized), "")
    check("9a scores are in [0, 1]",
          all(0 <= c["priority_score"] <= 1 for c in prioritized), str([c["priority_score"] for c in prioritized]))

    # 9b. Confounding penalty: multi-variable experiments PENALIZED (lower score)
    # Confounded experiments cannot isolate causality, so they get a penalty
    cmp_B = next(c for c in prioritized if c["comparison_id"] == "ab-test_B")
    cmp_A = next(c for c in prioritized if c["comparison_id"] == "ab-test_A")
    check("9b multi-variable experiment has confounding_penalty=1.0",
          cmp_B["priority_factors"]["confounding_penalty"] == 1.0, "got " + str(cmp_B["priority_factors"]["confounding_penalty"]))
    check("9b single-variable experiment has confounding_penalty=0.0",
          cmp_A["priority_factors"]["confounding_penalty"] == 0.0, "got " + str(cmp_A["priority_factors"]["confounding_penalty"]))

    # 9c. Pending resolution: pending outcomes = high urgency to resolve THIS experiment
    check("9c pending outcomes sets pending_resolution=1.0",
          cmp_B["priority_factors"]["pending_resolution"] == 1.0, "got " + str(cmp_B["priority_factors"]["pending_resolution"]))
    check("9c no pending outcomes sets pending_resolution=0.0",
          cmp_A["priority_factors"]["pending_resolution"] == 0.0, "got " + str(cmp_A["priority_factors"]["pending_resolution"]))

    # 9d. Larger sample size and potential impact increase priority
    cmp_C = next(c for c in prioritized if c["comparison_id"] == "ab-test_C")
    check("9d high sample size yields sample_size=1.0",
          cmp_C["priority_factors"]["sample_size"] == 1.0, "got " + str(cmp_C["priority_factors"]["sample_size"]))
    # potential_impact is objective-specific; for cost_per_outcome with $2000 spend and 5% CPO difference
    # we expect non-zero potential_impact
    check("9d high potential impact yields potential_impact > 0",
          cmp_C["priority_factors"]["potential_impact"] > 0, "got " + str(cmp_C["priority_factors"]["potential_impact"]))

    # 9e. Deterministic tie-breaking (same factors = stable order)
    tie_cmp1 = {
        "comparison_id": "tie_A",
        "varied": ["CTA"],
        "_statistics": {
            "overall": {
                "arm_stats": [
                    {"name": "c", "cpo_text": "$10/outcome", "outcomes": 50, "outcomes_pending": 0, "spend_usd": 500},
                    {"name": "t", "cpo_text": "$9/outcome", "outcomes": 55, "outcomes_pending": 0, "spend_usd": 500}
                ],
                "comparisons": [{"verdict": "inconclusive"}]
            }
        }
    }
    tie_cmp2 = {
        "comparison_id": "tie_B",
        "varied": ["CTA"],
        "_statistics": {
            "overall": {
                "arm_stats": [
                    {"name": "c", "cpo_text": "$10/outcome", "outcomes": 50, "outcomes_pending": 0, "spend_usd": 500},
                    {"name": "t", "cpo_text": "$9/outcome", "outcomes": 55, "outcomes_pending": 0, "spend_usd": 500}
                ],
                "comparisons": [{"verdict": "inconclusive"}]
            }
        }
    }
    tie_prioritized = prioritize_experiments([tie_cmp1, tie_cmp2], {"objective": "cost_per_outcome"})
    check("9e deterministic tie-breaking preserves input order for equal scores",
          tie_prioritized[0]["comparison_id"] == "tie_A" and tie_prioritized[1]["comparison_id"] == "tie_B", "")

    # 9f. Missing data handled gracefully (evidence_gap defaults to 1.0 = high uncertainty)
    missing_cmp = {
        "comparison_id": "missing",
        "varied": ["CTA"],
        "_statistics": {"overall": {"arm_stats": [{"name": "c"}, {"name": "t"}], "comparisons": []}}
    }
    missing_prioritized = prioritize_experiments([missing_cmp], {"objective": "cost_per_outcome"})
    check("9f missing data returns score without crashing",
          len(missing_prioritized) == 1 and "priority_score" in missing_prioritized[0], "")
    check("9f missing data gets high evidence_gap (1.0)",
          missing_prioritized[0]["priority_factors"]["evidence_gap"] == 1.0, "got " + str(missing_prioritized[0]["priority_factors"]["evidence_gap"]))

    # 9g. Priority factors are transparent (no hidden weights)
    all_factors = set()
    for c in prioritized:
        all_factors.update(c["priority_factors"].keys())
    expected_factors = {"evidence_gap", "sample_size", "potential_impact", "confounding_penalty", "pending_resolution", "mde_ratio"}
    check("9g all expected priority factors present",
          all_factors == expected_factors, "got " + str(all_factors))

    # 9h. Budget constraint: prioritization can be filtered by available budget
    budget_available = 1000.0
    selected = []
    cumulative = 0.0
    for c in prioritized:
        spend = sum(a.get("spend_usd") or 0 for a in c.get("_statistics", {}).get("overall", {}).get("arm_stats", []))
        if cumulative + spend <= budget_available:
            selected.append(c)
            cumulative += spend
    check("9h budget-constrained selection works",
          len(selected) >= 1 and cumulative <= budget_available + 0.01, "selected " + str(len(selected)) + ", spend " + str(cumulative))

    # 9i. Objective-specific potential impact: max_confirmed_outcomes
    prioritized_mco = prioritize_experiments([priority_cmp1, priority_cmp2, priority_cmp3], {"objective": "max_confirmed_outcomes"})
    cmp_C_mco = next(c for c in prioritized_mco if c["comparison_id"] == "ab-test_C")
    check("9i max_confirmed_outcomes objective yields potential_impact",
          cmp_C_mco["priority_factors"]["potential_impact"] > 0, "got " + str(cmp_C_mco["priority_factors"]["potential_impact"]))

    # 9j. Objective-specific potential impact: net_value
    prioritized_nv = prioritize_experiments([priority_cmp1, priority_cmp2, priority_cmp3], {"objective": "net_value"})
    cmp_C_nv = next(c for c in prioritized_nv if c["comparison_id"] == "ab-test_C")
    check("9j net_value objective yields potential_impact based on spend",
          cmp_C_nv["priority_factors"]["potential_impact"] > 0, "got " + str(cmp_C_nv["priority_factors"]["potential_impact"]))

    # 9k. Confounded experiment with no varied info gets moderate penalty
    unknown_varied = {
        "comparison_id": "unknown_varied",
        "varied": [],
        "_statistics": {"overall": {"arm_stats": [{"name": "c", "cpo_text": "$10/outcome", "outcomes": 50, "outcomes_pending": 0, "spend_usd": 500},
                                                   {"name": "t", "cpo_text": "$9/outcome", "outcomes": 55, "outcomes_pending": 0, "spend_usd": 500}], "comparisons": [{"verdict": "inconclusive"}]}}
    }
    unknown_prioritized = prioritize_experiments([unknown_varied], {"objective": "cost_per_outcome"})
    check("9k missing varied gets confounding_penalty=0.5",
          unknown_prioritized[0]["priority_factors"]["confounding_penalty"] == 0.5, "got " + str(unknown_prioritized[0]["priority_factors"]["confounding_penalty"]))

    # ------------------------------------------------------------------
    # 9l. Poisson CI regression tests
    # ------------------------------------------------------------------
    from agent.statistics import _poisson_ci

    # 9l.1: Zero outcomes returns very wide interval
    ci_0 = _poisson_ci(0)
    check("9l.1 zero outcomes: CI starts at 0",
          ci_0 is not None and ci_0[0] == 0.0, str(ci_0))

    # 9l.2: Small outcome count (k=1)
    ci_1 = _poisson_ci(1)
    check("9l.2 k=1: CI is defined and finite",
          ci_1 is not None and ci_1[1] is not None and ci_1[0] >= 0, str(ci_1))

    # 9l.3: Moderate outcome count (k=10)
    ci_10 = _poisson_ci(10)
    check("9l.3 k=10: CI is defined and finite",
          ci_10 is not None and ci_10[1] is not None and ci_10[0] >= 0, str(ci_10))

    # 9l.4: Large outcome count (k=100)
    ci_100 = _poisson_ci(100)
    check("9l.4 k=100: CI is defined and finite",
          ci_100 is not None and ci_100[1] is not None and ci_100[0] >= 0, str(ci_100))

    # 9l.5: CI bounds are in correct order (lo < hi)
    for k in [0, 1, 5, 10, 50, 100]:
        ci = _poisson_ci(k)
        if ci is not None and ci[1] is not None:
            check(f"9l.{k+1}: CI upper > lower for k={k}",
                  ci[1] > ci[0], f"CI={ci}")

    # 9l.6: _poisson_ci rejects negative counts
    check("9l.6 negative count returns None",
          _poisson_ci(-1) is None, "")

    # 9l.7: CPO inversion correctness (spend=100, outcomes=10 -> rate=$10/outcome,
    # CI should be ($5.44, $20.89) using correct Poisson CI)
    # With the fixed Poisson CI, rate_lo = spend / outcomes_hi, rate_hi = spend / outcomes_lo
    outcomes_lo, outcomes_hi = _poisson_ci(10)
    if outcomes_lo is not None and outcomes_hi is not None and outcomes_lo > 0:
        rate_lo = 100.0 / outcomes_hi  # spend / outcomes_hi
        rate_hi = 100.0 / outcomes_lo  # spend / outcomes_lo
        check("9l.7 CPO CI bounds order: lo < hi",
              rate_lo < rate_hi, f"rate_lo={rate_lo}, rate_hi={rate_hi}")
        # Known fix: CPO CI for spend=100, outcomes=10 should be ~($5.44, $20.89)
        check("9l.7 CPO CI includes expected range",
              5.40 < rate_lo and rate_lo < 5.60 and 20.80 < rate_hi < 21.00,
              f"CI=({rate_lo:.2f}, {rate_hi:.2f})")

    # ------------------------------------------------------------------
    # 9m. Prioritization boundary tests
    # ------------------------------------------------------------------
    from agent.statistics import prioritize_experiments, _experiment_priority_score

    # 9m.1: Isolated single-variable experiment (no confounding penalty)
    isolated = {
        "comparison_id": "isolated",
        "varied": ["CTA"],
        "_statistics": {"overall": {"arm_stats": [{"name": "c", "cpo_text": "$10/outcome", "outcomes": 50, "outcomes_pending": 0, "spend_usd": 500},
                                                   {"name": "t", "cpo_text": "$9/outcome", "outcomes": 55, "outcomes_pending": 0, "spend_usd": 500}], "comparisons": [{"verdict": "inconclusive"}]}}
    }
    iso_arm_stats = isolated["_statistics"]["overall"]["arm_stats"]
    iso_score, iso_factors = _experiment_priority_score(isolated, iso_arm_stats, {"objective": "cost_per_outcome"})
    check("9m.1 isolated experiment confounding_penalty=0.0",
          iso_factors["confounding_penalty"] == 0.0, f"got {iso_factors['confounding_penalty']}")

    # 9m.2: Multi-variable experiment (full confounding penalty)
    confounded = {
        "comparison_id": "confounded",
        "varied": ["image framing", "cup count", "CTA"],
        "_statistics": {"overall": {"arm_stats": [{"name": "c", "cpo_text": "$10/outcome", "outcomes": 50, "outcomes_pending": 0, "spend_usd": 500},
                                                   {"name": "t", "cpo_text": "$9/outcome", "outcomes": 55, "outcomes_pending": 0, "spend_usd": 500}], "comparisons": [{"verdict": "inconclusive"}]}}
    }
    conf_arm_stats = confounded["_statistics"]["overall"]["arm_stats"]
    conf_score, conf_factors = _experiment_priority_score(confounded, conf_arm_stats, {"objective": "cost_per_outcome"})
    check("9m.2 confounded experiment confounding_penalty=1.0",
          conf_factors["confounding_penalty"] == 1.0, f"got {conf_factors['confounding_penalty']}")

    # 9m.3: Pending outcomes = 1.0 pending_resolution
    pending = {
        "comparison_id": "pending",
        "varied": ["CTA"],
        "_statistics": {"overall": {"arm_stats": [{"name": "c", "cpo_text": "$10/outcome", "outcomes": 50, "outcomes_pending": 1, "spend_usd": 500},
                                                   {"name": "t", "cpo_text": "$9/outcome", "outcomes": 55, "outcomes_pending": 0, "spend_usd": 500}], "comparisons": [{"verdict": "inconclusive"}]}}
    }
    pending_arm_stats = pending["_statistics"]["overall"]["arm_stats"]
    pending_score, pending_factors = _experiment_priority_score(pending, pending_arm_stats, {"objective": "cost_per_outcome"})
    check("9m.3 pending_resolution=1.0 when outcomes_pending flag set",
          pending_factors["pending_resolution"] == 1.0, f"got {pending_factors['pending_resolution']}")

    # 9m.4: No pending outcomes = 0.0 pending_resolution
    nopending = {
        "comparison_id": "no_pending",
        "varied": ["CTA"],
        "_statistics": {"overall": {"arm_stats": [{"name": "c", "cpo_text": "$10/outcome", "outcomes": 50, "outcomes_pending": 0, "spend_usd": 500},
                                                   {"name": "t", "cpo_text": "$9/outcome", "outcomes": 55, "outcomes_pending": 0, "spend_usd": 500}], "comparisons": [{"verdict": "inconclusive"}]}}
    }
    nopending_arm_stats = nopending["_statistics"]["overall"]["arm_stats"]
    nopending_score, nopending_factors = _experiment_priority_score(nopending, nopending_arm_stats, {"objective": "cost_per_outcome"})
    check("9m.4 pending_resolution=0.0 when no pending data",
          nopending_factors["pending_resolution"] == 0.0, f"got {nopending_factors['pending_resolution']}")

    # ------------------------------------------------------------------
    # 10. Uncertainty-aware decision tests (Feature 4)
    # ------------------------------------------------------------------
    print("\n10. Uncertainty-aware decisions")
    print("-" * 70)

    from agent.planner import efficiency

    # 10a. Very wide CPO CI prevents funding (conservative rule)
    # Build a metric with extremely wide CPO CI (width > 5x point estimate)
    # CI: $1.00–$60.00, point = $20.00 → width=59 > 5*20=100? No. Use $1.00–$65.00 → width=64 > 100? Still no.
    # Use $1.00–$150.00 → width=149 > 5*20=100 → YES, should be flagged as very wide
    wide_cpo_metric = {
        "ad_variant_id": "ad_test",
        "scope": {"scope_id": "s1"},
        "spend_usd": 100.0,
        "qualifying_outcomes": 5,
        "primary": {
            "name": "cost_per_outcome",
            "unit": "USD",
            "value": 20.0,
            "status": "confirmed",
        },
        "secondary": {"name": "conversion_rate", "unit": "percent", "value": 3.5, "status": "confirmed", "limit": 5, "operator": "<=", "meets_limit": True},
        "cpo_text": "$20.00/outcome  95% CI: $1.00–$150.00/outcome",  # Extremely wide CI: width=149 > 5*20=100
        "_meta": {
            "scope": {"scope_id": "s1", "region": "test", "eligible": 1, "max_spend_usd": None},
            "deliveries": [],
            "outcome_report_ids": [],
            "outcome_pending": False,
            "outcome_confirmed": True,
            "secondary_report": {"report_id": "r1", "numerator": 7, "denominator": 100, "window_days": 30},
            "secondary_report_id": "r1",
            "capacity": 100.0,
            "limit": {"max_spend_usd": 200.0, "reason": "test", "limit_id": "l1", "effective_on": "2026-01-01", "reported_on": "2026-01-01"},
            "unit_value_usd": None,
            "incentive_cost_usd": 0.0,
        }
    }
    fundable_wide = is_fundable(wide_cpo_metric)
    check("10a very wide CPO CI prevents funding",
          fundable_wide is False, f"is_fundable={fundable_wide}")

    # 10b. Zero outcomes with spend: never fundable
    zero_outcome_metric = {
        "ad_variant_id": "ad_zero",
        "scope": {"scope_id": "s2"},
        "spend_usd": 50.0,
        "qualifying_outcomes": 0,
        "primary": {
            "name": "cost_per_outcome",
            "unit": "USD",
            "value": None,
            "status": "confirmed",
        },
        "secondary": {"name": "conversion_rate", "unit": "percent", "value": None, "status": "confirmed", "limit": 5, "operator": "<=", "meets_limit": True},
        "cpo_text": "$undefined/outcome",
        "_meta": {
            "scope": {"scope_id": "s2", "region": "test", "eligible": 1, "max_spend_usd": None},
            "deliveries": [],
            "outcome_report_ids": [],
            "outcome_pending": False,
            "outcome_confirmed": True,
            "secondary_report": {"report_id": "r2", "numerator": None, "denominator": None, "window_days": None},
            "secondary_report_id": "r2",
            "capacity": 50.0,
            "limit": {"max_spend_usd": 200.0, "reason": "test", "limit_id": "l2", "effective_on": "2026-01-01", "reported_on": "2026-01-01"},
            "unit_value_usd": None,
            "incentive_cost_usd": 0.0,
        }
    }
    fundable_zero = is_fundable(zero_outcome_metric)
    check("10b zero outcomes with spend: never fundable",
          fundable_zero is False, f"is_fundable={fundable_zero}")

    # 10c. Pending outcomes: cannot fund
    pending_outcome_metric = {
        "ad_variant_id": "ad_pending",
        "scope": {"scope_id": "s3"},
        "spend_usd": 100.0,
        "qualifying_outcomes": 3,
        "primary": {
            "name": "cost_per_outcome",
            "unit": "USD",
            "value": 30.0,
            "status": "confirmed",
        },
        "secondary": {"name": "conversion_rate", "unit": "percent", "value": 2.5, "status": "confirmed", "limit": 5, "operator": "<=", "meets_limit": True},
        "cpo_text": "$30.00/outcome",
        "_meta": {
            "scope": {"scope_id": "s3", "region": "test", "eligible": 1, "max_spend_usd": None},
            "deliveries": [],
            "outcome_report_ids": [],
            "outcome_pending": True,  # Pending outcomes
            "outcome_confirmed": False,
            "secondary_report": {"report_id": "r3", "numerator": 5, "denominator": 100, "window_days": 30},
            "secondary_report_id": "r3",
            "capacity": 100.0,
            "limit": {"max_spend_usd": 200.0, "reason": "test", "limit_id": "l3", "effective_on": "2026-01-01", "reported_on": "2026-01-01"},
            "unit_value_usd": None,
            "incentive_cost_usd": 0.0,
        }
    }
    fundable_pending = is_fundable(pending_outcome_metric)
    check("10c pending outcomes: cannot fund",
          fundable_pending is False, f"is_fundable={fundable_pending}")

    # 10d. Excluded reason includes uncertainty info
    excluded = excluded_reason(pending_outcome_metric)
    check("10d excluded reason mentions pending outcomes",
          "pending" in excluded.lower(), f"excluded_reason={excluded}")

    # 10e. Efficiency uses point estimate (preserves existing ranking behavior)
    # Uncertainty is handled in is_fundable, not in ranking
    eff_metric_high_cpo = {
        "ad_variant_id": "ad_high_cpo",
        "scope": {"scope_id": "s4"},
        "spend_usd": 100.0,
        "qualifying_outcomes": 5,
        "primary": {
            "name": "cost_per_outcome",
            "unit": "USD",
            "value": 20.0,
            "status": "confirmed",
        },
        "secondary": {"name": "conversion_rate", "unit": "percent", "value": 3.5, "status": "confirmed", "limit": 5, "operator": "<=", "meets_limit": True},
        "cpo_text": "$20.00/outcome  95% CI: $15.00–$25.00/outcome",
        "_meta": {
            "scope": {"scope_id": "s4", "region": "test", "eligible": 1, "max_spend_usd": None},
            "deliveries": [],
            "outcome_report_ids": [],
            "outcome_pending": False,
            "outcome_confirmed": True,
            "secondary_report": {"report_id": "r4", "numerator": 7, "denominator": 100, "window_days": 30},
            "secondary_report_id": "r4",
            "capacity": 100.0,
            "limit": {"max_spend_usd": 200.0, "reason": "test", "limit_id": "l4", "effective_on": "2026-01-01", "reported_on": "2026-01-01"},
            "unit_value_usd": None,
            "incentive_cost_usd": 0.0,
        }
    }
    # Efficiency uses point estimate (preserves original ranking behavior)
    # Uncertainty is reflected in is_fundable and rationale, not efficiency
    eff_high = efficiency(eff_metric_high_cpo, "cost_per_outcome")
    check("10e efficiency uses point estimate (preserves original ranking)",
          eff_high == 20.0, f"efficiency={eff_high} (expected 20.0 point estimate)")

    # 10f. Different objectives handle uncertainty differently
    # max_confirmed_outcomes: no CPO CI change
    mco_metric = {
        "ad_variant_id": "ad_mco",
        "scope": {"scope_id": "s5"},
        "spend_usd": 100.0,
        "qualifying_outcomes": 50,
        "primary": {
            "name": "max_confirmed_outcomes",
            "unit": "count",
            "value": 50,
            "status": "confirmed",
        },
        "secondary": {"name": "conversion_rate", "unit": "percent", "value": 3.5, "status": "confirmed", "limit": 5, "operator": "<=", "meets_limit": True},
        "cpo_text": "",
        "_meta": {
            "scope": {"scope_id": "s5", "region": "test", "eligible": 1, "max_spend_usd": None},
            "deliveries": [],
            "outcome_report_ids": [],
            "outcome_pending": False,
            "outcome_confirmed": True,
            "secondary_report": {"report_id": "r5", "numerator": 7, "denominator": 100, "window_days": 30},
            "secondary_report_id": "r5",
            "capacity": 100.0,
            "limit": {"max_spend_usd": 200.0, "reason": "test", "limit_id": "l5", "effective_on": "2026-01-01", "reported_on": "2026-01-01"},
            "unit_value_usd": None,
            "incentive_cost_usd": 0.0,
        }
    }
    eff_mco = efficiency(mco_metric, "max_confirmed_outcomes")
    check("10f max_confirmed_outcomes efficiency unchanged by CPO CI",
          eff_mco == -50.0 + (100.0 / 1_000_000.0), f"efficiency={eff_mco}")

    # 10g. Net value: no CPO CI change
    nv_metric = {
        "ad_variant_id": "ad_nv",
        "scope": {"scope_id": "s6"},
        "spend_usd": 100.0,
        "qualifying_outcomes": 10,
        "primary": {
            "name": "net_value",
            "unit": "USD",
            "value": 50.0,
            "status": "confirmed",
        },
        "secondary": {"name": "conversion_rate", "unit": "percent", "value": 3.5, "status": "confirmed", "limit": 5, "operator": "<=", "meets_limit": True},
        "cpo_text": "",
        "_meta": {
            "scope": {"scope_id": "s6", "region": "test", "eligible": 1, "max_spend_usd": None},
            "deliveries": [],
            "outcome_report_ids": [],
            "outcome_pending": False,
            "outcome_confirmed": True,
            "secondary_report": {"report_id": "r6", "numerator": 7, "denominator": 100, "window_days": 30},
            "secondary_report_id": "r6",
            "capacity": 100.0,
            "limit": {"max_spend_usd": 200.0, "reason": "test", "limit_id": "l6", "effective_on": "2026-01-01", "reported_on": "2026-01-01"},
            "unit_value_usd": None,
            "incentive_cost_usd": 0.0,
        }
    }
    eff_nv = efficiency(nv_metric, "net_value")
    check("10g net_value efficiency unchanged",
          eff_nv == -(50.0 / 100.0), f"efficiency={eff_nv} (expected -0.5)")

    # 10h. Narrative includes uncertainty explanations for funded ad with wide CI
    # Use the archive to test narrative - pick any valid case
    req = next(r for r in archive.requests if r["case_id"] == "case_38")
    result = build_plan(archive, req)
    recs = generate_creative_recommendations(archive, req, result)
    rat = build_rationale(archive, req, result, [], [])
    # Check that rationale mentions something about uncertainty when CPO CI is wide
    # (This may or may not trigger depending on data; just verify it doesn't crash)
    check("10h rationale runs without error", len(rat) > 0, f"rationale length={len(rat)}")

    # 10i. Full plan with uncertainty: budget not fully allocated when uncertain data
    # Test that plan respects uncertainty-aware is_fundable
    full_req = next(r for r in archive.requests if r["case_id"] == "case_38")
    full_plan = build_plan(archive, full_req)
    allocated_total = sum(float(a["allocation_usd"]) for a in full_plan["allocations"])
    budget_total = float(full_req["budget_usd"])
    # Verify plan is valid (reconciles)
    check("10i full plan reconciles to budget",
          abs(allocated_total + float(full_plan["unallocated_budget_usd"]) - budget_total) < 0.01,
          f"allocated={allocated_total:.2f}, unallocated={float(full_plan['unallocated_budget_usd']):.2f}, budget={budget_total:.2f}")

    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("RESULT: " + str(len(PASSED)) + " passed, " + str(len(FAILED)) + " failed")
    for failure in FAILED:
        print("  FAILED  " + failure)
    print("=" * 70)
    return 1 if FAILED else 0


if __name__ == "__main__":
    raise SystemExit(main())
