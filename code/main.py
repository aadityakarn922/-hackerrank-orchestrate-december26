#!/usr/bin/env python3
"""Entry point for the December 2026 Orchestrate submission.

Usage (from the repository root)::

    python3 code/main.py

It reads ``dataset/marketing_requests.csv``, writes ``output.csv`` at the
repository root, and leaves the evaluator reports under ``code/evaluation``.
Add ``--sample-check`` to reproduce and verify the 37 worked samples.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from typing import Any

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from agent.data import load_archive, sample_benchmark  # noqa: E402
from agent.evaluator import build_evaluation  # noqa: E402
from agent.narrative import (  # noqa: E402
    analyzed_comparisons,
    creative_recommendations as narrative_creative,
    evidence_refs,
    proposed_comparison,
    rationale,
)
from agent.planner import metric_list, plan as build_plan  # noqa: E402
from agent.what_if import (  # noqa: E402
    Move,
    compare_plans,
    format_counterfactuals,
    format_report,
    generate_counterfactuals,
    parse_moves,
    simulate_reallocation,
    summarize_plan,
)

# Enhanced mode imports (lazy-loaded when --enhanced is used)
def _get_enhanced_creative():
    from agent.creative import generate_creative_recommendations, creative_rec_to_dict
    return generate_creative_recommendations, creative_rec_to_dict

OUTPUT_HEADER = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]

# Global flag for enhanced mode (set in main())
ENHANCED_MODE = False


def compact(value: Any) -> str:
    """Single-line JSON with no padding, as required by the output guide."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def amount(value: float) -> int | float:
    """Render whole-dollar amounts without a trailing ``.0``."""
    value = round(float(value), 2)
    return int(value) if abs(value - round(value)) < 1e-9 else value


def build_row(archive, request: dict[str, Any], trace: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run the agent for one request and shape the output contract row."""
    result = build_plan(archive, request)
    scope_ids = {s["scope_id"] for s in archive.scopes.get(request["case_id"], []) if s.get("eligible") == 1}
    comparisons = analyzed_comparisons(archive, request, scope_ids)

    # Use enhanced creative recommendations if enabled
    if ENHANCED_MODE:
        generate_creative, creative_to_dict = _get_enhanced_creative()
        enhanced_recs = generate_creative(archive, request, result)
        creative = [creative_to_dict(r) for r in enhanced_recs]
    else:
        creative = narrative_creative(archive, request, result)

    proposed = proposed_comparison(archive, request, result, creative[0] if creative else None)
    if proposed:
        comparisons = comparisons + [proposed]
    clean_comparisons = [{k: v for k, v in comparison.items() if not k.startswith("_")} for comparison in comparisons]
    refs = evidence_refs(archive, request, result, comparisons, creative)
    row = {
        "case_id": request["case_id"],
        "allocations_json": compact(result["allocations"]),
        "unallocated_budget_usd": amount(result["unallocated_budget_usd"]),
        "decision_metrics_json": compact(metric_list(result)),
        "creative_recommendations_json": compact(creative),
        "comparisons_json": compact(clean_comparisons),
        "evidence_refs_json": compact(refs),
        "rationale": rationale(archive, request, result, comparisons, creative),
    }
    if trace is not None:
        trace.update(
            {
                "case_id": request["case_id"],
                "campaign_id": request["campaign_id"],
                "as_of": request["as_of"],
                "objective": request["objective"],
                "budget_usd": float(request["budget_usd"]),
                "steps": [
                    f"loaded brief and {len(scope_ids)} eligible scope(s)",
                    f"reconstructed {len(result['metrics'])} ad/scope evidence rows",
                    f"ranked {sum(1 for m in result['metrics'].values() if m['primary']['status'] == 'confirmed')} settled rows",
                    f"allocated {len(result['allocations'])} placement(s)",
                    f"left ${result['unallocated_budget_usd']:.2f} unallocated",
                    f"cited {len(refs)} source record(s)",
                ],
                "scope_notes": result["scope_notes"],
                "allocations": result["allocations"],
                "unallocated_budget_usd": result["unallocated_budget_usd"],
                "comparison_ids": [c["comparison_id"] for c in comparisons if c.get("comparison_id")],
                "creative_source_ids": [c.get("source_id") for c in creative if c.get("source_id")],
            }
        )
    return row


def read_requests(path: str) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_output(path: str, rows: list[dict[str, Any]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_HEADER, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def sample_check(archive, dataset: str) -> int:
    """Reproduce the 37 worked samples and diff allocations + metrics."""
    requests, expected_rows = sample_benchmark(dataset)
    expected = {row["case_id"]: row for row in expected_rows}
    failures = 0
    for request in requests:
        row = build_row(archive, request)
        want = expected[request["case_id"]]
        got_alloc = json.loads(row["allocations_json"])
        want_alloc = json.loads(want["allocations_json"])
        got = sorted((a["ad_variant_id"], a["scope"]["scope_id"], float(a["allocation_usd"])) for a in got_alloc)
        exp = sorted((a["ad_variant_id"], a["scope"]["scope_id"], float(a["allocation_usd"])) for a in want_alloc)
        if got != exp:
            failures += 1
            print(f"alloc mismatch {request['case_id']}: {got} != {exp}")
        if abs(float(row["unallocated_budget_usd"]) - float(want["unallocated_budget_usd"])) > 0.011:
            failures += 1
            print(f"unallocated mismatch {request['case_id']}")
        got_metrics = {(m["ad_variant_id"], m["scope"]["scope_id"]): m for m in json.loads(row["decision_metrics_json"])}
        want_metrics = {(m["ad_variant_id"], m["scope"]["scope_id"]): m for m in json.loads(want["decision_metrics_json"])}
        if set(got_metrics) != set(want_metrics):
            failures += 1
            print(f"metric key mismatch {request['case_id']}")
        for key, metric in got_metrics.items():
            other = want_metrics.get(key)
            if not other:
                continue
            if abs(float(metric["primary"]["value"] or 0) - float(other["primary"]["value"] or 0)) > 0.011:
                failures += 1
                print(f"primary mismatch {request['case_id']} {key}")
            if metric["secondary"]["status"] != other["secondary"]["status"]:
                failures += 1
                print(f"secondary status mismatch {request['case_id']} {key}")
            if (metric["secondary"]["value"] is None) != (other["secondary"]["value"] is None):
                failures += 1
                print(f"secondary value presence mismatch {request['case_id']} {key}")
            elif metric["secondary"]["value"] is not None and abs(metric["secondary"]["value"] - other["secondary"]["value"]) > 0.011:
                failures += 1
                print(f"secondary value mismatch {request['case_id']} {key}")
    total = len(requests)
    print(f"sample check: {total - failures}/{total} cases match the worked plans")
    return failures


def run_what_if(archive, args) -> int:
    """Run a what-if simulation for one request."""
    if args.what_if == "auto":
        # Generate alternatives for a single case
        if args.case_id:
            requests = [r for r in read_requests(
                args.requests or os.path.join(args.dataset, "marketing_requests.csv")
            ) if r["case_id"] == args.case_id]
        elif args.limit == 1:
            requests = read_requests(
                args.requests or os.path.join(args.dataset, "marketing_requests.csv")
            )[:1]
        else:
            print("error: --what-if auto requires --case-id or --limit=1", file=sys.stderr)
            return 1
        if not requests:
            print(f"error: no request found for case_id={args.case_id}", file=sys.stderr)
            return 1
        request = requests[0]
        baseline = build_plan(archive, request)
        candidates = generate_counterfactuals(archive, request, baseline)
        print(format_counterfactuals(candidates, request))
        return 0

    # Explicit moves
    moves = parse_moves(args.what_if)
    if not moves:
        print(f"error: could not parse moves from: {args.what_if}", file=sys.stderr)
        return 1

    if args.case_id:
        requests = [r for r in read_requests(
            args.requests or os.path.join(args.dataset, "marketing_requests.csv")
        ) if r["case_id"] == args.case_id]
    elif args.limit == 1:
        requests = read_requests(
            args.requests or os.path.join(args.dataset, "marketing_requests.csv")
        )[:1]
    else:
        print("error: --what-if with explicit moves requires --case-id or --limit=1", file=sys.stderr)
        return 1
    if not requests:
        print(f"error: no request found for case_id={args.case_id}", file=sys.stderr)
        return 1

    request = requests[0]
    baseline = build_plan(archive, request)
    counterfactual, rejections = simulate_reallocation(archive, request, baseline, moves)

    if rejections:
        print("Rejected moves:")
        for r in rejections:
            print(f"  ! {r.move.describe()}: {r.reason}")
        print("")

    comparison = compare_plans(archive, request, baseline, counterfactual, moves)
    print(format_report(comparison, request))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=os.path.join(os.path.dirname(HERE), "dataset"))
    parser.add_argument("--out", default=os.path.join(os.path.dirname(HERE), "output.csv"))
    parser.add_argument("--requests", default=None, help="CSV of requests (default: dataset/marketing_requests.csv)")
    parser.add_argument("--limit", type=int, default=None, help="score only the first N requests")
    parser.add_argument("--sample-check", action="store_true", help="verify against the 37 worked samples")
    parser.add_argument("--no-eval", action="store_true", help="skip the evaluator reports")
    parser.add_argument("--enhanced", action="store_true", help="enable LLM vision/creative features (requires GEMINI_API_KEY)")
    parser.add_argument("--what-if", metavar="MOVE", default=None,
                        help=("run a what-if simulation for one request; "
                              "format: \"move $30 from ad_05 to ad_07\" "
                              "or \"auto\" to generate alternatives"))
    parser.add_argument("--case-id", default=None, help="case_id for --what-if (required unless --limit=1)")
    args = parser.parse_args(argv)

    # Set global enhanced mode flag
    global ENHANCED_MODE
    ENHANCED_MODE = args.enhanced

    started = time.time()
    archive = load_archive(args.dataset)
    if args.sample_check:
        return 1 if sample_check(archive, args.dataset) else 0

    if args.what_if:
        return run_what_if(archive, args)

    request_path = args.requests or os.path.join(args.dataset, "marketing_requests.csv")
    requests = read_requests(request_path)
    if args.limit:
        requests = requests[: args.limit]

    traces: list[dict[str, Any]] = []
    rows = []
    for index, request in enumerate(requests, 1):
        trace: dict[str, Any] = {}
        rows.append(build_row(archive, request, trace))
        traces.append(trace)
        if index % 100 == 0:
            print(f"  scored {index}/{len(requests)}", flush=True)

    write_output(args.out, rows)
    elapsed = time.time() - started

    trace_dir = os.path.join(HERE, "traces")
    os.makedirs(trace_dir, exist_ok=True)
    with open(os.path.join(trace_dir, "agent_trace.jsonl"), "w", encoding="utf-8") as handle:
        for trace in traces:
            handle.write(json.dumps(trace, ensure_ascii=False) + "\n")
    with open(os.path.join(trace_dir, "run_summary.json"), "w", encoding="utf-8") as handle:
        json.dump(
            {
                "requests": len(requests),
                "wall_seconds": round(elapsed, 3),
                "output": os.path.abspath(args.out),
                "model_calls": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "estimated_cost_usd": 0.0,
            },
            handle,
            indent=2,
        )

    print(f"wrote {args.out} ({len(rows)} rows) in {elapsed:.1f}s")
    if not args.no_eval and not args.limit:
        summary = build_evaluation(archive, requests, rows, os.path.join(HERE, "evaluation"), elapsed)
        print(f"evaluator: {summary['passed']} PASS / {summary['failed']} FAIL")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
