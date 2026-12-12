#!/usr/bin/env python3
"""In-memory audit harness for the marketing decision engine.

Runs every scored request through the planner and the evaluator *without*
writing ``output.csv``.  Reports per-check failure counts so a regression can
be traced to the check that caught it.

Usage::

    PYTHONPATH=code python3 -m traces.audit_test [--limit N] [--requests CSV]
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.dirname(HERE))

from agent.data import load_archive  # noqa: E402
from agent.evaluator import evaluate_row, valid_source_ids  # noqa: E402
from main import build_row  # noqa: E402


def _error_key(message: str) -> str:
    """Collapse a free-text error into a stable bucket for counting."""
    # Normalise ids and numbers so the same defect counts once.
    out = []
    for token in message.split():
        if token.startswith("ad_") or token.startswith("scope_") or token.startswith("case_"):
            out.append("<id>")
        elif token.startswith("ab-test_") or token.startswith("limit_"):
            out.append("<id>")
        else:
            out.append(token)
    text = " ".join(out)
    for marker in ("has no ", "is not ", "does not ", "disagrees with", "omits ",
                   "reports ", "exceeds ", "cites ", "has an ", "must ", "needs ",
                   "no ", "is empty", "mismatch"):
        if marker in text:
            text = text.split(marker)[0] + marker + text.split(marker)[1].split(" ")[0]
            break
    return text.strip()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=os.path.join(ROOT, "dataset"))
    parser.add_argument("--requests", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--show", type=int, default=12, help="how many failures to print")
    args = parser.parse_args(argv)

    archive = load_archive(args.dataset)
    request_path = args.requests or os.path.join(args.dataset, "marketing_requests.csv")
    with open(request_path, newline="", encoding="utf-8-sig") as handle:
        requests = list(csv.DictReader(handle))
    if args.limit:
        requests = requests[: args.limit]

    known_ids = valid_source_ids(archive)
    failures: list[tuple[str, list[str]]] = []
    buckets: collections.Counter[str] = collections.Counter()
    checks = collections.Counter()

    for request in requests:
        row = build_row(archive, request)
        verdict = evaluate_row(archive, request, row, known_ids)
        checks["cases"] += 1
        if verdict["status"] == "FAIL":
            failures.append((verdict["case_id"], verdict["errors"]))
            for message in verdict["errors"]:
                buckets[_error_key(message)] += 1

    print(f"cases: {checks['cases']}   PASS: {checks['cases'] - len(failures)}   FAIL: {len(failures)}")
    if buckets:
        print("\nfailures by check:")
        for key, count in buckets.most_common():
            print(f"  {count:4d}  {key}")
    for case_id, errors in failures[: args.show]:
        print(f"\n{case_id}:")
        for message in errors:
            print(f"  - {message}")
    if len(failures) > args.show:
        print(f"\n... and {len(failures) - args.show} more failing cases")

    # A quick structural summary of what the run produced.
    objectives = collections.Counter()
    unallocated_total = 0.0
    zero_allocations = 0
    for request in requests:
        row = build_row(archive, request)
        objectives[request["objective"]] += 1
        allocations = json.loads(row["allocations_json"])
        unallocated_total += float(row["unallocated_budget_usd"])
        if not allocations:
            zero_allocations += 1
    print(
        f"\nobjectives: {dict(objectives)}\n"
        f"cases with no allocation: {zero_allocations}\n"
        f"total unallocated: ${unallocated_total:,.2f}"
    )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
