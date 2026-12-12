#!/usr/bin/env python3
"""Manual validation harness for the evidence-grounded creative feature.

Runs a handful of representative requests in both normal and enhanced mode and
prints the creative recommendation, the visual observations, and the measured
performance that backs it.  It writes nothing to ``output.csv``.

Usage::

    PYTHONPATH=code python3 code/traces/grounded_test.py [case_id ...]
"""

from __future__ import annotations

import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "code"))

from agent.creative import (  # noqa: E402
    _causal_evidence,
    _performance_evidence,
    creative_rec_to_dict,
    generate_creative_recommendations,
)
from agent.data import load_archive  # noqa: E402
from agent.planner import plan as build_plan  # noqa: E402
from agent.vision import get_media_descriptions_for_ad  # noqa: E402

DEFAULT_CASES = ["case_01", "case_05", "case_21", "case_28", "case_32"]


def main(argv: list[str]) -> int:
    cases = argv or DEFAULT_CASES
    dataset = os.path.join(ROOT, "dataset")
    archive = load_archive(dataset)

    with open(
        os.path.join(dataset, "sample_marketing_requests.csv"),
        newline="",
        encoding="utf-8-sig",
    ) as handle:
        requests = {row["case_id"]: row for row in csv.DictReader(handle)}

    try:
        from agent.gemini_client import get_call_counts, reset_call_counts

        reset_call_counts()
    except Exception:
        reset_call_counts = None
        get_call_counts = None

    for case_id in cases:
        request = requests.get(case_id)
        if not request:
            print(f"!! {case_id} not found")
            continue
        plan = build_plan(archive, request)
        recs = generate_creative_recommendations(archive, request, plan)
        print("=" * 78)
        print(f"{case_id}  campaign={request['campaign_id']}  objective={request['objective']}")
        print(f"question: {request['question'][:220]}")
        print(f"allocations: {len(plan['allocations'])}  unallocated=${plan['unallocated_budget_usd']:.2f}")
        for rec in recs:
            print("-" * 78)
            print(json.dumps(creative_rec_to_dict(rec), indent=2, ensure_ascii=False))
            ad_id = rec.ad_variant_id
            media = get_media_descriptions_for_ad(archive.ads.get(ad_id) or {})
            for item in media:
                print(f"  media[{item.media_path}] source={item.source}")
                print(f"    {item.description}")
                if item.key_elements:
                    print(f"    elements: {'; '.join(item.key_elements)}")
                if item.text_content:
                    print(f"    visible text: {'; '.join(item.text_content)}")
            perf = _performance_evidence(archive, request, plan, ad_id)
            print(
                f"  measured: spend={perf['spend_usd']} outcomes={perf['qualifying_outcomes']} "
                f"cost/outcome={perf['cost_per_outcome']} secondary={perf['secondary_value']} "
                f"({perf['secondary_status']}) limit={perf['secondary_limit']}"
            )
            causal, varied = _causal_evidence(archive, request, ad_id)
            print(f"  causal comparison: {causal['comparison_id'] if causal else None} varied={varied}")
        print()

    if get_call_counts:
        print("=" * 78)
        print("api calls:", json.dumps(get_call_counts()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
