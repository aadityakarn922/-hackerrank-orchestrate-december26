"""Load the December 2026 campaign archive into memory.

The archive is a set of CSV/JSON-friendly SQLite databases plus Markdown
campaign briefs.  This module owns all file access so the rest of the agent
can work with plain dictionaries.  Everything is loaded once per run.
"""

from __future__ import annotations

import collections
import csv
import json
import os
import sqlite3
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Archive:
    """In-memory view of the supplied dataset."""

    requests: list[dict[str, Any]] = field(default_factory=list)
    scopes: dict[str, list[dict[str, Any]]] = field(default_factory=lambda: collections.defaultdict(list))
    deliveries: dict[str, list[dict[str, Any]]] = field(default_factory=lambda: collections.defaultdict(list))
    delivery_by_id: dict[str, dict[str, Any]] = field(default_factory=dict)
    outcomes: dict[str, list[dict[str, Any]]] = field(default_factory=lambda: collections.defaultdict(list))
    secondary: dict[str, list[dict[str, Any]]] = field(default_factory=lambda: collections.defaultdict(list))
    limits: dict[tuple[str, str], list[dict[str, Any]]] = field(default_factory=lambda: collections.defaultdict(list))
    ab_tests: dict[str, list[dict[str, Any]]] = field(default_factory=lambda: collections.defaultdict(list))
    video_segments: dict[str, list[dict[str, Any]]] = field(default_factory=lambda: collections.defaultdict(list))
    ads: dict[str, dict[str, Any]] = field(default_factory=dict)
    briefs: dict[str, str] = field(default_factory=dict)


def _query(db_path: str, sql: str, args: tuple = ()) -> list[dict[str, Any]]:
    """Run a query and return plain dictionaries."""
    con = sqlite3.connect(db_path)
    con.row_factory = sqlite3.Row
    try:
        return [dict(row) for row in con.execute(sql, args)]
    finally:
        con.close()


def _read_csv(path: str) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def _read_briefs(folder: str) -> dict[str, str]:
    """Map campaign IDs to their Markdown briefs."""
    briefs: dict[str, str] = {}
    if not os.path.isdir(folder):
        return briefs
    for name in sorted(os.listdir(folder)):
        if not name.endswith(".md"):
            continue
        text = open(os.path.join(folder, name), encoding="utf-8").read()
        campaign_id = None
        for line in text.splitlines():
            if "Campaign ID" in line:
                # Briefs use a form like: `campaign_18`
                campaign_id = line.strip().strip("`").split()[-1].strip("`")
                break
        if campaign_id:
            briefs[campaign_id] = text
    return briefs


def load_archive(dataset_dir: str) -> Archive:
    """Load every supplied table.  Raises FileNotFoundError if incomplete."""
    archive = Archive()
    archive.requests = _read_csv(os.path.join(dataset_dir, "marketing_requests.csv"))
    for row in _query(os.path.join(dataset_dir, "case_scopes.sqlite"), "SELECT * FROM case_scopes"):
        archive.scopes[row["case_id"]].append(row)
    for row in _query(os.path.join(dataset_dir, "delivery_report.sqlite"), "SELECT * FROM delivery_report"):
        archive.deliveries[row["scope_id"]].append(row)
        archive.delivery_by_id[row["delivery_id"]] = row
    for row in _query(os.path.join(dataset_dir, "outcome_reports.sqlite"), "SELECT * FROM outcome_reports"):
        archive.outcomes[row["delivery_id"]].append(row)
    for row in _query(os.path.join(dataset_dir, "secondary_reports.sqlite"), "SELECT * FROM secondary_reports"):
        archive.secondary[row["delivery_id"]].append(row)
    for row in _query(os.path.join(dataset_dir, "ad_limits.sqlite"), "SELECT * FROM ad_limits"):
        archive.limits[(row["scope_id"], row["ad_id"])].append(row)
    for row in _query(os.path.join(dataset_dir, "ab_tests.sqlite"), "SELECT * FROM ab_tests"):
        archive.ab_tests[row["delivery_id"]].append(row)
    for row in _query(os.path.join(dataset_dir, "video_segment_metrics.sqlite"), "SELECT * FROM video_segment_metrics"):
        archive.video_segments[row["delivery_id"]].append(row)
    archive.ads = {row["ad_id"]: row for row in _query(os.path.join(dataset_dir, "ads.sqlite"), "SELECT * FROM ads")}
    archive.briefs = _read_briefs(os.path.join(dataset_dir, "campaign_briefs"))
    return archive


def sample_benchmark(dataset_dir: str) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Return the 37 sample requests and their worked plans (for tests)."""
    requests = _read_csv(os.path.join(dataset_dir, "sample_marketing_requests.csv"))
    plans = _read_csv(os.path.join(dataset_dir, "sample_output.csv"))
    return requests, plans


def load_output_json_guide(dataset_dir: str) -> str:
    path = os.path.join(dataset_dir, "output_json.md")
    return open(path, encoding="utf-8").read() if os.path.exists(path) else ""
