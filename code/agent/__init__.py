"""HackerRank Orchestrate · December 2026 — marketing budget agent.

A deterministic, evidence-first planner.  It reads the supplied campaign
archive, reconstructs eligible placements, computes settled metrics at each
request's ``as_of`` cutoff, and allocates the remaining budget to the most
efficient placements that respect every signed cap and the client's
secondary-metric limit.

No hosted LLM is used at inference time, so a scored run is byte-for-byte
reproducible and has zero token cost.  Every claim in the output is derived
from a source ID in the supplied SQLite archive.
"""

__version__ = "1.0.0"
