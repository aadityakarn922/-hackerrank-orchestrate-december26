"""Question parser — extracts structured test specification from free-text requests.

Uses LLM when API key available, falls back to regex heuristics.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class TestSpec:
    """Structured specification for a proposed A/B test extracted from the question."""
    # Test identification
    wants_test: bool = False
    wants_analyzed: bool = False
    wants_creative: bool = False

    # Test design
    varied_element: Optional[str] = None          # What changes between arms
    held_fixed: list[str] = field(default_factory=list)  # What stays the same
    arms: list[str] = field(default_factory=list)        # Arm descriptions

    # Cost & timing (when specified in question)
    per_arm_usd: Optional[float] = None
    setup_fee_usd: Optional[float] = None
    required_per_arm: Optional[int] = None      # Minimum sample size per arm
    delivery_days: Optional[int] = None
    review_days: Optional[int] = None
    start_date: Optional[str] = None            # ISO date or "day zero"
    result_deadline: Optional[str] = None       # ISO date

    # Decision rule hints
    decision_rule_hint: Optional[str] = None

    # Creative-specific
    creative_element: Optional[str] = None      # "opening line", "video opening", "image framing", etc.
    creative_reference: Optional[str] = None    # Timestamp, image detail, copy line
    creative_change: Optional[str] = None       # What to change

    # Peer/benchmark
    use_peer_creative: bool = False
    peer_incentive: Optional[str] = None

    # Conditional test (only if condition met)
    conditional_on_zero: bool = False

    # Source
    source: str = "regex"  # "llm" | "regex"

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in self.__dict__.items() if v not in (None, [], "")}


def _extract_with_regex(question: str) -> TestSpec:
    """Regex-based extraction (fallback when no LLM)."""
    q = question.lower()
    spec = TestSpec()

    # Test intent
    spec.wants_test = bool(re.search(
        r"\b(propose|design|recommend|suggest|draft)\b.{0,70}\b(test|comparison|experiment|sentence)\b"
        r"|\b(test|comparison|experiment)\b.{0,45}\b(next|future|follow[- ]?up|later|controlled|two-arm)\b"
        r"|\bhow would you test\b|\bwhat would you test\b|\bwhat should (?:we|you|the team) test\b"
        r"|\bprice the test\b|\bassess a separate test slot\b|\bwhether the balance can buy\b"
        r"|\bisolate\b.{0,50}\b(?:claim|change|edit)\b|\btwo-arm\b"
        r"|\bpropose a (?:single )?(?:opening|creative|copy|follow[- ]?up)\b",
        q
    )) and not re.search(r"\bno (?:new )?test\b|do not (?:run|propose|test)\b", q)

    spec.wants_analyzed = bool(re.search(
        r"\bcompleted\b.{0,60}\b(comparison|test|trial)\b"
        r"|\bfinished\b.{0,40}\b(comparison|test|trial)\b"
        r"|\bpast\b.{0,30}\b(comparison|test|trial|readout)\b"
        r"|\b(?:comparison|test|trial)\b.{0,60}\b(?:showed|found|beat|cheaper|cost|result|results|available|visible|missed|passed|failed|lift|gain|difference)\b"
        r"|\b(?:showed|found|revealed)\b.{0,40}\b(comparison|test|trial)\b"
        r"|\bobserved difference\b|\bA/B\b|\bother arm\b|\bcontrol\b"
        r"|\btreatment\b|\btwo arms\b|\beach arm\b.{0,60}\b(?:result|settle|spend)\b"
        r"|\bfrom the\b.{0,40}\b(comparison|test|trial)\b"
        r"|\bavailable comparison\b|\bcompleted comparison\b",
        q
    ))

    spec.wants_creative = bool(re.search(
        r"\b(?:recommend|propose|draft|write|design|suggest|isolate|edit|revise|refresh|make|test|retain|keep)\b.{0,100}\b(?:creative|copy|image|video|opening|opening[- ]shot|sentence|still|artwork|headline|script|message|wording|on-screen|angle|timestamp|framing|cup|scene|delivery copy|call to action|cta)\b"
        r"|\b(?:creative|copy|image|video|opening|sentence|still|artwork|headline|wording|on-screen|script|message|angle|timestamp|framing|cup|scene|delivery copy|visible|call to action|cta)\b.{0,100}\b(test|edit|change|recommendation|isolate|keep|retain(?:ed)?|make|refresh|revision|experiment)\b",
        q
    )) or bool(re.search(
        r"\bkeep\b.{0,30}\b(?:visible|the .{0,40}(?:line|copy|image|video|cta))\b"
        r"|\bpeer creative\b|\bidea from the peer\b|\bborrow (?:that|the) angle\b"
        r"|\bnew creative\b|\bnext creative (?:test|idea|edit)\b"
        r"|\bengagement target for the next creative\b|\bsuggest one idea\b",
        q
    ))

    # Conditional on zero
    spec.conditional_on_zero = bool(re.search(
        r"settled count of zero|count of zero|cohort .*?zero|only if .*?zero",
        q
    ))

    # Cost extraction
    per_arm_patterns = [
        r"\$\s?([\d,.]+)\s+of media\s+(?:per|for each)\s+arm",
        r"(?:media floor|minimum|at least)\s+(?:is\s+)?\$\s?([\d,.]+)\s+(?:of media\s+)?(?:for each|per)\s+arm",
        r"\$\s?([\d,.]+)\s+(?:of media\s+)?for each\s+arm",
        r"\$\s?([\d,.]+)\s+per\s+arm",
        r"experiment at\s+\$\s?([\d,.]+)\s+of media",
    ]
    for pat in per_arm_patterns:
        m = re.search(pat, q)
        if m:
            spec.per_arm_usd = float(m.group(1).replace(",", ""))
            break

    # Setup fee
    setup_patterns = [
        r"one[- ]time\s+\$\s?([\d,.]+)\s+(?:setup|fee)",
        r"(?:setup|readout setup|experiment setup)[^.$]{0,30}\$\s?([\d,.]+)\s+(?:once|one[- ]time)",
        r"\$\s?([\d,.]+)\s+(?:one[- ]time|once)\s+(?:setup|fee|readout)",
        r"\$\s?([\d,.]+)\s+once",
    ]
    for pat in setup_patterns:
        m = re.search(pat, q)
        if m:
            spec.setup_fee_usd = float(m.group(1).replace(",", ""))
            break

    # Required per arm
    m = re.search(r"each arm must (?:book|reach)\s+(\d+)\s+distinct", q)
    if m:
        spec.required_per_arm = int(m.group(1))

    # Per day assignment
    m = re.search(r"(\d+)\s+assigned per arm per day", q)
    if m:
        per_day = int(m.group(1))
        if spec.required_per_arm:
            spec.delivery_days = (spec.required_per_arm + per_day - 1) // per_day
        else:
            spec.delivery_days = 1

    # Review days
    m = re.search(r"allow\s+(\d+)\s+days after delivery", q)
    if m:
        spec.review_days = int(m.group(1))
    else:
        spec.review_days = 2  # default

    # Start date
    start_patterns = [
        r"start date is day zero",
        r"start(?:s|ing)? on\s+(\w+ \d{1,2})",
        r"(?:test|experiment) slot (?:is|on)\s+(\w+ \d{1,2})",
        r"separate [^.]{0,40}?slot is\s+(\w+ \d{1,2})",
    ]
    for pat in start_patterns:
        m = re.search(pat, q)
        if m:
            spec.start_date = m.group(1) if m.lastindex else "day zero"
            break

    # Deadline
    deadline_patterns = [
        r"(\w+\s+\d{1,2}(?:,\s*\d{4})?)\s+result deadline",
        r"report by\s+(\w+\s+\d{1,2}(?:,\s*\d{4})?)",
        r"result deadline[^.]{0,40}?(\w+\s+\d{1,2}(?:,\s*\d{4})?)",
        r"by\s+(\w+\s+\d{1,2}(?:,\s*\d{4})?)",
    ]
    for pat in deadline_patterns:
        m = re.search(pat, q)
        if m:
            spec.result_deadline = m.group(1)
            break

    # Varied element inference
    if re.search(r"text-only A/B test for the ([^.?]+)", q):
        spec.varied_element = "primary copy"
    elif re.search(r"(?:test|tests|testing) whether (?:an? |the )?(.+?)(?: makes| improves| helps| would| can|\.|,|$)", q):
        spec.varied_element = "primary copy"
    elif re.search(r"design a (?:comparison|test) (?:that tests )?(?:whether )?(.+?)(?:\.|$)", q):
        spec.varied_element = "primary copy"
    elif re.search(r"try (an? earlier [^.?]+)", q):
        spec.varied_element = "opening line"
    elif re.search(r"(?:surface|surfaces|test) the ([^.?]+check[^.?]*)", q):
        spec.varied_element = "primary copy"
    elif re.search(r"test the (?:second|next) variant", q):
        spec.varied_element = "primary copy"
    elif re.search(r"(?:buy|run|fund) the ([^.?]*?(?:opening|test|edit))", q):
        spec.varied_element = "primary copy"

    # Media-specific
    if re.search(r"\bcrop|still|image|shot|framing|cup|composition|render\b", q):
        spec.varied_element = "image framing"
        spec.creative_element = "image framing"
    elif re.search(r"\bvideo|opening shot|segment|timestamp|cut\b", q):
        spec.varied_element = "video opening"
        spec.creative_element = "video opening"
    elif re.search(r"\bopening|lead|first line|earlier\b", q):
        spec.varied_element = "opening line"
        spec.creative_element = "opening line"
    elif re.search(r"\bcopy|message|sentence|prompt|instruction|example|benefit|step|price|offer|wording|text\b", q):
        spec.varied_element = "primary copy"
        spec.creative_element = "primary copy"

    # Peer/benchmark
    if re.search(r"\bpeer creative\b|\bidea from the peer\b|\bborrow (?:that|the) angle\b", q):
        spec.use_peer_creative = True
        for hook in ["free delivery", "free shipping", "cash on delivery", "easy returns", "discount", "trial", "demo", "download"]:
            if hook in q:
                spec.peer_incentive = hook
                break

    # Timestamp reference
    ts_match = re.search(r"(\d{2}:\d{2}(?:\.\d+)?)[–-](\d{2}:\d{2}(?:\.\d+)?)", question)
    if ts_match:
        spec.creative_reference = f"{ts_match.group(1)}–{ts_match.group(2)}"

    # Second sentence specific
    if re.search(r"second sentence|verification|verify|check the result|expected output", q):
        spec.creative_element = "second sentence of the copy"

    # CTA
    if re.search(r"\bCTA\b|button|call to action", q):
        spec.creative_element = "call to action"

    # Language
    if re.search(r"language|translation|marathi|hindi|english", q):
        spec.creative_element = "ad copy language"

    return spec


def _extract_with_llm(question: str, brief: str = "") -> TestSpec:
    """LLM-based extraction (requires GEMINI_API_KEY). Falls back to regex."""
    try:
        from .gemini_client import generate_json, get_config
        config = get_config()
        if config is None:
            return _extract_with_regex(question)

        prompt = f"""Extract structured test specification from this marketing budget question.

Campaign Brief Context:
{brief[:2000] if brief else "Not provided"}

Question:
{question}

Return ONLY valid JSON matching this schema:
{{
  "wants_test": boolean,
  "wants_analyzed": boolean,
  "wants_creative": boolean,
  "varied_element": string|null,           // What changes: "opening line", "video opening", "image framing", "primary copy", "call to action", "ad copy language", "second sentence of the copy"
  "held_fixed": string[],                  // What stays same: "audience", "offer", "placement", "delivery dates", "copy", "CTA", "media", "spend per arm"
  "arms": string[],                        // Arm descriptions if specified
  "per_arm_usd": number|null,              // Media cost per arm
  "setup_fee_usd": number|null,            // One-time setup fee
  "required_per_arm": number|null,         // Minimum sample size per arm
  "delivery_days": number|null,            // Days to deliver required impressions
  "review_days": number|null,              // Days for reporting after delivery
  "start_date": string|null,               // "day zero" or date like "Oct 15"
  "result_deadline": string|null,          // Date like "Oct 20"
  "decision_rule_hint": string|null,       // What would make you switch
  "creative_element": string|null,         // Same as varied_element but for creative rec
  "creative_reference": string|null,       // Timestamp, image detail, copy line
  "creative_change": string|null,          // What to change
  "use_peer_creative": boolean,
  "peer_incentive": string|null,
  "conditional_on_zero": boolean
}}"""

        data = generate_json(prompt, config)
        if "error" in data or not isinstance(data, dict):
            return _extract_with_regex(question)

        spec = TestSpec(**{k: v for k, v in data.items() if k in TestSpec.__dataclass_fields__})
        spec.source = "llm"
        return spec
    except Exception:
        return _extract_with_regex(question)


def parse_question(question: str, brief: str = "") -> TestSpec:
    """Main entry point — parses question into TestSpec.

    Uses LLM if API key configured, otherwise regex fallback.
    """
    return _extract_with_llm(question, brief)


if __name__ == "__main__":
    import sys
    q = sys.argv[1] if len(sys.argv) > 1 else "Propose a test of the opening line at $25 per arm with $10 setup fee. Result needed by Oct 20."
    spec = parse_question(q)
    print(json.dumps(spec.to_dict(), indent=2))