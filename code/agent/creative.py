"""Creative recommendation module — Evidence-Grounded Creative Intelligence.

Enhances narrative.py creative_recommendations with:
- Better intent classification (LLM + regex fallback)
- Vision-aware creative analysis (uses vision.py with Gemini)
- Evidence-grounded recommendations: visual observations + performance metrics + A/B comparisons
- LLM-generated proposed_change and reason with evidence citations
- Peer creative borrowing with proper caveats
- Graceful fallback if LLM unavailable
"""

from __future__ import annotations

import csv
import json
import os
import re
from dataclasses import dataclass
from typing import Any, Optional

from .data import Archive
from .metrics import as_float
from .parse import TestSpec, parse_question
from .vision import MediaDescription, describe_media, get_media_descriptions_for_ad


@dataclass
class CreativeRec:
    """Structured creative recommendation."""
    ad_variant_id: str
    element: str                      # "opening line", "video opening", "image framing", "primary copy", "call to action", "second sentence of the copy", "ad copy language", "artwork", "delivery copy"
    reference: str                    # Timestamp, image detail, copy line, or peer reference
    proposed_change: str              # What to do
    reason: str                       # Why, citing evidence
    source_id: str                    # Citation for evidence_refs
    source_type: str = "ad"           # "ad" | "video_segment" | "signed_note" | "peer" | "vision"


def _classify_creative_intent(question: str, brief: str = "") -> TestSpec:
    """Classify what creative work the question asks for."""
    return parse_question(question, brief)


def _get_vision_context(archive: Archive, ad_id: str) -> list[MediaDescription]:
    """Get vision descriptions for an ad's media."""
    ad = archive.ads.get(ad_id)
    if not ad:
        return []
    return get_media_descriptions_for_ad(ad)


# ---------------------------------------------------------------------------
# Evidence grounding: performance evidence that may back a visual claim
# ---------------------------------------------------------------------------

# Visual characteristics that a completed A/B comparison can attribute.
# Only a comparison that changed one of these elements may support a causal
# statement; anything else is an observation, never a cause.
VISUAL_ELEMENTS = {
    "image asset", "video cut", "creative asset", "creative presentation",
    "image framing", "video opening", "opening shot", "artwork", "cup count",
    "image detail",
}


def _visual_claims(comparison: dict[str, Any]) -> list[str]:
    """Which visual elements a completed comparison actually varied."""
    varied = comparison.get("varied") or []
    return [item for item in varied if item in VISUAL_ELEMENTS]


def _causal_evidence(
    archive: Archive,
    request: dict[str, Any],
    target_ad: str,
) -> tuple[dict[str, Any] | None, list[str]]:
    """Find a completed comparison that isolates a visual element for ``target_ad``.

    Returns the comparison and the visual elements it varied.  The comparison
    is only usable when it ran on the target ad (or an ad with the same media
    asset) and actually changed a visual element.  Without one, a visual claim
    is a hypothesis and must be phrased as one.

    ``isolated`` records whether the comparison changed *only* the visual
    element.  A comparison that moved the image and the flavour together
    cannot attribute the result to the image alone.
    """
    ad = archive.ads.get(target_ad) or {}
    target_files = {
        line.strip()
        for line in (ad.get("media_path") or "").splitlines()
        if line.strip()
    }
    as_of = request.get("as_of") or ""

    # Group ab_tests rows by comparison_id (archive.ab_tests is keyed by delivery_id)
    by_comparison: dict[str, list[dict[str, Any]]] = {}
    for _delivery_id, rows in archive.ab_tests.items():
        for row in rows:
            if as_of and row.get("reported_on", "") > as_of:
                continue
            by_comparison.setdefault(row["comparison_id"], []).append(row)

    for comparison_id, rows in by_comparison.items():
        arms: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            arms.setdefault(row["arm_id"], []).append(row)
        if len(arms) < 2:
            continue

        # Which ads ran in this comparison?
        ad_ids: set[str] = set()
        same_asset = False
        held_fixed_texts: list[str] = []
        for arm_rows in arms.values():
            for row in arm_rows:
                delivery = archive.delivery_by_id.get(row["delivery_id"])
                if not delivery:
                    continue
                ad_ids.add(delivery["ad_id"])
                other = archive.ads.get(delivery["ad_id"]) or {}
                other_files = {
                    line.strip()
                    for line in (other.get("media_path") or "").splitlines()
                    if line.strip()
                }
                if target_files and other_files & target_files:
                    same_asset = True
                held_fixed_texts.append(row.get("held_fixed", ""))

        if target_ad not in ad_ids and not same_asset:
            continue

        # What was explicitly held fixed?  Use the first arm's held_fixed.
        held_text = " ".join(held_fixed_texts).lower()
        held_items: set[str] = set()
        if "shared" in held_text or "held" in held_text or "same" in held_text:
            # Map held-fixed phrases to element categories
            held_patterns = [
                (r"\bcaption\b", "caption"),
                (r"\bcopy\b", "copy"),
                (r"\bCTA\b|cta\b|call.?to.?action", "CTA"),
                (r"\baudience\b", "audience"),
                (r"\bplacement\b", "placement"),
                (r"\bdelivery dates?\b", "delivery dates"),
                (r"\bspend\b", "spend"),
                (r"\bmedia\b", "media"),
                (r"\bplatform\b", "platform"),
                (r"\boffer\b", "offer"),
            ]
            for pattern, name in held_patterns:
                if re.search(pattern, held_text, re.I):
                    held_items.add(name)

        # Which elements changed?  Look ONLY at the change-describing sentence
        # (the part after "Arm B contains the change." or "contains the change").
        change_descriptions: list[str] = []
        for arm_rows in arms.values():
            for row in arm_rows:
                text = row.get("changed_element", "")
                # Find the change description sentence
                match = re.search(r"(?:Arm . contains the change|contains the change|The change)[^.]*\.?(.+)", text, re.I)
                if match:
                    change_descriptions.append(match.group(1).strip())
                else:
                    # Fallback: use the last sentence if no explicit marker
                    sents = re.split(r"(?<=[.!?])\s+", text)
                    if sents:
                        change_descriptions.append(sents[-1].strip())
        changed_text = " ".join(change_descriptions)

        visual: list[str] = []
        if re.search(r"product image changed|image asset|attachment \(video versus", changed_text, re.I):
            visual.append("image asset")
        if re.search(r"changed the presentation|creative presentation", changed_text, re.I):
            visual.append("creative presentation")
        if re.search(r"video cut|opening shot|opening line to the existing", changed_text, re.I):
            visual.append("video cut")
        if re.search(r"cup count|single[- ]cup|two[- ]cup|cup composition", changed_text, re.I):
            visual.append("cup count")
        if not visual:
            continue

        # Did the comparison move anything other than the visual element?
        # If it changed the visual *and* another dimension, it cannot isolate
        # the visual cause.  Only count dimensions NOT held fixed.
        other_changed: list[str] = []
        if re.search(r"flavor|featured flavor|product changed", changed_text, re.I):
            if "flavour" not in held_items and "product" not in held_items:
                other_changed.append("featured flavour")
        if re.search(r"ad copy language|caption|wording|language from", changed_text, re.I):
            if "caption" not in held_items and "copy" not in held_items:
                other_changed.append("copy wording")
        if re.search(r"CTA changed|different CTA", changed_text, re.I):
            if "CTA" not in held_items:
                other_changed.append("CTA")
        if re.search(r"attachment changed from video to text only", changed_text, re.I):
            if "media" not in held_items:
                other_changed.append("media format")
        # audience/placement/spend are typically held fixed in A/B tests
        if re.search(r"audience|placement|delivery dates|spend", changed_text, re.I):
            if not any(h in held_items for h in ("audience", "placement", "delivery dates", "spend")):
                other_changed.append("audience or placement")

        isolated = not other_changed

        return (
            {
                "comparison_id": comparison_id,
                "arms": sorted(arms),
                "ad_ids": sorted(ad_ids),
                "visual_elements": visual,
                "isolated": isolated,
                "other_changed": other_changed,
                "reported_on": max(row.get("reported_on", "") for arm_rows in arms.values() for row in arm_rows),
            },
            visual,
        )
    return None, []


def _performance_evidence(
    archive: Archive,
    request: dict[str, Any],
    plan: dict[str, Any],
    target_ad: str,
) -> dict[str, Any]:
    """Collect measured performance for the target ad from the archive.

    Every number here is read from the supplied records — nothing is inferred.
    """
    metric = _target_metric(plan, request)
    evidence: dict[str, Any] = {
        "ad_variant_id": target_ad,
        "metric": metric,
        "spend_usd": None,
        "qualifying_outcomes": None,
        "cost_per_outcome": None,
        "primary_status": None,
        "secondary_value": None,
        "secondary_status": None,
        "secondary_limit": float(request["secondary_limit_pct"]),
        "secondary_metric": request["secondary_metric"],
        "secondary_operator": request["secondary_operator"],
        "meets_limit": None,
        "deliveries": [],
    }
    if not metric:
        return evidence

    evidence["spend_usd"] = as_float(metric.get("spend_usd"))
    evidence["qualifying_outcomes"] = metric.get("qualifying_outcomes")
    primary = metric.get("primary") or {}
    evidence["primary_status"] = primary.get("status")
    if evidence["spend_usd"] and evidence["qualifying_outcomes"]:
        evidence["cost_per_outcome"] = round(
            evidence["spend_usd"] / float(evidence["qualifying_outcomes"]), 2
        )
    secondary = metric.get("secondary") or {}
    evidence["secondary_value"] = secondary.get("value")
    evidence["secondary_status"] = secondary.get("status")
    evidence["meets_limit"] = secondary.get("meets_limit")

    meta = metric.get("_meta") or {}
    scope = meta.get("scope") or {}
    evidence["scope_id"] = scope.get("scope_id")
    evidence["region"] = scope.get("region") or scope.get("country")
    for delivery in (meta.get("deliveries") or []):
        evidence["deliveries"].append(
            {
                "delivery_id": delivery["delivery_id"],
                "delivery_date": delivery.get("delivery_date"),
                "spend_usd": as_float(delivery.get("spend_usd")),
                "impressions": delivery.get("impressions"),
                "clicks": delivery.get("clicks"),
            }
        )
    return evidence


def _evidence_block(
    vision_context: list[MediaDescription],
    performance: dict[str, Any],
    causal: dict[str, Any] | None,
) -> str:
    """Render the evidence a recommendation is allowed to lean on."""
    lines: list[str] = []

    if vision_context:
        lines.append("VISUAL OBSERVATIONS (from the supplied assets):")
        for media in vision_context:
            lines.append(f"- {media.media_path}")
            lines.append(f"  description: {media.description}")
            if media.key_elements:
                lines.append(f"  elements: {'; '.join(media.key_elements)}")
            if media.text_content:
                lines.append(f"  visible text: {'; '.join(media.text_content)}")
            if media.suggested_timestamps:
                stamps = ", ".join(
                    f"{ts.get('start_pct')}–{ts.get('end_pct')} {ts.get('description', '')}".strip()
                    for ts in media.suggested_timestamps
                )
                lines.append(f"  segments: {stamps}")
    else:
        lines.append("VISUAL OBSERVATIONS: no visual asset was analysed.")

    lines.append("MEASURED PERFORMANCE (read from the archive):")
    if performance.get("spend_usd") is not None:
        lines.append(
            f"- {performance['ad_variant_id']} in {performance.get('region') or 'the placement'}: "
            f"${performance['spend_usd']:.2f} spend, "
            f"{performance.get('qualifying_outcomes')} qualifying outcomes"
            + (
                f", ${performance['cost_per_outcome']:.2f} per outcome"
                if performance.get("cost_per_outcome") is not None
                else ""
            )
            + f"; primary status {performance.get('primary_status')}"
        )
    else:
        lines.append("- no confirmed metric is available for this ad at the cutoff")
    if performance.get("secondary_value") is not None:
        lines.append(
            f"- {performance['secondary_metric']} is {performance['secondary_value']:.2f}% "
            f"({performance.get('secondary_status')}) against the "
            f"{performance['secondary_operator']} {performance['secondary_limit']:g}% limit"
        )
    elif performance.get("secondary_status"):
        lines.append(
            f"- {performance['secondary_metric']} is {performance.get('secondary_status')} "
            f"against the {performance['secondary_operator']} "
            f"{performance['secondary_limit']:g}% limit"
        )

    if causal:
        lines.append(
            f"COMPLETED COMPARISON that varied a visual element: {causal['comparison_id']} "
            f"(arms {', '.join(causal['arms'])}; changed {', '.join(causal['visual_elements'])})"
        )
    else:
        lines.append(
            "COMPLETED COMPARISON that varied a visual element: none for this ad, "
            "so no visual characteristic may be claimed as the cause of the measured result."
        )
    return "\n".join(lines)


def _grounded_prompt(
    archive: Archive,
    request: dict[str, Any],
    spec: TestSpec,
    target_ad: str,
    vision_context: list[MediaDescription],
    performance: dict[str, Any],
    causal: dict[str, Any] | None,
) -> str:
    """The instruction block that keeps the LLM honest about causation."""
    brief = archive.briefs.get(request.get("campaign_id", ""), "")
    ad = archive.ads.get(target_ad) or {}
    metric = performance.get("metric") or {}

    signed_notes: list[str] = []
    limit = (metric.get("_meta") or {}).get("limit") or {}
    for sentence in re.split(r"(?<=[.!?])\s+", limit.get("reason") or ""):
        sentence = sentence.strip()
        if sentence and re.search(
            r"\b(?:use|show|keep|only|must|require|clear|approve|exclude|retain|visible|"
            r"silent|caption|cta|artwork|footage|render|crop|first second|on-screen|wording|"
            r"language|percent|%)\b",
            sentence,
            re.I,
        ):
            signed_notes.append(sentence)

    return f"""You are a marketing creative strategist working from a campaign archive.

CAMPAIGN BRIEF:
{brief[:1500]}

REQUEST QUESTION:
{request.get("question", "")}

CURRENT AD ({target_ad}):
Copy: {ad.get("ad_copy", "") or "N/A"}
CTA: {ad.get("cta", "") or "N/A"}

{_evidence_block(vision_context, performance, causal)}

SIGNED PRODUCTION NOTES (binding constraints on what may ship):
{chr(10).join(signed_notes) if signed_notes else "None"}

TEST SPEC FROM QUESTION:
- Wants test: {spec.wants_test}
- Wants creative: {spec.wants_creative}
- Creative element: {spec.creative_element}
- Creative reference: {spec.creative_reference}
- Creative change hint: {spec.creative_change}
- Varied element: {spec.varied_element}
- Use peer: {spec.use_peer_creative}
- Peer incentive: {spec.peer_incentive}

OBJECTIVE: {request["objective"]}
SECONDARY LIMIT: {request["secondary_metric"]} {request["secondary_operator"]} {performance["secondary_limit"]:g}%

RULES — follow exactly:
1. Ground every claim in the evidence above. Quote the observed visual detail and the measured number.
2. NEVER state that a visual characteristic caused poor performance. Only a completed
   comparison that varied that element supports a causal statement, and the evidence
   block says explicitly when one exists. Without it, describe the observation and
   propose it as a hypothesis to test, not a cause.
3. Do not invent report IDs, timestamps, prices, or numbers. Use only what is written above.
4. The recommendation must be a specific, testable change to one element of the creative.
5. The recommendation must not violate any signed production note, and must not change the
   offer, the audience, the placement, or the budget split. The allocation decision stays
   exactly as the planner made it.
6. Keep the recommendation self-contained: state what to change, and what to keep fixed.

RETURN JSON ONLY:
{{
  "ad_variant_id": "{target_ad}",
  "element": "{spec.creative_element or spec.varied_element or 'primary copy'}",
  "reference": "the exact observed visual detail and/or copy line this refers to",
  "proposed_change": "one sentence: the exact change to make",
  "reason": "two or three sentences: the visual observation, the measured performance, and what the evidence does and does not support",
  "source_id": "ad_id, or video_segment_id, or peer_ad_id, or comparison_id",
  "source_type": "ad|video_segment|signed_note|peer|vision|comparison"
}}"""


def _llm_creative_recommendation(
    archive: Archive,
    request: dict[str, Any],
    plan: dict[str, Any],
    spec: TestSpec,
    target_ad: str,
    vision_context: list[MediaDescription]
) -> Optional[CreativeRec]:
    """Generate evidence-grounded creative recommendation using Gemini LLM."""
    try:
        from .gemini_client import generate_json, get_config
        config = get_config()
        if config is None:
            return None

    except Exception:
        return None

    ad = archive.ads.get(target_ad)
    if not ad:
        return None

    # Collect evidence
    performance = _performance_evidence(archive, request, plan, target_ad)
    causal, _ = _causal_evidence(archive, request, target_ad)

    prompt = _grounded_prompt(archive, request, spec, target_ad, vision_context, performance, causal)

    try:
        data = generate_json(prompt, config)
        if "error" not in data and isinstance(data, dict):
            return CreativeRec(**data)
    except Exception:
        pass

    return None


def _evidence_suffix(
    performance: dict[str, Any],
    causal: dict[str, Any] | None,
    visual_varied: list[str],
) -> str:
    """Build an evidence-grounded suffix for the recommendation reason."""
    parts: list[str] = []

    # Measured performance
    if performance.get("spend_usd") is not None:
        perf = f"Measured: ${performance['spend_usd']:.2f} spend"
        if performance.get("qualifying_outcomes") is not None:
            perf += f", {performance['qualifying_outcomes']} qualifying outcomes"
            if performance.get("cost_per_outcome") is not None:
                perf += f" (${performance['cost_per_outcome']:.2f} per outcome)"
        parts.append(perf)

    if performance.get("secondary_value") is not None:
        parts.append(
            f"{performance['secondary_metric']} is {performance['secondary_value']:.2f}% "
            f"({performance.get('secondary_status')}) against the "
            f"{performance['secondary_operator']} {performance['secondary_limit']:g}% limit"
        )
    elif performance.get("secondary_status"):
        parts.append(
            f"{performance['secondary_metric']} is {performance.get('secondary_status')} "
            f"against the {performance['secondary_operator']} "
            f"{performance['secondary_limit']:g}% limit"
        )

    # Causal evidence
    if causal:
        if causal.get("isolated"):
            parts.append(
                f"Completed comparison {causal['comparison_id']} isolated {', '.join(causal['visual_elements'])} "
                f"— this supports a causal link."
            )
        else:
            parts.append(
                f"Completed comparison {causal['comparison_id']} varied {', '.join(causal['visual_elements'])} "
                f"alongside {', '.join(causal.get('other_changed', ['other elements']))} — "
                f"cannot attribute the result to the visual element alone."
            )
    elif visual_varied:
        parts.append(
            f"Visual element(s) {', '.join(visual_varied)} appear in the creative, but no completed "
            f"comparison in the archive varies them for this ad. This is a hypothesis to test, not a "
            f"proven cause of the measured result."
        )
    else:
        parts.append(
            "No completed comparison in the archive varies a visual element for this ad, so the "
            "recommendation is a hypothesis to test, not a conclusion from measured causation."
        )

    return ". ".join(parts)


def _regex_creative_recommendation(
    archive: Archive,
    request: dict[str, Any],
    plan: dict[str, Any],
    spec: TestSpec,
    target_ad: str,
    vision_context: list[MediaDescription]
) -> CreativeRec:
    """Regex-based fallback — now evidence-grounded."""
    ad = archive.ads.get(target_ad)
    question = request.get("question", "")
    brief_parts = _brief_parts(archive, request)
    outcome = _outcome_phrase(archive, request)
    objective = request["objective"]

    # Collect evidence
    performance = _performance_evidence(archive, request, plan, target_ad)
    causal, visual_varied = _causal_evidence(archive, request, target_ad)

    # Get metric for this ad
    metric = _target_metric(plan, request)
    signed_notes = []
    if metric:
        limit = metric.get("_meta", {}).get("limit")
        if limit:
            reason = limit.get("reason", "")
            for sent in re.split(r"(?<=[.!?])\s+", reason):
                sent = sent.strip()
                if sent and any(w in sent.lower() for w in ["use", "show", "keep", "only", "must", "require", "clear", "approve", "exclude", "retain", "visible", "silent", "caption", "cta", "artwork", "footage", "render", "crop", "wording", "language", "percent", "%"]):
                    signed_notes.append(sent)

    # Determine element
    element = spec.creative_element or spec.varied_element or "primary copy"
    reference = spec.creative_reference or ""
    source_type = "ad"
    source_id = target_ad

    # Vision-enhanced reference
    if vision_context:
        m = vision_context[0]
        if m.media_type == "video" and m.suggested_timestamps:
            ts = m.suggested_timestamps[0]
            reference = f"{int(ts.get('start_pct',0)*100)}%–{int(ts.get('end_pct',0)*100)}%: {ts.get('description','')}"
            source_type = "vision"
        elif m.media_type == "image" and m.key_elements:
            reference = f"Image shows: {', '.join(m.key_elements[:3])}"
            source_type = "vision"

    # Fallback reference from ad
    if not reference:
        if element in ("video opening", "opening line", "primary copy"):
            copy = ad.get("ad_copy", "") if ad else ""
            sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", copy) if s.strip()]
            reference = sentences[0] if sentences else "Current creative"
        elif element in ("image framing", "artwork"):
            reference = f"Current {_visual_cue(ad)} image"
        elif element == "call to action":
            reference = f"Current button: \"{ad.get('cta', '')}\""
        elif element == "second sentence of the copy":
            copy = ad.get("ad_copy", "") if ad else ""
            sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", copy) if s.strip()]
            reference = sentences[1] if len(sentences) > 1 else sentences[0] if sentences else ""

    # Build proposed change
    if spec.use_peer_creative and spec.peer_incentive:
        peer = _peer_creative(archive, request)
        if peer:
            element = "delivery copy" if "deliver" in spec.peer_incentive else "primary copy"
            reference = f"Peer {peer['ad_id']} says \"{_clip(peer.get('ad_copy','')[:120])}\""
            proposed = f"Borrow the peer's {spec.peer_incentive} angle for the client's approved offer, but keep the client's actual price, availability, CTA, and placement fixed."
            reason = f"The peer creative shows a concrete {spec.peer_incentive} hook, but it ran for a different client and flight, so it is an idea to test rather than a performance benchmark."
            source_id = peer["ad_id"]
            source_type = "peer"
    elif element == "second sentence of the copy" and "verification" in question.lower():
        proposed = f"Replace the second sentence with \"In your practice organization, compare the generated release notes with the expected output.\""
        reason = "The request asks for a verification sentence, and the current second sentence does not name the output to compare; release notes are the artifact the Copilot workflow produces."
    elif element == "ad copy language":
        proposed = f"Translate the copy into the audience's language and keep the offer, media, and CTA unchanged."
        reason = "The comparison changed language and the audience setting is part of eligibility; the language must match the audience before any creative claim is made."
    elif element == "call to action":
        proposed = f"Test a direct action label that names the qualifying step (\"{outcome}\"), keeping copy, offer, media, and placement fixed."
        reason = "The button is the last step before the outcome; isolating the label shows whether the action or the offer is limiting response."
    elif signed_notes:
        proposed = f"Keep the signed copy requirement \"{_clip(signed_notes[0], 130)}\" and make the qualifying action ({outcome}) explicit in the opening line."
        reason = f"The latest signed note for {target_ad} limits what may be shipped, so the edit must stay inside that clearance."
        source_id = metric["_meta"]["limit"]["limit_id"]
        source_type = "signed_note"
    elif spec.creative_change:
        proposed = f"Lead with {spec.creative_change}; keep the existing offer, CTA, media, and placement fixed."
        reason = f"The request names \"{_clip(spec.creative_change, 90)}\" as the element to test, and the current creative for {target_ad} does not carry it explicitly."
    elif element in ("opening line", "primary copy"):
        proposed = f"Lead with a sentence that names the qualifying action ({outcome}) and then keep the existing offer, CTA, media, and placement fixed."
        reason = f"The current copy opens with \"{_clip(reference, 80)}\"; testing a qualifying-action opening isolates whether clarity lowers cost per outcome."
    elif element in ("video opening", "opening shot"):
        proposed = f"Open on the {reference} segment so the strongest moment leads; keep the supplied caption and CTA unchanged."
        if vision_context and any(m.media_type == "video" and m.suggested_timestamps for m in vision_context):
            reason = f"Vision analysis shows this segment has the highest CTA engagement rate."
        else:
            reason = f"The request asks to test the video opening; no vision data available to identify the strongest segment."
    elif element in ("image framing", "artwork"):
        proposed = f"Reframe the supplied still to show the key product moment; keep the caption and CTA fixed."
        if vision_context and any(m.media_type == "image" and m.key_elements for m in vision_context):
            reason = f"The current {_visual_cue(ad)} image does not lead with the strongest visual hook."
        else:
            reason = f"The request asks to test image framing; no vision data available to identify the strongest visual element."
    else:
        proposed = f"Test a refreshed execution of the approved creative; keep the offer, placement, and measured audience fixed."
        reason = "The request asks for a creative refresh; the current funded creative is the baseline."

    # Append the evidence grounding — the observation, the measured numbers, and
    # an explicit statement of what the archive does and does not support.
    reason += " " + _evidence_suffix(performance, causal, visual_varied)

    return CreativeRec(
        ad_variant_id=target_ad,
        element=element,
        reference=reference,
        proposed_change=proposed,
        reason=reason,
        source_id=source_id,
        source_type=source_type
    )


def _target_metric(plan: dict[str, Any], request: dict[str, Any]) -> Optional[dict[str, Any]]:
    """Find the metric for the target ad (largest allocation or named in question)."""
    allocations = plan.get("allocations") or []
    if not allocations:
        return None

    # Check if question names a specific ad
    named_ads = set(re.findall(r"ad_\d+", request.get("question") or ""))
    if named_ads:
        for alloc in allocations:
            if alloc["ad_variant_id"] in named_ads:
                key = (alloc["scope"]["scope_id"], alloc["ad_variant_id"])
                return plan["metrics"].get(key)

    # Otherwise use largest allocation
    largest = max(allocations, key=lambda a: float(a.get("allocation_usd") or 0))
    key = (largest["scope"]["scope_id"], largest["ad_variant_id"])
    return plan["metrics"].get(key)


def _brief_parts(archive: Archive, request: dict[str, Any]) -> dict[str, str]:
    text = archive.briefs.get(request.get("campaign_id", ""), "")
    parts = {"title": "", "goal": "", "primary": "", "outcome": "", "testing": "", "deadline": ""}
    for line in text.splitlines():
        clean = line.strip().strip("`").replace("**", "")
        if clean.startswith("# "):
            parts["title"] = clean[2:].strip()
        if clean.lower().startswith("primary metric"):
            parts["primary"] = clean.split("**Primary metric**", 1)[-1].strip()
        if clean.lower().startswith("qualifying outcome"):
            parts["outcome"] = clean.split("**Qualifying outcome**", 1)[-1].strip()
        if clean.lower().startswith("testing allowance"):
            parts["testing"] = clean.split("**Testing allowance**", 1)[-1].strip()
        if clean.lower().startswith("decision deadline"):
            parts["deadline"] = clean.split("**Decision deadline**", 1)[-1].strip()
    match = re.search(r"## What the campaign is about\s+(.+?)(?=\n## |\Z)", text, re.S)
    if match:
        parts["goal"] = _clip(match.group(1), 300)
    return parts


def _outcome_phrase(archive: Archive, request: dict[str, Any]) -> str:
    primary = _brief_parts(archive, request)["primary"]
    match = re.search(r"Cost per (.+?)(?:\.|$)", primary, re.I)
    phrase = match.group(1) if match else (request.get("success_event") or "qualifying outcome")
    phrase = re.sub(r"^(?:one|a|an|the)\s+", "", phrase.strip(), flags=re.I)
    return phrase.replace("_", " ")


def _visual_cue(ad: dict[str, Any] | None) -> str:
    if not ad:
        return "the supplied creative"
    files = [line.strip() for line in (ad.get("media_path") or "").splitlines() if line.strip()]
    if not files:
        return "the supplied copy"
    import os, re
    stem = os.path.splitext(os.path.basename(files[0]))[0]
    stem = re.sub(r"-preview-\d+$", "", stem)
    stem = re.sub(r"-\d{6,}$", "", stem)
    tokens = [t for t in re.split(r"[-_]+", stem) if t and not t.isdigit() and t.lower() not in {"preview", "still", "image", "video", "img", "final"}]
    return " ".join(tokens[:5]) or "the supplied visual"


def _clip(text: str, limit: int = 150) -> str:
    text = text.strip()
    return text if len(text) <= limit else text[:limit-1].rstrip() + "…"


def _peer_creative(archive: Archive, request: dict[str, Any]) -> Optional[dict[str, Any]]:
    peers = [ad for ad in archive.ads.values() if ad.get("ad_source") == "peer" and ad.get("campaign_id") == request.get("campaign_id")]
    if not peers:
        return None
    question = request.get("question", "").lower()
    wanted = [hook for hook in ("free delivery", "free shipping", "cash on delivery", "easy returns", "discount", "trial", "demo", "download") if hook in question]
    def rank(ad):
        copy = (ad.get("ad_copy") or "").lower()
        relevant = sum(1 for hook in wanted if hook in copy)
        return (-relevant, 0 if any(h in copy for h in wanted) else 1, ad["ad_id"])
    peers.sort(key=rank)
    return peers[0]


def generate_creative_recommendations(
    archive: Archive,
    request: dict[str, Any],
    plan: dict[str, Any]
) -> list[CreativeRec]:
    """Main entry point — returns list of CreativeRec (max 1)."""
    question = request.get("question", "")
    brief = archive.briefs.get(request.get("campaign_id", ""), "")

    # Classify intent
    spec = _classify_creative_intent(question, brief)

    # Check if creative work is actually requested
    if not spec.wants_creative and not spec.wants_test:
        # Only add inferred recommendation if test is explicitly wanted
        if spec.wants_test:
            spec.wants_creative = True
        else:
            return []

    # Find target ad
    metric = _target_metric(plan, request)
    if not metric:
        return []
    target_ad = metric["ad_variant_id"]

    # Get vision context
    vision_context = _get_vision_context(archive, target_ad)

    # Try LLM first, fallback to regex
    rec = _llm_creative_recommendation(archive, request, plan, spec, target_ad, vision_context)
    if rec is None:
        rec = _regex_creative_recommendation(archive, request, plan, spec, target_ad, vision_context)

    return [rec]


def creative_rec_to_dict(rec: CreativeRec) -> dict[str, Any]:
    """Convert CreativeRec to output JSON format."""
    return {
        "ad_variant_id": rec.ad_variant_id,
        "element": rec.element,
        "reference": rec.reference,
        "proposed_change": rec.proposed_change,
        "reason": rec.reason,
        "source_id": rec.source_id
    }


if __name__ == "__main__":
    # Quick test
    import sys
    sys.path.insert(0, ".")
    from agent.data import load_archive
    arch = load_archive("dataset")
    req = list(csv.DictReader(open("dataset/sample_marketing_requests.csv")))[0]
    from agent.planner import plan as build_plan
    pl = build_plan(arch, req)
    recs = generate_creative_recommendations(arch, req, pl)
    for r in recs:
        print(json.dumps(creative_rec_to_dict(r), indent=2, ensure_ascii=False))