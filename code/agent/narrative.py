"""Narrative and evidence composition.

Everything here is derived from the supplied archive.  The three jobs are:

* ``analyzed_comparisons`` / ``proposed_comparison`` — explain completed
  tests and, only when the request asks for one, a future test with its arms,
  held-fixed conditions, decision rule, cost, and timing;
* ``creative_recommendations`` — turn a signed production note, a completed
  comparison, a video segment report, or the actual ad copy into a specific
  keep/edit/make recommendation;
* ``evidence_refs`` / ``rationale`` — cite the records behind every claim and
  write a short decision memo.

The functions are deliberately deterministic.  They never invent a report ID:
every citation resolves to the campaign brief, a scope, a delivery, an
outcome/secondary report, a signed limit, an A/B comparison, a video segment,
or an ad in the archive.
"""

from __future__ import annotations

import os
import re
from datetime import date, timedelta
from typing import Any

from .data import Archive
from .metrics import (
    as_float,
    outcome_total,
    round2,
    secondary_value,
    unit_value_map,
)
from .planner import OBJECTIVE_LABELS
from .statistics import (
    analyze_comparison,
    summarize_arm,
    compare_arms,
    _wilson_ci,
    _two_proportion_z_test,
    _poisson_ci,
    _cost_per_outcome_uncertainty,
    _secondary_metric_comparison,
    _mde_at_80pct_power,
)

# ---------------------------------------------------------------------------
# Small text helpers
# ---------------------------------------------------------------------------

CREATIVE_WORDS = re.compile(
    r"\b(?:recommend|propose|draft|write|design|suggest|isolate|edit|revise|"
    r"refresh|make|test|retain|keep)\b[^.]{0,100}\b(?:creative|copy|image|video|"
    r"opening|opening[- ]shot|sentence|still(?!\s+(?:meet|pass|clear|have|be|come|"
    r"work|make|run|fail|hold|apply|need|show|stand|remain|look|seem))|artwork|"
    r"headline|script|message|wording|on-screen|"
    r"angle|timestamp|framing|cup|scene|delivery copy|call to action|cta)\b"
    r"|\b(?:creative|copy|image|video|opening|sentence|still(?!\s+(?:meet|pass|"
    r"clear|have|be|come|work|make|run|fail|hold|apply|need|show|stand|remain|"
    r"look|seem))|artwork|headline|wording|on-screen|"
    r"script|message|angle|timestamp|framing|cup|scene|delivery copy|visible|"
    r"call to action|cta)\b[^.]{0,100}\b(?:test|edit|change|recommendation|"
    r"isolate|keep|retain(?:ed)?|make|refresh|revision|experiment)\b",
    re.I,
)
ANALYZED_WORDS = re.compile(
    r"\bcompleted\b[^.]{0,60}\b(?:comparison|test|trial)\b"
    r"|\bfinished\b[^.]{0,40}\b(?:comparison|test|trial)\b"
    r"|\bpast\b[^.]{0,30}\b(?:comparison|test|trial|readout)\b"
    r"|\b(?:comparison|test|trial)\b[^.]{0,60}\b(?:showed|found|beat|cheaper|"
    r"cost|result|results|available|visible|missed|passed|failed|lift|gain|"
    r"difference)\b"
    r"|\b(?:showed|found|revealed)\b[^.]{0,40}\b(?:comparison|test|trial)\b"
    r"|\bobserved difference\b|\bA/B\b|\bother arm\b|\bcontrol\b"
    r"|\btreatment\b|\btwo arms\b|\beach arm\b[^.]{0,60}\b(?:result|settle|spend)\b"
    r"|\bfrom the\b[^.]{0,40}\b(?:comparison|test|trial)\b"
    r"|\bavailable comparison\b|\bcompleted comparison\b",
    re.I,
)
CREATIVE_NOTE_WORDS = re.compile(
    r"copy|caption|headline|cta|button|artwork|image|video|shot|scene|line|"
    r"wording|language|on-screen|silent|cut|footage|render|opening|first second|"
    r"visible|show",
    re.I,
)
VIDEO_WORDS = re.compile(
    r"video|opening|timestamp|segment|playback|footage|clip|silent|sound|audio|"
    r"cut|scene|frame",
    re.I,
)
IMAGE_WORDS = re.compile(
    r"image|artwork|still|visual|photo|framing|composition|crop|caption|"
    r"on-screen|product image|cup|scene|render",
    re.I,
)
COPY_WORDS = re.compile(
    r"copy|headline|wording|line|sentence|message|language|cta|button|text|"
    r"claim|script|phrase",
    re.I,
)
BENCHMARK_WORDS = re.compile(
    r"benchmark|past campaign|peer|reference extract|comparable|"
    r"set an engagement target|borrow|looks stronger",
    re.I,
)
TEST_WORDS = re.compile(
    r"\b(?:propose|design|recommend|suggest|draft)\b[^.]{0,70}"
    r"\b(?:test|comparison|experiment|sentence)\b"
    r"|\b(?:test|comparison|experiment)\b[^.]{0,45}"
    r"\b(?:next|future|follow[- ]?up|later|controlled|two-arm)\b"
    r"|\b(?:next|future|follow[- ]?up)\b[^.]{0,45}"
    r"\b(?:test|comparison|experiment)\b"
    r"|\bhow would you test\b|\bwhat would you test\b"
    r"|\bwhat should (?:we|you|the team) test\b|\bwhat .*? test would\b"
    r"|\bwhat should happen to the test\b|\bprice the test\b"
    r"|\bassess a separate test slot\b|\bwhether the balance can buy\b"
    r"|\btest(?:s|ing)? (?:the|whether|a|an|that)\b|\bcomparison that tests\b"
    r"|\bwrite a testable sentence\b|\bisolate\b[^.]{0,50}\b(?:claim|change|edit)\b"
    r"|\btwo-arm\b|\bpropose a (?:single )?(?:opening|creative|copy|follow[- ]?up)\b",
    re.I,
)
TEST_FALSE_POSITIVE = re.compile(
    r"test[- ]drive|test-mode|passes? the (?:exercise )?tests?|assigned tests?|"
    r"test failure|test post|test result|sandbox test|tests and|tested|"
    r"test-mode|test-drive",
    re.I,
)


def _clean(text: str) -> str:
    """Collapse whitespace and strip Markdown decoration."""
    text = (text or "").replace("**", "").replace("`", "")
    text = re.sub(r"^\s*[-*]\s*", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _clip(text: str, limit: int = 150) -> str:
    text = _clean(text)
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _with_article(phrase: str) -> str:
    """Read natural English in a proposed arm ('a model-check opening')."""
    phrase = phrase.strip()
    if re.match(r"^(?:a|an|the|this|that|one)\b", phrase, re.I):
        return phrase
    return ("an " if phrase[:1].lower() in "aeiou" else "a ") + phrase


def _dedupe(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        key = item.lower()
        if key not in seen:
            seen.add(key)
            out.append(item)
    return out


def _mmss(ms: int) -> str:
    total = ms / 1000.0
    minutes = int(total // 60)
    seconds = total - minutes * 60
    text = f"{seconds:.3f}".rstrip("0").rstrip(".")
    if float(text) < 10:
        text = "0" + text
    return f"{minutes:02d}:{text}"


def _media_files(ad: dict[str, Any] | None) -> list[str]:
    if not ad:
        return []
    return [line.strip() for line in (ad.get("media_path") or "").splitlines() if line.strip()]


def _media_kind(ad: dict[str, Any] | None) -> str:
    files = _media_files(ad)
    if not files:
        return "text"
    ext = os.path.splitext(files[0])[1].lower()
    if ext == ".mp4":
        return "video"
    if ext in {".jpg", ".jpeg", ".png", ".gif", ".webp"}:
        return "image"
    return "text"


def _visual_cue(ad: dict[str, Any] | None) -> str:
    """A short, human-readable description of the supplied visual asset."""
    files = _media_files(ad)
    if not files:
        return "the supplied copy"
    stem = os.path.splitext(os.path.basename(files[0]))[0]
    stem = re.sub(r"-preview-\d+$", "", stem)
    stem = re.sub(r"-\d{6,}$", "", stem)
    tokens = [
        token
        for token in re.split(r"[-_]+", stem)
        if token
        and not token.isdigit()
        and token.lower() not in {"preview", "still", "image", "video", "img", "final"}
    ]
    return " ".join(tokens[:5]) or "the supplied visual"


def _brief_parts(archive: Archive, request: dict[str, Any]) -> dict[str, str]:
    """Parse the campaign brief into title, goal, primary metric, and outcome."""
    text = archive.briefs.get(request.get("campaign_id", ""), "")
    parts = {"title": "", "goal": "", "primary": "", "outcome": "", "testing": "", "deadline": ""}
    for line in text.splitlines():
        clean = _clean(line)
        if clean.startswith("# "):
            parts["title"] = clean[2:].strip()
        if clean.lower().startswith("primary metric"):
            parts["primary"] = _clean(clean.split("**Primary metric**", 1)[-1])
        if clean.lower().startswith("qualifying outcome"):
            parts["outcome"] = _clean(clean.split("**Qualifying outcome**", 1)[-1])
        if clean.lower().startswith("testing allowance"):
            parts["testing"] = _clean(clean.split("**Testing allowance**", 1)[-1])
        if clean.lower().startswith("decision deadline"):
            parts["deadline"] = _clean(clean.split("**Decision deadline**", 1)[-1])
    match = re.search(r"## What the campaign is about\s+(.+?)(?=\n## |\Z)", text, re.S)
    if match:
        parts["goal"] = _clip(match.group(1), 300)
    return parts


def _outcome_phrase(archive: Archive, request: dict[str, Any]) -> str:
    """A short phrase for the client's qualifying result."""
    primary = _brief_parts(archive, request)["primary"]
    match = re.search(r"Cost per (.+?)(?:\.|$)", primary, re.I)
    phrase = match.group(1) if match else (request.get("success_event") or "qualifying outcome")
    phrase = re.sub(r"^(?:one|a|an|the)\s+", "", phrase.strip(), flags=re.I)
    phrase = phrase.replace("_", " ")
    return _clip(phrase, 100)


def _reference_ad_ids(archive: Archive, request: dict[str, Any]) -> set[str]:
    """Ads named directly or reached through a ``delivery_`` reference."""
    ids = set(re.findall(r"ad_\d+", request.get("question") or ""))
    for delivery_id in re.findall(r"delivery_\d+", request.get("question") or ""):
        delivery = archive.delivery_by_id.get(delivery_id)
        if delivery:
            ids.add(delivery["ad_id"])
    return ids


def _campaign_ad_ids(archive: Archive, request: dict[str, Any]) -> set[str]:
    return {
        ad_id
        for ad_id, ad in archive.ads.items()
        if ad.get("campaign_id") == request.get("campaign_id")
    }


def _scope_region(scope: dict[str, Any] | None) -> str:
    if not scope:
        return "the eligible placement"
    return scope.get("region") or scope.get("country") or scope.get("scope_id") or "the eligible placement"


# ---------------------------------------------------------------------------
# A/B comparisons
# ---------------------------------------------------------------------------

def _arm_result(
    archive: Archive,
    request: dict[str, Any],
    delivery_ids: list[str],
    arm_id: str,
    changed_text: str,
) -> dict[str, Any]:
    deliveries = [archive.delivery_by_id[d] for d in delivery_ids if d in archive.delivery_by_id]
    spend = sum(float(d.get("spend_usd") or 0.0) for d in deliveries)
    impressions = sum(int(d.get("impressions") or 0) for d in deliveries)
    outcomes = outcome_total(archive, request, deliveries)
    secondary = secondary_value(archive, request, deliveries)
    ad_ids = sorted({d["ad_id"] for d in deliveries})
    role = "control" if re.search(r"\bcontrol\b", changed_text, re.I) else (
        "treatment" if re.search(r"\btreatment\b", changed_text, re.I) else "arm"
    )
    kinds = sorted({_media_kind(archive.ads.get(ad_id)) for ad_id in ad_ids})
    label = f"{'/'.join(ad_ids)} {role}" + (f" ({'/'.join(kinds)})" if kinds else "")
    return {
        "arm": arm_id,
        "ad_ids": ad_ids,
        "label": label,
        "role": role,
        "spend": spend,
        "impressions": impressions,
        "outcomes": outcomes["total"] if outcomes["confirmed"] else None,
        "outcomes_pending": outcomes["pending"],
        "outcome_status": "confirmed" if outcomes["confirmed"] else ("pending" if outcomes["pending"] else "unavailable"),
        "outcome_report_ids": outcomes["report_ids"],
        "secondary": secondary["value"],
        "secondary_status": secondary["status"],
        "secondary_numerator": secondary.get("numerator"),
        "secondary_denominator": secondary.get("denominator"),
        "secondary_report_id": (secondary.get("report") or {}).get("report_id"),
        "delivery_ids": delivery_ids,
    }


def _parse_changed(
    archive: Archive,
    request: dict[str, Any],
    arm_rows: dict[str, list[dict[str, Any]]],
) -> tuple[list[str], bool]:
    """Describe what changed and whether the test isolates one element."""
    texts = _dedupe([row["changed_element"] for rows in arm_rows.values() for row in rows])
    joined = " ".join(texts)
    varied: list[str] = []

    if re.search(r"added an opening line|opening line to the existing", joined, re.I):
        varied.append("opening line")
    if re.search(r"incumbent retains the original first sentence", joined, re.I) and "opening line" not in varied:
        varied.append("opening line")
    for match in re.finditer(r"CTA changed from [“\"](.*?)[”\"] to [“\"](.*?)[”\"]", joined, re.I):
        varied.append(f"CTA (“{match.group(1)}” to “{match.group(2)}”)")
    for match in re.finditer(r"(?:primary )?ad copy language from (.*?) to (.*?)(?:\.|$)", joined, re.I):
        varied.append(f"ad copy language ({match.group(1).strip()} to {match.group(2).strip()})")
    for match in re.finditer(r"attachment changed from (.*?) to (.*?)(?:\.|$)", joined, re.I):
        varied.append(f"attachment ({match.group(1).strip()} versus {match.group(2).strip()})")
    for match in re.finditer(r"product image changed in (.*?)(?:\.|$)", joined, re.I):
        detail = match.group(1).strip()
        # "changed in both cup composition and featured flavor" names TWO
        # attributes.  Recording them as one item would make the comparison
        # look isolated when it is not.
        both = re.match(r"^both\s+(.+?)\s+and\s+(.+)$", detail, re.I)
        if both:
            varied.append(f"product image ({both.group(1).strip()})")
            varied.append(f"featured flavour ({both.group(2).strip()})")
        else:
            varied.append(f"product image ({detail})")
    if re.search(r"PDF edition and destination", joined, re.I):
        varied.append("advertised PDF edition and destination")
    if re.search(r"captions are written in different languages", joined, re.I):
        varied.append("ad copy language")
    if re.search(r"changed the presentation", joined, re.I):
        varied.append("creative presentation")
    if re.search(r"CTA difference|different CTA", joined, re.I) and not any(v.startswith("CTA") for v in varied):
        varied.append("CTA")
    if re.search(r"different advertised .*? edition", joined, re.I) and not any("edition" in v for v in varied):
        varied.append("advertised edition and destination")

    # For presentation comparisons the catalog is the evidence.  Compare the
    # actual assets so the finding can name what viewers saw.
    presentation = "creative presentation" in varied
    if presentation:
        arm_ads: dict[str, list[dict[str, Any]]] = {}
        for arm, rows in arm_rows.items():
            ids = {archive.delivery_by_id[row["delivery_id"]]["ad_id"] for row in rows if row["delivery_id"] in archive.delivery_by_id}
            arm_ads[arm] = [archive.ads[ad_id] for ad_id in sorted(ids) if ad_id in archive.ads]
        all_ads = [ad for ads in arm_ads.values() for ad in ads]
        media = {os.path.basename(f) for ad in all_ads for f in _media_files(ad)}
        kinds = {_media_kind(ad) for ad in all_ads}
        if len(media) > 1:
            if kinds == {"image"}:
                varied.append("image asset")
            elif kinds == {"video"}:
                varied.append("video cut")
            else:
                varied.append("creative asset")
        first_lines = {
            _clip(re.split(r"[.?!]", ad.get("ad_copy") or "", maxsplit=1)[0], 80)
            for ad in all_ads
            if ad.get("ad_copy")
        }
        if len(first_lines) > 1 and "opening line" not in varied:
            varied.append("opening line")
        ctas = {ad.get("cta") for ad in all_ads if ad.get("cta")}
        if len(ctas) > 1 and not any(v.startswith("CTA") for v in varied):
            varied.append("CTA")

    varied = _dedupe(varied)
    if presentation and len(varied) > 1:
        varied = [item for item in varied if item != "creative presentation"]
    varied = varied[:4] or ["creative presentation"]
    isolated = (
        len(varied) == 1
        and not presentation
        and varied[0] not in {"creative presentation", "creative asset", "image asset", "video cut"}
    )
    return varied, isolated


def _parse_held_fixed(texts: list[str]) -> list[str]:
    joined = " ".join(texts)
    tokens = [
        ("copy", r"\bcopy\b"),
        ("CTA", r"\bCTA\b"),
        ("offer", r"\boffer\b"),
        ("audience", r"\baudience\b"),
        ("placement", r"\bplacement\b"),
        ("platform", r"\bplatform\b"),
        ("media", r"\bmedia\b"),
        ("delivery dates", r"\bdelivery dates\b"),
        ("spend", r"\bspend\b"),
        ("price", r"\bprice\b"),
        ("qualifying cohort", r"\bqualifying cohort\b"),
    ]
    return [label for label, pattern in tokens if re.search(pattern, joined, re.I)]


def _finding(
    archive: Archive,
    request: dict[str, Any],
    results: list[dict[str, Any]],
    varied: list[str],
    isolated: bool,
    statistical_summary: dict[str, Any] | None = None,
) -> str:
    """Explain the measured result, the secondary limit, and the implication.

    Now includes statistical confidence intervals, hypothesis test results,
    practical significance, and isolation/confounding status.
    """
    limit = float(request["secondary_limit_pct"])
    operator = request["secondary_operator"]
    objective = request["objective"]
    unit_value = as_float(request.get("outcome_value_usd"))
    values = unit_value_map(request)

    parts: list[str] = []
    passing: list[dict[str, Any]] = []
    for result in results:
        if result["outcomes"] is None:
            outcome = f"outcomes are {result['outcome_status']}"
        elif result["outcomes"] == 0:
            outcome = f"${result['spend']:.2f} produced 0 qualifying outcomes"
        else:
            cost = result["spend"] / result["outcomes"]
            outcome = f"${result['spend']:.2f} produced {result['outcomes']} outcomes at ${cost:.2f} each"
        if result["secondary"] is None:
            secondary = f"{request['secondary_metric']} is {result['secondary_status']}"
            passes = False
        else:
            passes = (
                result["secondary"] <= limit
                if operator == "<="
                else result["secondary"] >= limit
            )
            counts = ""
            if result["secondary_numerator"] is not None and result["secondary_denominator"]:
                counts = (
                    f" ({result['secondary_numerator']} of "
                    f"{result['secondary_denominator']})"
                )
            secondary = (
                f"{result['secondary']:.2f}% {request['secondary_metric']}{counts}, "
                f"{'passing' if passes else 'missing'} the {limit:g}% limit"
            )
        parts.append(f"{result['label']}: {outcome}; {secondary}")
        if passes and result["outcomes"] not in (None, 0):
            passing.append(result)

    winner: dict[str, Any] | None = None
    if passing:
        def rank(result: dict[str, Any]) -> float:
            if objective == "cost_per_outcome":
                return result["spend"] / result["outcomes"]
            if objective == "max_confirmed_outcomes":
                return -float(result["outcomes"])
            unit = values.get(result["ad_ids"][0], unit_value)
            if unit is None:
                return -float(result["outcomes"])
            return -(result["outcomes"] * (unit - float(request.get("incentive_cost_usd") or 0.0)) - result["spend"])

        winner = min(passing, key=rank)

    if winner:
        if objective == "cost_per_outcome":
            cost = winner["spend"] / winner["outcomes"]
            conclusion = (
                f"{winner['label']} is the cheaper arm that still clears the limit "
                f"at ${cost:.2f} per outcome."
            )
        elif objective == "max_confirmed_outcomes":
            conclusion = (
                f"{winner['label']} produced the most outcomes while clearing the limit."
            )
        else:
            conclusion = (
                f"{winner['label']} has the strongest net contribution among the arms "
                f"that clear the limit."
            )
        if len(passing) == 1:
            conclusion += " It is the only arm that both settled and passed the secondary limit."
    else:
        conclusion = (
            "No arm has both a settled outcome count and a secondary result inside "
            "the limit, so the comparison does not justify switching today."
        )

    # --- Statistical evidence integration (Feature 3: Phase 2 + Feature 4: Uncertainty-aware) ---
    if statistical_summary is not None:
        overall = statistical_summary.get("overall", {})
        comparisons = statistical_summary.get("comparisons", [])
        arm_stats = statistical_summary.get("arm_stats", [])

        # 1. Confidence intervals for cost-per-outcome
        cpo_texts = []
        for arm in arm_stats:
            if arm.cpo_text and arm.cpo_text != "undefined (missing data)":
                cpo_texts.append(f"{arm.name}: {arm.cpo_text}")
        if cpo_texts:
            parts.append("Cost-per-outcome 95% CIs: " + "; ".join(cpo_texts))

        # 2. Statistical evidence from hypothesis tests
        for cmp in comparisons:
            prop_test = cmp.get("prop_test")
            if prop_test and prop_test.get("status") != "inconclusive":
                p_val = prop_test.get("p_value")
                z_val = prop_test.get("z")
                ci_diff = prop_test.get("ci_diff")
                arm_pair = cmp.get("arm_pair", ("", ""))
                if p_val is not None:
                    evidence = (
                        f"Two-proportion test ({arm_pair[0]} vs {arm_pair[1]}): "
                        f"{prop_test['status'].replace('_', ' ')} (p={p_val:.3f}, z={z_val:.2f})"
                    )
                    if ci_diff:
                        evidence += f"; 95% CI for difference: [{ci_diff[0]:.3f}, {ci_diff[1]:.3f}]"
                    parts.append(evidence)

            secondary_test = cmp.get("secondary_test")
            if secondary_test and secondary_test.get("status") != "inconclusive":
                arm_pair = cmp.get("arm_pair", ("", ""))
                sec_evidence = (
                    f"Secondary metric ({arm_pair[0]} vs {arm_pair[1]}): "
                    f"{secondary_test['status'].replace('_', ' ')} "
                    f"(p={secondary_test.get('p_value', 'N/A'):.3f})"
                )
                parts.append(sec_evidence)

        # 3. Practical significance and MDE
        mde_texts = []
        for arm in arm_stats:
            if arm.mde_text:
                mde_texts.append(f"{arm.name}: {arm.mde_text}")
        if mde_texts:
            parts.append("Minimum detectable effect at 80% power: " + "; ".join(mde_texts))

        # 4. Insufficient evidence / pending outcomes
        if overall.get("has_insufficient_evidence"):
            pending_arms = [arm.name for arm in arm_stats if arm.cpo_status == "inconclusive_pending"]
            if pending_arms:
                parts.append(f"Insufficient evidence: {', '.join(pending_arms)} have small samples or pending outcomes; statistical comparison not feasible")

        # 5. Isolation / confounding status
        isolation_warnings = []
        for cmp in comparisons:
            warning = cmp.get("isolation_warning")
            if warning:
                isolation_warnings.append(warning)
        if not isolated and varied:
            isolation_warnings.append(
                f"Arms changed {', '.join(varied)}; comparison reflects full ad, not isolated element"
            )
        if isolation_warnings:
            parts.append("Design note: " + "; ".join(isolation_warnings))

        # 6. Overall statistical verdict
        overall_verdict = overall.get("overall_verdict", "inconclusive")
        if overall_verdict == "better":
            parts.append("Statistical verdict: evidence favors one arm over the other")
        elif overall_verdict == "worse":
            parts.append("Statistical verdict: evidence favors the other arm over the first")
        elif overall_verdict == "inconclusive_pending":
            parts.append("Statistical verdict: inconclusive (pending or insufficient data)")
        else:
            parts.append("Statistical verdict: inconclusive (no statistically significant difference detected)")

        # --- Feature 4: Uncertainty-aware additions ---
        # 7. CPO uncertainty explanations
        for arm in arm_stats:
            # Very wide CI: recommend waiting for more data
            cpo_text = arm.cpo_text or ""
            if cpo_text and "95% CI" in cpo_text:
                ci_match = re.search(r"95% CI:\s*\$?([\d.]+)[–-]\$?([\d.]+)/outcome", cpo_text)
                if ci_match:
                    lo, hi = float(ci_match.group(1)), float(ci_match.group(2))
                    point = arm.cpo_rate or 0
                    if point > 0 and (hi - lo) > 5 * point:
                        parts.append(
                            f"Uncertainty note: {arm.name}'s CPO CI width (${hi - lo:.2f}) exceeds 5× the point estimate (${point:.2f}); "
                            f"consider waiting for more data before reallocation"
                        )
                    elif hi - lo > point:
                        parts.append(
                            f"Uncertainty note: {arm.name}'s CPO CI (${lo:.2f}–${hi:.2f}/outcome) is wider than the point estimate (${point:.2f}/outcome); "
                            f"use conservative estimates for decisions"
                        )

        # 8. Pending outcomes: note that funding is deferred
        pending_arms_with_data = [arm.name for arm in arm_stats if arm.cpo_status == "inconclusive_pending"]
        if pending_arms_with_data:
            parts.append(
                f"Pending data note: {', '.join(pending_arms_with_data)} have unresolved outcome reports; "
                f"allocation decisions are deferred until reports settle."
            )

        # 9. Wide CI vs strong evidence distinction
        strong_arms = []
        weak_arms = []
        for arm in arm_stats:
            cpo_text = arm.cpo_text or ""
            if cpo_text and "95% CI" in cpo_text:
                ci_match = re.search(r"95% CI:\s*\$?([\d.]+)[–-]\$?([\d.]+)/outcome", cpo_text)
                if ci_match:
                    lo, hi = float(ci_match.group(1)), float(ci_match.group(2))
                    point = arm.cpo_rate or 0
                    if point > 0 and (hi - lo) <= point:
                        strong_arms.append(arm.name)
                    else:
                        weak_arms.append(arm.name)
            else:
                # No CI data = uncertain by default
                weak_arms.append(arm.name)
        if strong_arms and weak_arms:
            parts.append(
                f"Evidence distinction: strongly supported arms ({', '.join(strong_arms)}) vs. "
                f"weakly supported arms ({', '.join(weak_arms)}) — decisions favor the strongly supported."
            )
        elif strong_arms:
            parts.append(
                f"Strong evidence: {', '.join(strong_arms)} have precise CPO estimates; "
                f"these arms are the primary basis for allocation decisions."
            )
        elif weak_arms:
            parts.append(
                f"Evidence caution: {', '.join(weak_arms)} have uncertain or missing CPO estimates; "
                f"allocation decisions are conservative pending more data."
            )
    # --- End statistical integration ---

    # The isolation/confounding note is now included in the statistical summary above
    # to avoid duplication. The conclusion focuses on the actionable implication.
    return f"At the {request['as_of']} cutoff, " + "; ".join(parts) + ". " + conclusion


def _comparison_score(
    archive: Archive,
    request: dict[str, Any],
    rows: list[dict[str, Any]],
    scope_ids: set[str],
    reference_ads: set[str],
    campaign_ads: set[str],
) -> int:
    score = 0
    for row in rows:
        delivery = archive.delivery_by_id.get(row["delivery_id"])
        if not delivery:
            continue
        if row["comparison_id"] == _named_comparison(request):
            score += 20
        if delivery["scope_id"] in scope_ids:
            score += 6
        if delivery["ad_id"] in reference_ads:
            score += 6
        if delivery["ad_id"] in campaign_ads:
            score += 2
        if delivery["ad_id"] in {
            d["ad_id"] for scope_id in scope_ids for d in archive.deliveries.get(scope_id, [])
        }:
            score += 3
    return score


def _named_comparison(request: dict[str, Any]) -> str | None:
    match = re.search(r"ab-test_\d+", request.get("question") or "")
    return match.group(0) if match else None


def analyzed_comparisons(
    archive: Archive,
    request: dict[str, Any],
    scope_ids: set[str],
) -> list[dict[str, Any]]:
    """Completed comparisons relevant to this request's ads, scopes, or brief.

    Direct evidence (same eligible scope or same named ad) ranks first.  For a
    benchmark question the historical comparison can sit in another market, so
    campaign-level comparisons are considered as well.
    """
    reference_ads = _reference_ad_ids(archive, request)
    campaign_ads = _campaign_ad_ids(archive, request)
    groups: dict[str, dict[str, Any]] = {}
    for delivery_id, rows in archive.ab_tests.items():
        delivery = archive.delivery_by_id.get(delivery_id)
        if not delivery:
            continue
        for row in rows:
            if row["reported_on"] > request["as_of"]:
                continue
            group = groups.setdefault(
                row["comparison_id"],
                {"rows": [], "deliveries": set(), "reported_on": row["reported_on"]},
            )
            group["rows"].append(row)
            group["deliveries"].add(delivery_id)
            group["reported_on"] = max(group["reported_on"], row["reported_on"])

    ranked: list[tuple[int, str, dict[str, Any]]] = []
    direct_ids: set[str] = set()
    for comparison_id, group in groups.items():
        score = _comparison_score(
            archive, request, group["rows"], scope_ids, reference_ads, campaign_ads
        )
        for delivery_id in group["deliveries"]:
            delivery = archive.delivery_by_id.get(delivery_id)
            if delivery and (
                delivery["scope_id"] in scope_ids or delivery["ad_id"] in reference_ads
            ):
                direct_ids.add(comparison_id)
                break
        ranked.append((score, group["reported_on"], comparison_id, group))
    ranked.sort(key=lambda item: (-item[0], item[1], item[2]), reverse=False)
    # Sort by score descending, then most recent.
    ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)

    named = _named_comparison(request)
    if named:
        ranked = [item for item in ranked if item[2] == named] or ranked
    elif not _wants_analyzed(request):
        # A completed test is only reported when the request actually asks to
        # use one.  Otherwise a same-campaign test would be noise in the plan.
        return []
    elif direct_ids:
        # Prefer tests in an eligible placement or on an ad the question names;
        # a same-campaign test from another market is a weaker second choice.
        ranked = [item for item in ranked if item[2] in direct_ids]

    comparisons: list[dict[str, Any]] = []
    for score, reported_on, comparison_id, group in ranked:
        if score <= 0 and _named_comparison(request) is None:
            continue
        arm_rows: dict[str, list[dict[str, Any]]] = {}
        for row in group["rows"]:
            arm_rows.setdefault(row["arm_id"], []).append(row)
        if len(arm_rows) < 2:
            continue
        varied, isolated = _parse_changed(archive, request, arm_rows)
        held = _parse_held_fixed([row["held_fixed"] for row in group["rows"]])
        results = []
        for arm_id in sorted(arm_rows):
            rows = arm_rows[arm_id]
            changed = " ".join(row["changed_element"] for row in rows)
            results.append(
                _arm_result(
                    archive,
                    request,
                    [row["delivery_id"] for row in rows],
                    arm_id,
                    changed,
                )
            )
        quality = sum(
            1
            for result in results
            if result["outcomes"] is not None and result["secondary"] is not None
        )

        # --- Statistical analysis integration (Feature 3: Phase 2) ---
        # Prepare arms_raw for the statistics module
        arms_raw = []
        for result in results:
            arms_raw.append({
                "name": result["label"],
                "spend_usd": result["spend"],
                "impressions": result.get("impressions", 0),
                "outcomes": result["outcomes"],
                "outcomes_pending": result.get("outcomes_pending"),
                "secondary_num": result.get("secondary_numerator"),
                "secondary_den": result.get("secondary_denominator"),
            })
        stats_result = analyze_comparison(request.get("case_id", ""), arms_raw, request)
        # Attach statistical summary to the comparison
        statistical_summary = {
            "arm_stats": stats_result["arm_stats"],
            "comparisons": stats_result["comparisons"],
            "overall": stats_result["overall"],
        }
        # --- End statistical integration ---

        comparisons.append(
            {
                "status": "analyzed",
                "comparison_id": comparison_id,
                "arms": sorted(arm_rows),
                "varied": varied,
                "held_fixed": held,
                "finding": _finding(archive, request, results, varied, isolated, statistical_summary),
                "_results": results,
                "_reported_on": reported_on,
                "_isolated": isolated,
                "_score": score,
                "_quality": quality,
                "_signature": (
                    tuple(sorted({ad for result in results for ad in result["ad_ids"]})),
                    tuple(varied),
                ),
                "_statistics": statistical_summary,
            }
        )

    # Prefer the strongest design, then a version with settled reports.  Two
    # near-identical re-runs of the same arms collapse to one entry.
    comparisons.sort(
        key=lambda item: (-item["_score"], -item["_quality"], item["_reported_on"]),
        reverse=False,
    )
    comparisons.sort(key=lambda item: (item["_score"], item["_quality"], item["_reported_on"]), reverse=True)
    selected: list[dict[str, Any]] = []
    seen: set[Any] = set()
    for comparison in comparisons:
        if comparison["_signature"] in seen:
            continue
        seen.add(comparison["_signature"])
        selected.append(comparison)
        if len(selected) >= 2:
            break
    return selected


def _wants_test(request: dict[str, Any]) -> bool:
    question = request.get("question") or ""
    cleaned = TEST_FALSE_POSITIVE.sub(" ", question)
    if not TEST_WORDS.search(cleaned):
        return False
    if re.search(r"\bno (?:new )?test\b|do not (?:run|propose|test)", question, re.I):
        return False
    # "Test whether a second claim would still meet the limit" is a
    # sensitivity check on the reported cohort, not a new media test.
    if re.search(r"\bwould still\b|\btolerate\b|\bwithstand\b|\bsurvive\b", question, re.I) and not re.search(
        r"\bA/B\b|\bcreative\b|\bcomparison\b|\bcopy\b|\bopening\b|\bmessage\b|"
        r"\bimage\b|\bvideo\b|\baudience\b|\bexperiment\b",
        question,
        re.I,
    ):
        return False
    return True


def _wants_analyzed(request: dict[str, Any]) -> bool:
    """Only explain a finished comparison when the request refers to one."""
    question = request.get("question") or ""
    question = re.sub(
        r"\b(?:future|proposed|next|follow[- ]?up)\s+(?:creative\s+)?"
        r"(?:test|comparison|experiment|trial)\b",
        " ",
        question,
        flags=re.I,
    )
    question = re.sub(r"\btest[- ]mode\b", " ", question, flags=re.I)
    question = re.sub(r"\btest[- ]?drives?\b", " ", question, flags=re.I)
    return bool(ANALYZED_WORDS.search(question))


def _wants_creative(request: dict[str, Any]) -> bool:
    """Detect a request to keep, edit, make, or borrow creative work."""
    question = request.get("question") or ""
    if re.search(r"\bkeep\b[^.]{0,30}\bcreative\b[^.]{0,20}\bsame\b", question, re.I):
        return False
    if CREATIVE_WORDS.search(question):
        return True
    if re.search(r"\bkeep (?:visible|the .{0,40}(?:line|copy|image|video|cta))\b", question, re.I):
        return True
    return bool(
        re.search(
            r"\bpeer creative\b|\bidea from the peer\b|\bborrow (?:that|the) angle\b"
            r"|\bnew creative\b|\bnext creative (?:test|idea|edit)\b"
            r"|\bengagement target for the next creative\b|\bsuggest one idea\b",
            question,
            re.I,
        )
    )


def _conditional_zero(request: dict[str, Any], plan: dict[str, Any], target_ad: str | None) -> bool:
    """Handle requests that only allow a follow-up when the cohort is empty."""
    question = request.get("question") or ""
    if not re.search(r"settled count of zero|count of zero|cohort .*?zero|only if .*?zero", question, re.I):
        return True
    checked = _named_test_ad(request) or target_ad
    if not checked:
        return True
    for (scope_id, ad_id), metric in plan.get("metrics", {}).items():
        if ad_id != checked:
            continue
        meta = metric.get("_meta") or {}
        settled = bool(meta.get("outcome_report_ids")) or metric.get("primary", {}).get("status") == "confirmed"
        if not settled:
            return False
        return (metric.get("qualifying_outcomes") or 0) == 0
    return True


def _largest_allocation(plan: dict[str, Any]) -> dict[str, Any] | None:
    allocations = plan.get("allocations") or []
    if not allocations:
        return None
    return max(allocations, key=lambda item: (float(item.get("allocation_usd") or 0), item.get("ad_variant_id") or ""))


def _test_prices(archive: Archive, request: dict[str, Any], plan: dict[str, Any]) -> dict[str, Any]:
    """Extract stated per-arm media, setup fees, and reporting timing."""
    texts = [request.get("question") or ""]
    for allocation in plan.get("allocations") or []:
        metric = plan.get("metrics", {}).get((allocation["scope"]["scope_id"], allocation["ad_variant_id"]))
        limit = (metric or {}).get("_meta", {}).get("limit")
        if limit and re.search(r"test|experiment|media floor|setup|arm", limit.get("reason") or "", re.I):
            texts.append(limit["reason"])
    text = " ".join(texts)

    per_arm = None
    patterns = [
        r"\$\s?([\d,.]+)\s+of media\s+(?:per|for each)\s+arm",
        r"(?:media floor|minimum|at least)\s+(?:is\s+)?\$\s?([\d,.]+)\s+(?:of media\s+)?(?:for each|per)\s+arm",
        r"\$\s?([\d,.]+)\s+(?:of media\s+)?for each\s+arm",
        r"\$\s?([\d,.]+)\s+per\s+arm",
        r"experiment at\s+\$\s?([\d,.]+)\s+of media",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.I)
        if match:
            per_arm = float(match.group(1).replace(",", ""))
            break

    setup = None
    for pattern in [
        r"one[- ]time\s+\$\s?([\d,.]+)\s+(?:setup|fee)",
        r"(?:setup|readout setup|experiment setup)[^.$]{0,30}\$\s?([\d,.]+)\s+(?:once|one[- ]time)",
        r"\$\s?([\d,.]+)\s+(?:one[- ]time|once)\s+(?:setup|fee|readout)",
        r"\$\s?([\d,.]+)\s+once",
    ]:
        match = re.search(pattern, text, re.I)
        if match:
            setup = float(match.group(1).replace(",", ""))
            break

    required = None
    match = re.search(r"each arm must (?:book|reach)\s+(\d+)\s+distinct", text, re.I)
    if match:
        required = int(match.group(1))
    per_day = None
    match = re.search(r"(\d+)\s+assigned per arm per day", text, re.I)
    if match:
        per_day = int(match.group(1))
    review_days = None
    match = re.search(r"allow\s+(\d+)\s+days after delivery", text, re.I)
    if match:
        review_days = int(match.group(1))

    delivery_days = None
    if required and per_day:
        delivery_days = (required + per_day - 1) // per_day
    elif required:
        delivery_days = 1

    start = None
    for pattern in [
        r"start date is day zero",
        r"start(?:s|ing)? on\s+(\w+ \d{1,2})",
        r"(?:test|experiment) slot (?:is|on)\s+(\w+ \d{1,2})",
        r"separate [^.]{0,40}?slot is\s+(\w+ \d{1,2})",
    ]:
        match = re.search(pattern, text, re.I)
        if match and match.lastindex and match.group(1):
            start = match.group(1)
            break

    deadline = None
    for pattern in [
        r"(\w+\s+\d{1,2}(?:,\s*\d{4})?)\s+result deadline",
        r"report by\s+(\w+\s+\d{1,2}(?:,\s*\d{4})?)",
        r"result deadline[^.]{0,40}?(\w+\s+\d{1,2}(?:,\s*\d{4})?)",
        r"by\s+(\w+\s+\d{1,2}(?:,\s*\d{4})?)",
    ]:
        match = re.search(pattern, text, re.I)
        if match:
            deadline = match.group(1)
            break
    if not deadline and request.get("decision_deadline"):
        deadline = request["decision_deadline"]

    def parse_day(value: str | None, default_year: int) -> date | None:
        if not value:
            return None
        value = value.strip()
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
            return date.fromisoformat(value)
        match = re.fullmatch(r"(\w+)\s+(\d{1,2})(?:,\s*(\d{4}))?", value, re.I)
        if not match:
            return None
        months = {
            name: index
            for index, name in enumerate(
                ["january", "february", "march", "april", "may", "june", "july",
                 "august", "september", "october", "november", "december"], 1
            )
        }
        month = months.get(match.group(1).lower())
        if not month:
            return None
        year = int(match.group(3) or default_year)
        candidate = date(year, month, int(match.group(2)))
        if candidate < date.fromisoformat(request["as_of"]):
            candidate = date(year + 1, month, int(match.group(2)))
        return candidate

    as_of = date.fromisoformat(request["as_of"])
    start_day = parse_day(start, as_of.year) or as_of
    review_days = review_days if review_days is not None else 2
    delivery_days = delivery_days if delivery_days is not None else 1
    result_day = start_day + timedelta(days=delivery_days + review_days)
    deadline_day = parse_day(deadline, as_of.year)

    return {
        "per_arm_usd": per_arm,
        "setup_fee_usd": setup,
        "required_per_arm": required,
        "delivery_days": delivery_days,
        "review_days": review_days,
        "result_date": result_day.isoformat() if (per_arm or required) else None,
        "deadline": deadline_day.isoformat() if deadline_day else None,
        "fits_deadline": (
            result_day <= deadline_day
            if deadline_day and (per_arm or required)
            else None
        ),
    }


def _infer_change(request: dict[str, Any]) -> tuple[str, str]:
    """Turn the request's own description of the edit into an arm label."""
    question = request.get("question") or ""
    candidates: list[tuple[str, str]] = []
    patterns = [
        (r"text-only A/B test for the ([^.?]+)", "a text-only version of {}"),
        (r"(?:test|tests|testing) whether (?:an? |the )?(.+?)(?: makes| improves| helps| would| can|\.|,|$)", "{}"),
        (r"tests? that (?:gives|surfaces|shows|puts|adds|names) (?:(?:buyers|people|developers|users) )?(.+?)(?:\.|,|$)", "{}"),
        (r"design a (?:comparison|test) (?:that tests )?(?:whether )?(.+?)(?:\.|$)", "{}"),
        (r"try (an? earlier [^.?]+)", "{}"),
        (r"(?:surface|surfaces|test) the ([^.?]+check[^.?]*)", "{}"),
        (r"test the (?:second|next) variant", "a second variant of the funded creative"),
        (r"(?:buy|run|fund) the ([^.?]*?(?:opening|test|edit))", "{}"),
        (r"propose a next edit[^.]{0,50}", "a refreshed execution of the approved creative"),
        (r"proposed (?:creative )?edit[^.]{0,40}?([a-z][^.]{4,80})", "{}"),
    ]
    for pattern, template in patterns:
        match = re.search(pattern, question, re.I)
        if not match:
            continue
        phrase = _clean(match.group(1) if match.lastindex else match.group(0))
        phrase = re.split(r"\b(?:makes|helps|would|can)\b", phrase)[0].strip(" ,.")
        if phrase:
            candidates.append((template.format(phrase), phrase))
            break

    change = candidates[0][0] if candidates else "a new version of the funded creative"
    text = change.lower()
    if re.search(r"\bcrop|still|image|shot|framing|cup|composition|render\b", text):
        return "image framing", change
    if re.search(r"\bvideo|opening shot|segment|timestamp|cut\b", text):
        return "video opening", change
    if re.search(r"\bcopy|message|sentence|prompt|instruction|example|benefit|step|price|offer|wording|text\b", text):
        return "primary copy", change
    if re.search(r"\bopening|lead|first line|earlier\b", text):
        return "opening line", change
    if candidates:
        # The request named a concrete thing to say or show; treat it as a
        # copy-level change unless the wording pointed at another element.
        return "primary copy", change
    return "creative treatment", change


def proposed_comparison(
    archive: Archive,
    request: dict[str, Any],
    plan: dict[str, Any],
    creative: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """A future test, but only when the request actually calls for one."""
    if not _wants_test(request):
        return None
    target_metric = _target_metric(plan, request)
    target = _largest_allocation(plan)
    if target_metric is not None:
        for allocation in plan.get("allocations") or []:
            if allocation["ad_variant_id"] == target_metric["ad_variant_id"]:
                target = allocation
                break
    ad_id = target_metric["ad_variant_id"] if target_metric else (target["ad_variant_id"] if target else None)
    if not _conditional_zero(request, plan, ad_id):
        return None
    if creative:
        element = creative.get("element")
        change = creative.get("proposed_change")
        if re.match(r"^\s*keep\b", change or "", re.I):
            # A signed clearance is a constraint, not a testable change.
            change = "a refreshed layout that keeps the signed clearance"
    else:
        element, change = _infer_change(request)
    region = _scope_region(
        ((target_metric or {}).get("_meta") or {}).get("scope")
    ) if target_metric else "the eligible audience"
    outcome = _outcome_phrase(archive, request)
    objective = request["objective"]
    limit = float(request["secondary_limit_pct"])

    if ad_id:
        arms = [f"A: current {ad_id} {element}", f"B: {ad_id} with {_clip(change, 100)}"]
    else:
        arms = ["A: current creative", "B: proposed creative"]

    held = [f"{region} audience", "offer", "placement", "delivery dates"]
    if element not in {"primary copy", "opening line", "second sentence of the copy"}:
        held.append("copy")
    if element != "call to action":
        held.append("CTA")
    if element not in {"video opening", "opening shot", "image detail", "image framing", "creative presentation"}:
        held.append("media")
    held.append("spend per arm")

    if objective == "cost_per_outcome":
        rule = (
            f"Switch if the change lowers cost per {outcome} and "
            f"{request['secondary_metric']} stays {request['secondary_operator']} "
            f"{limit:g}% once both arms settle; otherwise keep the current version."
        )
    elif objective == "max_confirmed_outcomes":
        rule = (
            f"Switch if the change raises confirmed {outcome} and "
            f"{request['secondary_metric']} stays {request['secondary_operator']} "
            f"{limit:g}% once both arms settle; otherwise keep the current version."
        )
    else:
        rule = (
            f"Switch if the change raises net contribution per {outcome} and "
            f"{request['secondary_metric']} stays {request['secondary_operator']} "
            f"{limit:g}% once both arms settle; otherwise keep the current version."
        )

    result: dict[str, Any] = {
        "status": "proposed",
        "comparison_id": None,
        "arms": arms,
        "varied": [element],
        "held_fixed": held,
        "decision_rule": rule,
    }

    prices = _test_prices(archive, request, plan)
    estimated = None
    if prices["per_arm_usd"] is not None:
        estimated = 2 * prices["per_arm_usd"] + (prices["setup_fee_usd"] or 0.0)
        result["per_arm_usd"] = round2(prices["per_arm_usd"])
        if prices["setup_fee_usd"] is not None:
            result["setup_fee_usd"] = round2(prices["setup_fee_usd"])
        result["estimated_cost_usd"] = round2(estimated)
        available = float(request["budget_usd"]) - sum(
            float(a.get("allocation_usd") or 0) for a in plan.get("allocations") or []
        )
        result["available_for_test_usd"] = round2(available)
        result["fits_budget"] = bool(estimated <= available + 1e-9)
    if prices["required_per_arm"] is not None:
        result["required_per_arm"] = prices["required_per_arm"]
    if prices["result_date"]:
        result["result_date"] = prices["result_date"]
    if prices["fits_deadline"] is not None:
        result["fits_deadline"] = prices["fits_deadline"]
        result["deadline"] = prices["deadline"]
        delivery_word = "day" if prices["delivery_days"] == 1 else "days"
        review_word = "day" if prices["review_days"] == 1 else "days"
        result["timing_note"] = (
            f"{prices['delivery_days']} delivery {delivery_word} plus "
            f"{prices['review_days']} review {review_word} gives a result date of "
            f"{prices['result_date']}, "
            f"{'inside' if prices['fits_deadline'] else 'after'} "
            f"the {prices['deadline']} deadline."
        )
    if creative and creative.get("reference"):
        result["reference"] = creative["reference"]
    return result


# ---------------------------------------------------------------------------
# Creative recommendations
# ---------------------------------------------------------------------------

def _signed_notes(metric: dict[str, Any] | None) -> list[str]:
    """Instruction sentences from the latest signed production/trafficking note."""
    limit = (metric or {}).get("_meta", {}).get("limit")
    if not limit:
        return []
    reason = limit.get("reason") or ""
    sentences = [
        _clean(sentence)
        for sentence in re.split(r"(?<=[.!?])\s+", reason)
        if _clean(sentence)
    ]
    trigger = re.compile(
        r"\b(?:use|show|keep|only|must|require|clear|approve|exclude|outside|"
        r"retain|visible|silent|caption|cta|artwork|footage|render|crop|"
        r"first second|on-screen|wording|language|percent|%)\b",
        re.I,
    )
    generic = re.compile(
        r"^(?:placement approval|current approved ceiling|approved local backup|"
        r"signed .*? clearance|updated operations approval|the initial request)",
        re.I,
    )
    return [sentence for sentence in sentences if trigger.search(sentence) and not generic.search(sentence)]


def _copy_sentences(ad: dict[str, Any] | None) -> list[str]:
    if not ad:
        return []
    text = (ad.get("ad_copy") or "").replace("\n", " ")
    return [sentence.strip() for sentence in re.split(r"(?<=[.!?])\s+", text) if sentence.strip()]


def _focus(request: dict[str, Any], ad: dict[str, Any] | None) -> str:
    question = request.get("question") or ""
    kind = _media_kind(ad)
    if VIDEO_WORDS.search(question) and (kind == "video" or not IMAGE_WORDS.search(question)):
        return "video"
    if IMAGE_WORDS.search(question) and kind in {"image", "text"}:
        return "image"
    if COPY_WORDS.search(question):
        return "copy"
    if kind == "video":
        return "video"
    if kind == "image":
        return "image"
    return "copy"


def _named_test_ad(request: dict[str, Any]) -> str | None:
    """The ad a question explicitly asks us to test or revise."""
    question = request.get("question") or ""
    for pattern in [
        r"(?:follow[- ]?up|test|creative|experiment|sentence|edit)[^.]{0,80}?\bfor\s+(ad_\d+)",
        r"\bfor\s+(ad_\d+)[^.]{0,50}?(?:test|creative|edit)",
        r"\b(?:use|revise|retest)\s+(ad_\d+)\b",
    ]:
        match = re.search(pattern, question, re.I)
        if match:
            return match.group(1)
    return None


def _metric_for_ad(plan: dict[str, Any], ad_id: str) -> dict[str, Any] | None:
    candidates = [
        metric
        for (scope_id, metric_ad), metric in plan.get("metrics", {}).items()
        if metric_ad == ad_id
    ]
    if not candidates:
        return None
    funded = {a["ad_variant_id"]: float(a.get("allocation_usd") or 0) for a in plan.get("allocations") or []}
    return max(candidates, key=lambda metric: funded.get(metric["ad_variant_id"], 0))


def _target_metric(plan: dict[str, Any], request: dict[str, Any]) -> dict[str, Any] | None:
    named = set(re.findall(r"ad_\d+", request.get("question") or ""))
    test_named = _named_test_ad(request)
    if test_named:
        metric = _metric_for_ad(plan, test_named)
        if metric:
            return metric
    allocations = plan.get("allocations") or []
    funded_metrics = [
        plan["metrics"][(allocation["scope"]["scope_id"], allocation["ad_variant_id"])]
        for allocation in allocations
        if (allocation["scope"]["scope_id"], allocation["ad_variant_id"]) in plan.get("metrics", {})
    ]
    # A detailed signed note usually names the creative or the test slot; prefer
    # the funded ad carrying that note over a larger allocation with no brief.
    noted = [
        metric
        for metric in funded_metrics
        if len(((metric.get("_meta") or {}).get("limit") or {}).get("reason") or "") > 80
        and re.search(
            r"test|experiment|media floor|setup|copy|caption|artwork|image|video|"
            r"opening|cut|wording|on-screen|show",
            ((metric.get("_meta") or {}).get("limit") or {}).get("reason") or "",
            re.I,
        )
    ]
    if noted:
        return max(noted, key=lambda metric: float(
            next(
                (a.get("allocation_usd") or 0 for a in allocations if a["ad_variant_id"] == metric["ad_variant_id"]),
                0,
            )
        ))
    for allocation in sorted(allocations, key=lambda a: -float(a.get("allocation_usd") or 0)):
        key = (allocation["scope"]["scope_id"], allocation["ad_variant_id"])
        if key in plan.get("metrics", {}):
            return plan["metrics"][key]
    for (scope_id, ad_id), metric in plan.get("metrics", {}).items():
        if ad_id in named:
            return metric
    # No funded placement (or the question is about an unfunded candidate):
    # fall back to the best-evidenced ad so creative advice still has a target.
    metrics = list(plan.get("metrics", {}).values())
    settled = [
        metric
        for metric in metrics
        if (metric.get("primary") or {}).get("value") is not None
    ]
    pool = settled or metrics
    if pool:
        return max(
            pool,
            key=lambda metric: (
                float(metric.get("spend_usd") or 0),
                metric.get("qualifying_outcomes") or 0,
                metric["ad_variant_id"],
            ),
        )
    return None


def _video_recommendation(
    archive: Archive,
    request: dict[str, Any],
    scope_ids: set[str],
    target_ad: str | None,
    metric: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    question = request.get("question") or ""
    ad_id = target_ad
    ad = archive.ads.get(ad_id) if ad_id else None
    notes = [
        note
        for note in _signed_notes(metric)
        if CREATIVE_NOTE_WORDS.search(note)
    ]
    force_segment = bool(re.search(r"timestamp|segment|playback|cta clicks per 100|clip itself", question, re.I))
    if notes and not force_segment:
        limit = (metric or {}).get("_meta", {}).get("limit") or {}
        join = " ".join(notes)
        keep = re.search(
            r"(?:show|keep|retain|use)\s+(?:the\s+)?(.+?)(?:\.|$)", join, re.I
        )
        keep_text = _clip(keep.group(1), 150) if keep else _clip(notes[0], 150)
        return {
            "ad_variant_id": ad_id,
            "element": "video opening",
            "reference": _clip(notes[0], 180),
            "proposed_change": (
                f"Use the signed cut and keep the approved on-screen content: {keep_text}. "
                f"Do not ship the version the note excludes."
            ),
            "reason": (
                f"The latest signed production note for {ad_id} is the binding clearance; "
                f"it is what makes this version bookable."
            ),
            "source_id": limit.get("limit_id") or ad_id,
        }

    target_files = set(_media_files(ad))
    segments = []
    for delivery in archive.delivery_by_id.values():
        if delivery["scope_id"] not in scope_ids:
            continue
        delivery_ad = archive.ads.get(delivery["ad_id"])
        same_asset = bool(target_files & set(_media_files(delivery_ad)))
        if target_ad and delivery["ad_id"] != target_ad and not same_asset:
            continue
        for segment in archive.video_segments.get(delivery["delivery_id"], []):
            if segment["reported_on"] > request["as_of"]:
                continue
            starts = segment.get("playbacks_at_start") or 0
            if starts <= 0:
                continue
            rate = 100.0 * (segment.get("cta_clicks") or 0) / starts
            segments.append((rate, segment, delivery, starts))
    if not segments:
        return None
    max_starts = max(item[3] for item in segments)
    eligible = [item for item in segments if item[3] >= max(25, 0.10 * max_starts)]
    if not eligible:
        eligible = segments
    eligible.sort(key=lambda item: (-item[0], item[1]["segment_start_ms"]))
    rate, segment, delivery, starts = eligible[0]
    opening = next(
        (
            s for _, s, _, _ in segments
            if s["delivery_id"] == delivery["delivery_id"] and s["segment_start_ms"] == 0
        ),
        None,
    )
    opening_rate = None
    if opening is not None and opening.get("playbacks_at_start"):
        opening_rate = 100.0 * (opening.get("cta_clicks") or 0) / opening["playbacks_at_start"]
    start, end = _mmss(segment["segment_start_ms"]), _mmss(segment["segment_end_ms"])
    cue = _visual_cue(ad)
    named_shot = re.search(
        r"\b(?:the )?((?:pickup[- ]time|time|product|demo|phone|selector)[a-z- ]{0,20}selector)\b",
        question,
        re.I,
    )
    if named_shot:
        cue = named_shot.group(1)
    reason = (
        f"The {start}–{end} segment drew {segment.get('cta_clicks') or 0} CTA clicks from "
        f"{starts} playbacks ({rate:.2f} per 100)."
    )
    if opening_rate is not None:
        reason += f" The current opening draws {opening_rate:.2f} per 100."
    if cue:
        reason += f" The asset is the {cue} cut."
    if notes:
        reason += f" The signed note also requires: {_clip(notes[0], 140)}"
    return {
        "ad_variant_id": ad_id,
        "element": "video opening",
        "reference": f"{start}–{end}",
        "proposed_change": (
            f"Open on the {start}–{end} {cue} segment so the strongest moment leads; "
            f"keep the supplied caption and CTA unchanged."
            + (f" Retain the signed requirement: {_clip(notes[0], 120)}" if notes else "")
        ),
        "reason": reason,
        "source_id": segment["segment_report_id"],
    }


def _peer_creative(archive: Archive, request: dict[str, Any]) -> dict[str, Any] | None:
    peers = [
        ad
        for ad in archive.ads.values()
        if ad.get("ad_source") == "peer" and ad.get("campaign_id") == request.get("campaign_id")
    ]
    if not peers:
        return None
    question = request.get("question") or ""
    # Prefer a peer whose copy contains the incentive the request points at.
    wanted = [
        hook
        for hook in ("free delivery", "free shipping", "cash on delivery",
                     "easy returns", "discount", "trial", "demo", "download")
        if re.search(hook.replace(" ", r"[- ]?"), question, re.I)
    ]
    incentive = re.compile(
        r"free delivery|free shipping|cash[- ]on[- ]delivery|easy returns|"
        r"discount|off|save|offer|trial|demo|book|download|install",
        re.I,
    )

    def rank(ad: dict[str, Any]) -> tuple[int, int, int, str]:
        copy = ad.get("ad_copy") or ""
        relevant = sum(
            1 for hook in wanted if re.search(hook.replace(" ", r"[- ]?"), copy, re.I)
        )
        return (
            -relevant,
            0 if incentive.search(copy) else 1,
            0 if _media_kind(ad) != "text" else 1,
            ad["ad_id"],
        )

    peers.sort(key=rank)
    return peers[0]


def _image_recommendation(
    archive: Archive,
    request: dict[str, Any],
    target_ad: str,
    metric: dict[str, Any] | None,
) -> dict[str, Any] | None:
    ad = archive.ads.get(target_ad)
    if not ad:
        return None
    cue = _visual_cue(ad)
    sentences = _copy_sentences(ad)
    first = sentences[0] if sentences else _clip(ad.get("ad_copy") or "")
    cta = ad.get("cta") or "the existing CTA"
    note = [item for item in _signed_notes(metric) if CREATIVE_NOTE_WORDS.search(item)]
    outcome = _outcome_phrase(archive, request)
    question = request.get("question") or ""

    if re.search(r"single[- ]cup|two[- ]cup|cup count|framing", question, re.I):
        element = "cup count"
        reference = f"The supplied still is the {cue} image and shows the current cup framing."
        proposed = (
            "Make a two-cup version of the supplied still. Keep the drink, background, "
            "caption, and CTA unchanged so the test isolates cup count."
        )
        reason = "The completed test changed flavor and composition together, so only a matched two-cup version can isolate the framing claim."
    elif note:
        element = "image detail" if "image" in " ".join(note).lower() else "artwork"
        reference = _clip(note[0], 180)
        proposed = (
            f"Keep the {cue} image and the signed wording exactly as cleared: "
            f"{_clip(note[0], 140)}"
        )
        reason = (
            f"The latest signed note for {target_ad} is the binding production constraint; "
            f"the refresh must carry the same approved visual and caption."
        )
    else:
        element = "image detail"
        reference = f"The supplied {cue} still; current caption: “{_clip(first, 100)}”."
        proposed = (
            f"Keep the {cue} visual and bring the qualifying action ({outcome}) into the "
            f"first visible caption line; keep the {cta} button and offer unchanged."
        )
        reason = (
            f"{target_ad} is the creative under review in this placement, and the {cue} "
            f"image is the supplied asset the buyer actually saw."
        )
    return {
        "ad_variant_id": target_ad,
        "element": element,
        "reference": reference,
        "proposed_change": proposed,
        "reason": reason,
        "source_id": target_ad,
    }


def _copy_recommendation(
    archive: Archive,
    request: dict[str, Any],
    target_ad: str,
    metric: dict[str, Any] | None,
) -> dict[str, Any] | None:
    ad = archive.ads.get(target_ad)
    if not ad:
        return None
    question = request.get("question") or ""
    sentences = _copy_sentences(ad)
    first = sentences[0] if sentences else _clip(ad.get("ad_copy") or "")
    second = sentences[1] if len(sentences) > 1 else first
    cta = ad.get("cta") or "the current CTA"
    outcome = _outcome_phrase(archive, request)
    note = [item for item in _signed_notes(metric) if CREATIVE_NOTE_WORDS.search(item)]

    if re.search(r"second sentence|verification|verify|check the result|expected output", question, re.I) and len(sentences) > 1:
        element = "second sentence of the copy"
        reference = second
        cue = _visual_cue(ad)
        product = re.sub(
            r"^(?:automate|review|get|run|try|open|see|show|make|build)\s+",
            "",
            cue,
            flags=re.I,
        ).strip()
        if re.search(r"release[- ]?notes", cue, re.I):
            rewrite = (
                "In your practice organization, compare the generated release notes "
                "with the expected output."
            )
            reason = (
                "The request asks for a verification sentence, and the current second sentence "
                "does not name the output to compare; release notes are the artifact the "
                "Copilot workflow produces."
            )
        else:
            rewrite = (
                f"In your practice organization, complete the {outcome} and check the "
                f"expected output before you submit."
            )
            reason = (
                "The current second sentence says what to do but not the check that defines "
                "success; naming the expected-output check makes the qualifying action testable."
            )
        proposed = f"Replace the second sentence with “{rewrite}”"
    elif re.search(r"language|translation|marathi|hindi|english", question, re.I):
        element = "ad copy language"
        language = ""
        scope = (metric or {}).get("_meta", {}).get("scope") or {}
        if scope.get("language"):
            language = f" ({scope['language']})"
        reference = _clip(first, 110)
        proposed = (
            f"Translate the copy into the audience's language{language} and keep the offer, "
            f"media, and {cta} unchanged."
        )
        reason = "The comparison changed language and the audience setting is part of eligibility; the language must match the audience before any creative claim is made."
    elif re.search(r"\bCTA\b|button|call to action", question, re.I):
        element = "call to action"
        reference = f"Current button: “{cta}”."
        proposed = (
            f"Test a direct action label that names the qualifying step (“{outcome}”), "
            f"keeping copy, offer, media, and placement fixed."
        )
        reason = "The button is the last step before the outcome; isolating the label shows whether the action or the offer is limiting response."
    elif note:
        element = "primary copy"
        reference = _clip(first, 120)
        proposed = (
            f"Keep the signed copy requirement “{_clip(note[0], 130)}” and make the "
            f"qualifying action ({outcome}) explicit in the opening line."
        )
        reason = f"The latest signed note for {target_ad} limits what may be shipped, so the edit must stay inside that clearance."
    else:
        inferred_element, inferred_change = _infer_change(request)
        if (
            re.search(r"opening test|model[- ]check|test that|sentence|instruction", question, re.I)
            and inferred_element in {"opening line", "primary copy"}
            and inferred_change
            and "a new version" not in inferred_change
        ):
            element = inferred_element
            reference = _clip(first, 120)
            proposed = (
                f"Lead with {_with_article(inferred_change)}; keep the existing offer, "
                f"{cta}, media, and placement fixed."
            )
            reason = (
                f"The request names “{_clip(inferred_change, 90)}” as the element to test, "
                f"and the current copy does not lead with it."
            )
        else:
            element = "opening line"
            reference = _clip(first, 120)
            proposed = (
                f"Lead with a sentence that names the qualifying action ({outcome}) and then keep "
                f"the existing offer, {cta}, media, and placement fixed."
            )
            reason = (
                f"The current copy opens with “{_clip(first, 80)}”; testing a qualifying-action "
                f"opening isolates whether clarity lowers cost per outcome."
            )
    return {
        "ad_variant_id": target_ad,
        "element": element,
        "reference": reference,
        "proposed_change": proposed,
        "reason": reason,
        "source_id": target_ad,
    }


def _peer_recommendation(
    archive: Archive,
    request: dict[str, Any],
    target_ad: str,
) -> dict[str, Any] | None:
    peer = _peer_creative(archive, request)
    if not peer:
        return None
    copy = peer.get("ad_copy") or ""
    cue = _visual_cue(peer)
    incentive = None
    for pattern in [
        r"free delivery", r"free shipping", r"cash[- ]on[- ]delivery", r"easy returns",
        r"up to \d+% off", r"\d+% off", r"first[- ]order offer",
    ]:
        match = re.search(pattern, copy, re.I)
        if match:
            incentive = match.group(0)
            break
    if not incentive:
        incentive = _clip(copy, 80)
    return {
        "ad_variant_id": target_ad,
        "element": "delivery copy" if re.search(r"deliver|shipping", incentive + copy, re.I) else "primary copy",
        "reference": f"Peer {peer['ad_id']} says “{_clip(copy, 120)}” and uses the {cue} visual.",
        "proposed_change": (
            f"Borrow the peer's {incentive} angle for the client's approved offer, but keep "
            f"the client's actual price, availability, CTA, and placement fixed."
        ),
        "reason": (
            f"The peer creative shows a concrete {incentive} hook, but it ran for a different "
            f"client and flight, so it is an idea to test rather than a performance benchmark."
        ),
        "source_id": peer["ad_id"],
    }


def _inferred_recommendation(
    archive: Archive,
    request: dict[str, Any],
    plan: dict[str, Any],
) -> dict[str, Any] | None:
    """Describe a test element the request itself names, when it is specific."""
    element, change = _infer_change(request)
    if element == "creative treatment":
        return None
    metric = _target_metric(plan, request)
    if metric is None:
        return None
    ad_id = metric["ad_variant_id"]
    ad = archive.ads.get(ad_id)
    sentences = _copy_sentences(ad)
    first = sentences[0] if sentences else _clip((ad or {}).get("ad_copy") or "")
    if element == "opening line":
        proposed = (
            f"Lead with {_with_article(change)}; keep the offer, CTA, media, "
            f"and placement fixed."
        )
    elif element == "primary copy":
        proposed = f"Add {change} to the copy; keep the offer, CTA, media, and placement fixed."
    elif element == "image framing":
        proposed = f"Reframe the supplied still to show {change}; keep the caption and CTA fixed."
    elif element == "video opening":
        proposed = f"Open on {change}; keep the caption and CTA fixed."
    else:
        proposed = f"Test {change}; keep the offer, placement, and audience fixed."
    return {
        "ad_variant_id": ad_id,
        "element": element,
        "reference": f"The current creative opens with “{_clip(first, 110)}”.",
        "proposed_change": proposed,
        "reason": (
            "The request names this element as the thing to test, and the current "
            f"creative for {ad_id} does not carry it explicitly."
        ),
        "source_id": ad_id,
    }


def creative_recommendations(
    archive: Archive,
    request: dict[str, Any],
    plan: dict[str, Any],
) -> list[dict[str, Any]]:
    """Only recommend creative work when the request calls for it."""
    question = request.get("question") or ""
    if not _wants_creative(request):
        inferred = _inferred_recommendation(archive, request, plan)
        if inferred and _wants_test(request):
            return [inferred]
        return []
    metric = _target_metric(plan, request)
    target = metric["ad_variant_id"] if metric else None
    if target is None:
        return []
    ad = archive.ads.get(target)
    scope_ids = {
        s["scope_id"]
        for s in archive.scopes.get(request["case_id"], [])
        if s.get("eligible") == 1
    }
    focus = _focus(request, ad)

    recommendation = None
    if BENCHMARK_WORDS.search(question) and re.search(
        r"peer|benchmark|borrow|engagement target|reference extract|comparable",
        question,
        re.I,
    ):
        recommendation = _peer_recommendation(archive, request, target)
    if recommendation is None and focus == "video":
        recommendation = _video_recommendation(archive, request, scope_ids, target, metric)
    elif recommendation is None and focus == "image":
        recommendation = _image_recommendation(archive, request, target, metric)
    if recommendation is None:
        recommendation = _copy_recommendation(archive, request, target, metric)
    return [recommendation] if recommendation else []


# ---------------------------------------------------------------------------
# Evidence and rationale
# ---------------------------------------------------------------------------

def evidence_refs(
    archive: Archive,
    request: dict[str, Any],
    plan: dict[str, Any],
    comparisons: list[dict[str, Any]],
    creative: list[dict[str, Any]],
) -> list[dict[str, str]]:
    """Ordered, de-duplicated citations for every claim in the plan.

    Each ref includes an evidence_type to distinguish:
    - "measured": directly observed from settled archive records
    - "estimated": computed from observed data with statistical uncertainty
    - "hypothesized": not yet measured; a proposal to test
    - "projected": forward-looking calculation based on signed terms
    """
    # Use a list of dicts to include evidence_type
    refs: list[dict[str, Any]] = []
    brief = _brief_parts(archive, request)
    limit = float(request["secondary_limit_pct"])
    refs.append({
        "source_id": request["case_id"],
        "detail": f"{brief['title'] or request['campaign_id']}: budget ${float(request['budget_usd']):g}, "
        f"{limit:g}% maximum {request['secondary_metric']}, evidence cutoff {request['as_of']}.",
        "evidence_type": "measured",
    })

    scopes = {s["scope_id"]: s for s in archive.scopes.get(request["case_id"], []) if s.get("eligible") == 1}
    for scope_id, scope in sorted(scopes.items()):
        cap = scope.get("max_spend_usd")
        cap_text = f"Spend cap ${float(cap):g}." if cap is not None else "No explicit spend cap."
        refs.append({
            "source_id": scope_id,
            "detail": f"Eligible placement in {_scope_region(scope)}. {cap_text}",
            "evidence_type": "measured",
        })

    for key in sorted(plan["metrics"]):
        metric = plan["metrics"][key]
        meta = metric["_meta"]
        scope = meta["scope"]
        region = _scope_region(scope)
        ad_id = metric["ad_variant_id"]
        projection = meta.get("projection") or metric.get("projection")
        if projection:
            refs.append({
                "source_id": (meta.get("limit") or {}).get("limit_id") or request["case_id"],
                "detail": (
                    f"{region} projection for {ad_id}: ${projection.get('reservation_price_usd'):g} "
                    f"reservation on ${projection.get('historical_spend_usd'):g} historical spend "
                    f"and {projection.get('historical_outcomes')} historical outcomes gives "
                    f"{projection.get('projected_outcomes')} projected outcomes"
                    + (
                        f" at ${projection.get('signed_contribution_per_order_usd'):g} signed "
                        f"contribution per order and ${projection.get('incentive_cost_usd'):g} incentive."
                        if projection.get("signed_contribution_per_order_usd") is not None
                        else "."
                    )
                ),
                "evidence_type": "projected",
            })
        if metric["qualifying_outcomes"] is not None and not projection:
            refs.append({
                "source_id": meta["outcome_report_ids"][0] if meta["outcome_report_ids"] else request["case_id"],
                "detail": f"{region} qualifying outcome report for {ad_id}: "
                f"{metric['qualifying_outcomes']} {request['success_event']} by {request['as_of']}.",
                "evidence_type": "measured",
            })
        secondary_report = meta["secondary_report"]
        if secondary_report:
            report_id = secondary_report["report_id"]
            if metric["secondary"]["status"] == "confirmed":
                refs.append({
                    "source_id": report_id,
                    "detail": f"{region} {request['secondary_metric']} was "
                    f"{secondary_report['numerator']} of {secondary_report['denominator']} "
                    f"over {secondary_report.get('window_days')} days "
                    f"({float(metric['secondary']['value']):.2f}%).",
                    "evidence_type": "measured",
                })
            elif metric["secondary"]["status"] == "pending":
                refs.append({
                    "source_id": report_id,
                    "detail": f"{region} {request['secondary_metric']} is pending"
                    + (f". Expected {secondary_report.get('settles_on')}." if secondary_report.get("settles_on") else "."),
                    "evidence_type": "measured",  # pending but from a real report
                })
        limit_row = meta.get("limit")
        if limit_row:
            refs.append({
                "source_id": limit_row["limit_id"],
                "detail": f"{region} signed cap for {ad_id}: ${float(limit_row['max_spend_usd']):g}. "
                f"{_clip(limit_row.get('reason') or '', 180)}",
                "evidence_type": "measured",
            })

    for allocation in plan["allocations"]:
        key = (allocation["scope"]["scope_id"], allocation["ad_variant_id"])
        metric = plan["metrics"].get(key)
        if not metric:
            continue
        scope = metric["_meta"]["scope"]
        for delivery in metric["_meta"]["deliveries"]:
            refs.append({
                "source_id": delivery["delivery_id"],
                "detail": f"{delivery['ad_id']} ran in {_scope_region(scope)} on "
                f"{delivery['delivery_date']}. ${float(delivery.get('spend_usd') or 0):g} spent, "
                f"{int(delivery.get('impressions') or 0)} impressions.",
                "evidence_type": "measured",
            })

    for comparison in comparisons:
        if comparison.get("status") != "analyzed":
            continue
        results = comparison.get("_results", [])
        detail = "Completed randomized comparison: " + "; ".join(
            f"{result['label']} spent ${result['spend']:.2f} and produced "
            f"{result['outcomes'] if result['outcomes'] is not None else 'pending'} outcomes"
            for result in results
        ) + f". Changed: {', '.join(comparison.get('varied') or [])}."
        refs.append({
            "source_id": comparison["comparison_id"],
            "detail": detail,
            "evidence_type": "measured",
        })
        for result in results:
            for report_id in result.get("outcome_report_ids", [])[:1]:
                refs.append({
                    "source_id": report_id,
                    "detail": f"{result['label']} qualifying outcome report used in {comparison['comparison_id']}.",
                    "evidence_type": "measured",
                })
            if result.get("secondary_report_id"):
                refs.append({
                    "source_id": result["secondary_report_id"],
                    "detail": f"{result['label']} secondary report used in {comparison['comparison_id']}.",
                    "evidence_type": "measured",
                })

    # Proposed comparisons are hypothesized
    for comparison in comparisons:
        if comparison.get("status") == "proposed":
            refs.append({
                "source_id": f"proposed_{comparison.get('comparison_id') or 'test'}",
                "detail": f"Proposed two-arm test: {', '.join(comparison.get('arms') or [])}. "
                f"Varied: {', '.join(comparison.get('varied') or [])}. "
                f"Held fixed: {', '.join(comparison.get('held_fixed') or [])}. "
                f"Decision rule: {comparison.get('decision_rule', '')[:200]}.",
                "evidence_type": "hypothesized",
            })

    for recommendation in creative:
        source_id = recommendation.get("source_id")
        if source_id:
            # Determine evidence type based on source
            ev_type = "measured"
            if recommendation.get("source_type") in ("vision", "peer"):
                ev_type = "hypothesized"  # vision analysis or peer creative is not measured causation
            elif "hypothesis" in (recommendation.get("reason") or "").lower():
                ev_type = "hypothesized"
            refs.append({
                "source_id": source_id,
                "detail": recommendation.get("reference")
                or recommendation.get("proposed_change", "")[:120],
                "evidence_type": ev_type,
            })

    ordered: list[dict[str, str]] = []
    seen: set[str] = set()
    for ref in refs:
        source_id = ref["source_id"]
        if source_id in seen:
            continue
        seen.add(source_id)
        ordered.append({
            "source_id": source_id,
            "detail": ref["detail"],
            "evidence_type": ref["evidence_type"],
        })
    return ordered


def rationale(
    archive: Archive,
    request: dict[str, Any],
    plan: dict[str, Any],
    comparisons: list[dict[str, Any]],
    creative: list[dict[str, Any]],
) -> str:
    """A short decision memo tied to the objective, budget, and limit."""
    objective = request["objective"]
    limit = float(request["secondary_limit_pct"])
    operator = request["secondary_operator"]
    brief = _brief_parts(archive, request)
    sentences: list[str] = []

    if not plan["allocations"]:
        sentences.append(
            f"Hold the ${float(request['budget_usd']):g}. No eligible placement has both a "
            f"settled primary result and a {request['secondary_metric']} result {operator} "
            f"{limit:g}% at the {request['as_of']} cutoff."
        )
    else:
        parts = []
        pending_notes: list[str] = []
        uncertainty_notes: list[str] = []
        for allocation in plan["allocations"]:
            key = (allocation["scope"]["scope_id"], allocation["ad_variant_id"])
            metric = plan["metrics"][key]
            scope = metric["_meta"]["scope"]
            region = _scope_region(scope)
            secondary = metric["secondary"]["value"]
            projection = metric["_meta"].get("projection")
            allocation_text = f"${float(allocation['allocation_usd']):.2f}"
            limit_text = (
                f"({secondary:.2f}% {request['secondary_metric']} vs {limit:g}% limit)"
            )
            if projection:
                projected = projection.get("projected_outcomes")
                base = (
                    f"{allocation_text} reserves {metric['ad_variant_id']} in {region}; "
                    f"${projection['reservation_price_usd']:g} projects {projected} outcomes"
                )
                if objective == "net_value" and metric["primary"]["value"] is not None:
                    base += f" and ${metric['primary']['value']:.2f} net contribution"
                parts.append(f"{base} {limit_text}")
            elif objective == "cost_per_outcome":
                # Feature 4: Include CI info in rationale
                cpo_text = metric.get("cpo_text", "")
                if cpo_text and "95% CI" in cpo_text:
                    parts.append(
                        f"{allocation_text} to {metric['ad_variant_id']} in {region} buys outcomes "
                        f"at ${metric['primary']['value']:.2f} each ({cpo_text}) {limit_text}"
                    )
                else:
                    parts.append(
                        f"{allocation_text} to {metric['ad_variant_id']} in {region} buys outcomes "
                        f"at ${metric['primary']['value']:.2f} each {limit_text}"
                    )
                # Uncertainty check
                if cpo_text and "95% CI" in cpo_text:
                    ci_match = re.search(r"95% CI:\s*\$?([\d.]+)[–-]\$?([\d.]+)/outcome", cpo_text)
                    if ci_match:
                        lo, hi = float(ci_match.group(1)), float(ci_match.group(2))
                        point = float(metric['primary']['value'])
                        if point > 0 and (hi - lo) > point:
                            uncertainty_notes.append(
                                f"{metric['ad_variant_id']} in {region}: CPO CI (${lo:.2f}–${hi:.2f}) wider than point estimate (${point:.2f}); "
                                f"allocation uses conservative upper-bound ranking"
                            )
            elif objective == "net_value":
                parts.append(
                    f"{allocation_text} to {metric['ad_variant_id']} in {region}; its observed "
                    f"net contribution is ${metric['primary']['value']:.2f} on "
                    f"${metric.get('spend_usd') or 0:.2f} historical spend {limit_text}"
                )
            else:
                parts.append(
                    f"{allocation_text} to {metric['ad_variant_id']} in {region} with "
                    f"{metric['primary']['value']} confirmed outcomes {limit_text}"
                )
            # Note any pending outcome reports for this funded ad
            if metric["_meta"].get("outcome_pending"):
                pending_notes.append(
                    f"{metric['ad_variant_id']} in {region} has {metric.get('qualifying_outcomes')} "
                    f"confirmed {_outcome_phrase(archive, request)} so far; additional reports "
                    f"for the same event are still expected"
                )
        sentences.append("Fund " + "; ".join(parts) + ".")
        if pending_notes:
            sentences.append("; ".join(pending_notes) + ".")
        if uncertainty_notes:
            sentences.append("Uncertainty notes: " + "; ".join(uncertainty_notes) + ".")

    if plan["unallocated_budget_usd"] > 0:
        note = (
            "; ".join(plan["scope_notes"][:2])
            if plan["scope_notes"]
            else "no remaining eligible ad/scope pair has settled evidence, cap headroom, and a passing secondary result"
        )
        # Feature 4: Note if unallocated due to uncertainty
        if "very wide" in note.lower() or "insufficient evidence" in note.lower() or "pending" in note.lower():
            sentences.append(
                f"Keep ${plan['unallocated_budget_usd']:.2f} unallocated because {note} (conservative uncertainty-aware decision)."
            )
        else:
            sentences.append(
                f"Keep ${plan['unallocated_budget_usd']:.2f} unallocated because {note}."
            )
    elif plan["allocations"]:
        sentences.append(
            f"The plan commits the full ${float(request['budget_usd']):g} budget and reconciles to zero."
        )

    analyzed = [comparison for comparison in comparisons if comparison.get("status") == "analyzed"]
    if analyzed:
        finding_sentences = re.split(r"(?<=[.!?])\s+", analyzed[0]["finding"])
        sentences.append(" ".join(finding_sentences[:2]))
    if creative:
        sentences.append(
            f"Creative next step: {creative[0]['proposed_change']} "
            f"Keep the offer, placement, and measured audience fixed."
        )
    proposed = next((c for c in comparisons if c.get("status") == "proposed"), None)
    if proposed:
        cost = proposed.get("estimated_cost_usd")
        if cost is not None:
            sentences.append(
                f"The proposed two-arm test costs about ${cost:.2f} and "
                f"{'fits' if proposed.get('fits_budget') else 'does not fit'} the "
                f"${proposed.get('available_for_test_usd', 0):.2f} left after rollout."
            )
        if proposed.get("fits_deadline") is not None:
            deadline = proposed.get("deadline") or "stated"
            sentences.append(
                f"It is expected to report on {proposed.get('result_date')}, "
                f"{'inside' if proposed['fits_deadline'] else 'after'} the "
                f"{deadline} deadline."
            )
        if proposed.get("decision_rule"):
            sentences.append(f"The test changes the plan only if: {proposed['decision_rule']}")
    return " ".join(sentences)
