"""AdRank Agent — interactive Streamlit frontend.

This is a thin presentation layer over the existing backend in ``code/agent/``.
All business logic (planning, evaluation, statistics, creative intelligence,
what-if simulation) stays in the backend modules; this file only calls them
and renders the results.

Run locally::

    streamlit run streamlit_app.py

Deploy to Streamlit Community Cloud by pointing it at this repository and
setting the ``GEMINI_API_KEY`` secret (optional — the app degrades gracefully
to deterministic mode when it is absent).
"""

from __future__ import annotations

import csv
import json
import os
import re
import sys
from datetime import date
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------------
# Backend wiring
# ---------------------------------------------------------------------------

HERE = os.path.dirname(os.path.abspath(__file__))
CODE_DIR = os.path.join(HERE, "code")
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)

from agent.data import load_archive  # noqa: E402
from agent.evaluator import evaluate_row, valid_source_ids  # noqa: E402
from agent.narrative import (  # noqa: E402
    analyzed_comparisons,
    creative_recommendations as narrative_creative,
    evidence_refs,
    proposed_comparison,
    rationale,
)
from agent.planner import excluded_reason, is_fundable, metric_list, plan as build_plan  # noqa: E402
from agent.statistics import prioritize_experiments  # noqa: E402
from agent.what_if import (  # noqa: E402
    compare_plans,
    generate_counterfactuals,
    parse_moves,
    simulate_reallocation,
    summarize_plan,
)

DATASET_DIR = os.environ.get("ADRANK_DATASET") or os.path.join(HERE, "dataset")

# ---------------------------------------------------------------------------
# Page config and theme helpers
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="AdRank Agent",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

PRIMARY = "#4F46E5"
ACCENT = "#06B6D4"
SUCCESS = "#10B981"
WARNING = "#F59E0B"
DANGER = "#EF4444"
MUTED = "#64748B"


def inject_styles() -> None:
    """Small CSS layer for a polished SaaS look."""
    st.markdown(
        """
        <style>
        .block-container { padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1400px; }
        [data-testid="stSidebar"] { border-right: 1px solid #E2E8F0; }
        [data-testid="stSidebar"] .block-container { padding-top: 1.5rem; }

        .hero {
            background: linear-gradient(135deg, #4F46E5 0%, #7C3AED 55%, #06B6D4 100%);
            color: #FFFFFF; border-radius: 16px; padding: 26px 30px; margin-bottom: 22px;
            box-shadow: 0 8px 24px rgba(79, 70, 229, 0.22);
        }
        .hero h1 { margin: 0 0 6px 0; font-size: 2.1rem; font-weight: 700; letter-spacing: -0.02em; }
        .hero p { margin: 0; opacity: 0.94; font-size: 1.02rem; }

        .kpi-card {
            background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 14px;
            padding: 16px 18px; box-shadow: 0 1px 3px rgba(15, 23, 42, 0.06);
            height: 100%;
        }
        .kpi-label { font-size: 0.74rem; text-transform: uppercase; letter-spacing: 0.07em;
                     color: #64748B; font-weight: 600; margin-bottom: 6px; }
        .kpi-value { font-size: 1.85rem; font-weight: 700; color: #0F172A; line-height: 1.15; }
        .kpi-sub { font-size: 0.82rem; color: #64748B; margin-top: 4px; }

        .section-title {
            font-size: 1.18rem; font-weight: 650; color: #0F172A;
            margin: 6px 0 2px 0; padding-bottom: 6px; border-bottom: 1px solid #E2E8F0;
        }
        .badge {
            display: inline-block; padding: 3px 10px; border-radius: 999px;
            font-size: 0.75rem; font-weight: 600; margin-right: 6px; margin-bottom: 4px;
        }
        .badge-measured { background: #DCFCE7; color: #166534; }
        .badge-projected { background: #FEF3C7; color: #92400E; }
        .badge-pending { background: #E0E7FF; color: #3730A3; }
        .badge-unavailable { background: #E2E8F0; color: #475569; }
        .muted-note { color: #64748B; font-size: 0.88rem; font-style: italic; }
        .footer-note { color: #94A3B8; font-size: 0.8rem; text-align: center; padding-top: 18px; }
        </style>
        """,
        unsafe_allow_html=True,
    )


inject_styles()


# ---------------------------------------------------------------------------
# Data loading (cached)
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner=False)
def get_archive(dataset_dir: str):
    """Load the campaign archive once per server process."""
    return load_archive(dataset_dir)


@st.cache_data(show_spinner=False)
def get_requests(dataset_dir: str) -> list[dict[str, str]]:
    """Read the scored requests CSV."""
    path = os.path.join(dataset_dir, "marketing_requests.csv")
    with open(path, newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


@st.cache_data(show_spinner=False)
def get_known_ids(dataset_dir: str) -> set[str]:
    """Archive-wide set of resolvable source IDs used by the evaluator."""
    return valid_source_ids(get_archive(dataset_dir))


def request_by_id(requests: list[dict[str, str]], case_id: str) -> dict[str, str] | None:
    for request in requests:
        if request["case_id"] == case_id:
            return request
    return None


def fmt_money(value: Any) -> str:
    """Format a dollar amount, tolerating ``None``."""
    try:
        return f"${float(value):,.2f}"
    except (TypeError, ValueError):
        return "—"


def fmt_number(value: Any, decimals: int = 2) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    if number == int(number):
        return f"{int(number):,}"
    return f"{number:,.{decimals}f}"


def status_badge(status: str | None) -> str:
    """Map a backend status string to a coloured pill."""
    mapping = {
        "confirmed": ("badge-measured", "measured"),
        "projected": ("badge-projected", "projected"),
        "pending": ("badge-pending", "pending"),
        "partial_window": ("badge-pending", "partial window"),
        "unavailable": ("badge-unavailable", "unavailable"),
        "analyzed": ("badge-measured", "analyzed"),
        "proposed": ("badge-projected", "proposed"),
    }
    css, label = mapping.get(status or "", ("badge-unavailable", status or "unknown"))
    return f'<span class="badge {css}">{label}</span>'


def kpi(label: str, value: str, sub: str = "") -> str:
    """Render one KPI tile as HTML."""
    sub_html = f'<div class="kpi-sub">{sub}</div>' if sub else ""
    return (
        f'<div class="kpi-card"><div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>{sub_html}</div>'
    )


def chart_base_layout(fig: go.Figure, title: str = "") -> go.Figure:
    """Apply a consistent look to every Plotly figure."""
    fig.update_layout(
        template="plotly_white",
        margin=dict(l=10, r=10, t=44 if title else 16, b=10),
        height=360,
        font=dict(family="Inter, system-ui, sans-serif", color="#0F172A", size=13),
        title=dict(text=title, font=dict(size=15, color="#0F172A")) if title else None,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(bgcolor="rgba(255,255,255,0.85)", bordercolor="#E2E8F0", borderwidth=1),
    )
    fig.update_xaxes(gridcolor="#F1F5F9", linecolor="#CBD5E1")
    fig.update_yaxes(gridcolor="#F1F5F9", linecolor="#CBD5E1")
    return fig


# ---------------------------------------------------------------------------
# Core backend call wrappers
# ---------------------------------------------------------------------------

def run_case(archive, request: dict[str, Any]) -> dict[str, Any]:
    """Run the existing backend for one request.

    Mirrors ``code/main.py::build_row`` without writing any file.
    """
    result = build_plan(archive, request)
    scope_ids = {
        s["scope_id"]
        for s in archive.scopes.get(request["case_id"], [])
        if s.get("eligible") == 1
    }
    comparisons = analyzed_comparisons(archive, request, scope_ids)
    creative = narrative_creative(archive, request, result)
    proposed = proposed_comparison(archive, request, result, creative[0] if creative else None)
    if proposed:
        comparisons = comparisons + [proposed]
    refs = evidence_refs(archive, request, result, comparisons, creative)
    return {
        "plan": result,
        "scope_ids": scope_ids,
        "comparisons": comparisons,
        "creative": creative,
        "refs": refs,
        "rationale": rationale(archive, request, result, comparisons, creative),
    }


def plan_frame(result: dict[str, Any]) -> pd.DataFrame:
    """Flatten a planner result into a display DataFrame."""
    rows = []
    allocations = result.get("allocations") or []
    index = {
        (a["scope"]["scope_id"], a["ad_variant_id"]): float(a["allocation_usd"])
        for a in allocations
    }
    for (scope_id, ad_id), metric in sorted(result.get("metrics", {}).items()):
        primary = metric.get("primary") or {}
        secondary = metric.get("secondary") or {}
        meta = metric.get("_meta") or {}
        scope = meta.get("scope") or {}
        rows.append(
            {
                "scope_id": scope_id,
                "region": scope.get("region") or scope.get("country") or scope_id,
                "ad_variant_id": ad_id,
                "allocation_usd": index.get((scope_id, ad_id), 0.0),
                "primary_metric": primary.get("name"),
                "primary_value": primary.get("value"),
                "primary_status": primary.get("status"),
                "secondary_metric": secondary.get("name"),
                "secondary_value": secondary.get("value"),
                "secondary_limit": secondary.get("limit"),
                "secondary_status": secondary.get("status"),
                "meets_limit": secondary.get("meets_limit"),
                "spend_usd": metric.get("spend_usd"),
                "outcomes": metric.get("qualifying_outcomes"),
                "fundable": is_fundable(metric),
                "reason": excluded_reason(metric),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

def sidebar() -> str:
    """Render the sidebar and return the selected page key."""
    with st.sidebar:
        st.markdown(
            """
            <div style="padding: 6px 0 14px 0;">
              <div style="font-size: 1.42rem; font-weight: 750; color: #0F172A;
                          letter-spacing: -0.02em;">🎯 AdRank Agent</div>
              <div style="font-size: 0.82rem; color: #64748B; margin-top: 2px;">
                AI Marketing Decision Agent</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        page = st.radio(
            "Navigation",
            ["Dashboard", "Campaign Analysis", "What-if Simulator",
             "Statistical Intelligence", "Creative Intelligence", "Ask AdRank"],
            label_visibility="collapsed",
        )

        st.markdown("---")
        st.markdown(
            "<div class='kpi-label'>Engine Status</div>", unsafe_allow_html=True
        )
        st.markdown(
            """
            <div style="font-size:0.83rem; color:#334155; line-height:1.7;">
            <span class="badge badge-measured">deterministic</span><br>
            <span style="color:#64748B;">0 API calls · 0 tokens · $0 cost</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if st.session_state.get("gemini_available"):
            st.markdown(
                "<span class='badge badge-measured'>Gemini enhanced</span>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                "<span class='badge badge-unavailable'>Gemini off (deterministic)</span>",
                unsafe_allow_html=True,
            )

        st.markdown("---")
        st.caption(
            "AdRank Agent — HackerRank Orchestrate December 2026. "
            "All figures come from the supplied campaign archive at each request's "
            "`as_of` cutoff."
        )
    return page


# ---------------------------------------------------------------------------
# Page A — Dashboard
# ---------------------------------------------------------------------------

def page_dashboard(archive, requests: list[dict[str, str]]) -> None:
    """Portfolio-level overview across all scored requests."""
    st.markdown(
        """
        <div class="hero">
          <h1>AdRank Agent — Portfolio Dashboard</h1>
          <p>Evidence-grounded budget allocation across every scored campaign request.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Build the portfolio view by running the backend for each request.
    if "portfolio" not in st.session_state:
        with st.spinner("Running the agent across all scored requests…"):
            portfolio = []
            for request in requests:
                result = build_plan(archive, request)
                allocations = result.get("allocations") or []
                allocated = sum(float(a["allocation_usd"]) for a in allocations)
                metrics = result.get("metrics") or {}
                outcomes = sum(
                    int(m.get("qualifying_outcomes") or 0)
                    for m in metrics.values()
                    if (m.get("primary") or {}).get("status") == "confirmed"
                )
                portfolio.append(
                    {
                        "case_id": request["case_id"],
                        "campaign_id": request["campaign_id"],
                        "objective": request["objective"],
                        "as_of": request["as_of"],
                        "budget_usd": float(request["budget_usd"]),
                        "allocated_usd": allocated,
                        "unallocated_usd": float(result.get("unallocated_budget_usd") or 0.0),
                        "placements": len(allocations),
                        "confirmed_outcomes": outcomes,
                        "candidate_ads": len(metrics),
                        "fundable_ads": sum(1 for m in metrics.values() if is_fundable(m)),
                    }
                )
            st.session_state["portfolio"] = portfolio

    portfolio = pd.DataFrame(st.session_state["portfolio"])

    total_budget = portfolio["budget_usd"].sum()
    total_allocated = portfolio["allocated_usd"].sum()
    total_outcomes = portfolio["confirmed_outcomes"].sum()
    total_placements = int(portfolio["placements"].sum())
    campaigns = portfolio["campaign_id"].nunique()

    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.markdown(kpi("Campaigns", f"{campaigns}", f"{len(portfolio)} scored requests"), unsafe_allow_html=True)
    with col2:
        st.markdown(kpi("Total Budget", fmt_money(total_budget), "across all requests"), unsafe_allow_html=True)
    with col3:
        st.markdown(
            kpi(
                "Allocated",
                fmt_money(total_allocated),
                f"{100 * total_allocated / total_budget:.1f}% utilization" if total_budget else "—",
            ),
            unsafe_allow_html=True,
        )
    with col4:
        st.markdown(kpi("Placements", f"{total_placements:,}", "funded ad/scope pairs"), unsafe_allow_html=True)
    with col5:
        st.markdown(kpi("Confirmed Outcomes", f"{total_outcomes:,}", "measured at cutoff"), unsafe_allow_html=True)

    st.markdown("")
    left, right = st.columns([1.15, 1])

    with left:
        st.markdown('<div class="section-title">Budget by Objective</div>', unsafe_allow_html=True)
        by_obj = portfolio.groupby("objective", as_index=False).agg(
            budget_usd=("budget_usd", "sum"),
            allocated_usd=("allocated_usd", "sum"),
        )
        by_obj["label"] = by_obj["objective"].map(
            {
                "cost_per_outcome": "Cost / Outcome",
                "max_confirmed_outcomes": "Max Outcomes",
                "net_value": "Net Value",
            }
        ).fillna(by_obj["objective"])
        fig = px.bar(
            by_obj,
            x="label",
            y=["budget_usd", "allocated_usd"],
            barmode="group",
            labels={"value": "USD", "variable": ""},
            color_discrete_map={"budget_usd": "#CBD5E1", "allocated_usd": PRIMARY},
        )
        fig.update_traces(texttemplate="$%{y:,.0f}", textposition="outside", cliponaxis=False)
        st.plotly_chart(chart_base_layout(fig), width='stretch')

    with right:
        st.markdown('<div class="section-title">Request Objective Mix</div>', unsafe_allow_html=True)
        counts = portfolio["objective"].value_counts().reset_index()
        counts.columns = ["objective", "requests"]
        counts["label"] = counts["objective"].map(
            {
                "cost_per_outcome": "Cost / Outcome",
                "max_confirmed_outcomes": "Max Outcomes",
                "net_value": "Net Value",
            }
        ).fillna(counts["objective"])
        fig = px.pie(
            counts,
            values="requests",
            names="label",
            hole=0.55,
            color_discrete_sequence=[PRIMARY, ACCENT, "#A78BFA"],
        )
        fig.update_traces(textposition="inside", textinfo="label+percent")
        st.plotly_chart(chart_base_layout(fig, "Scored requests by objective"), width='stretch')

    st.markdown("")
    mid_left, mid_right = st.columns(2)

    with mid_left:
        st.markdown('<div class="section-title">Budget Utilization Distribution</div>', unsafe_allow_html=True)
        portfolio["utilization"] = 100 * portfolio["allocated_usd"] / portfolio["budget_usd"].replace(0, pd.NA)
        fig = px.histogram(
            portfolio.dropna(subset=["utilization"]),
            x="utilization",
            nbins=25,
            color_discrete_sequence=[ACCENT],
            labels={"utilization": "% of request budget allocated"},
        )
        st.plotly_chart(chart_base_layout(fig), width='stretch')

    with mid_right:
        st.markdown('<div class="section-title">Evidence Funnel</div>', unsafe_allow_html=True)
        funnel = pd.DataFrame(
            {
                "Stage": ["Candidate ad/scope pairs", "Fundable after evidence gates", "Funded placements"],
                "Count": [
                    int(portfolio["candidate_ads"].sum()),
                    int(portfolio["fundable_ads"].sum()),
                    total_placements,
                ],
            }
        )
        fig = px.funnel(
            funnel,
            x="Count",
            y="Stage",
            color_discrete_sequence=[PRIMARY, ACCENT, SUCCESS],
        )
        fig.update_traces(textinfo="value+percent initial")
        st.plotly_chart(chart_base_layout(fig), width='stretch')

    st.markdown("")
    st.markdown('<div class="section-title">Case Portfolio</div>', unsafe_allow_html=True)
    show_cols = [
        "case_id", "campaign_id", "objective", "as_of", "budget_usd",
        "allocated_usd", "unallocated_usd", "placements", "confirmed_outcomes",
    ]
    st.dataframe(
        portfolio[show_cols].rename(
            columns={
                "case_id": "Case", "campaign_id": "Campaign", "objective": "Objective",
                "as_of": "As of", "budget_usd": "Budget", "allocated_usd": "Allocated",
                "unallocated_usd": "Unallocated", "placements": "Placements",
                "confirmed_outcomes": "Outcomes",
            }
        ),
        width='stretch',
        hide_index=True,
        height=340,
    )


# ---------------------------------------------------------------------------
# Page B — Campaign Analysis
# ---------------------------------------------------------------------------

def page_analysis(archive, requests: list[dict[str, str]], known_ids: set[str]) -> None:
    """Analyze one request end-to-end through the existing backend."""
    st.markdown(
        """
        <div class="hero">
          <h1>Campaign Analysis</h1>
          <p>Run the deterministic planner and evaluator on any scored request.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    labels = {
        r["case_id"]: f"{r['case_id']} · {r['campaign_id']} · {r['objective']} · {fmt_money(r['budget_usd'])}"
        for r in requests
    }
    case_id = st.selectbox(
        "Select a request",
        options=list(labels),
        format_func=lambda cid: labels[cid],
        key="analysis_case",
    )
    request = request_by_id(requests, case_id)
    if request is None:
        st.error("Request not found.")
        return

    c1, c2, c3, c4 = st.columns([1.1, 1, 1, 1])
    with c1:
        st.markdown(kpi("Budget", fmt_money(request["budget_usd"])), unsafe_allow_html=True)
    with c2:
        st.markdown(kpi("Objective", request["objective"].replace("_", " ")), unsafe_allow_html=True)
    with c3:
        st.markdown(kpi("Cutoff", request["as_of"]), unsafe_allow_html=True)
    with c4:
        st.markdown(
            kpi("Protected metric", request["secondary_metric"], f"{request['secondary_operator']} {request['secondary_limit_pct']}%"),
            unsafe_allow_html=True,
        )

    st.markdown("")
    st.markdown('<div class="section-title">Client Request</div>', unsafe_allow_html=True)
    st.info(request["question"], icon="📌")

    if st.button("🔍 Analyze request", type="primary", key="analyze_btn"):
        with st.spinner("Running planner, narrative, and evaluator…"):
            st.session_state["analysis_result"] = run_case(archive, request)
            st.session_state["analysis_case_id"] = case_id

    if "analysis_result" not in st.session_state or st.session_state.get("analysis_case_id") != case_id:
        st.caption("Press **Analyze request** to run the backend for this case.")
        return

    outcome = st.session_state["analysis_result"]
    plan = outcome["plan"]
    frame = plan_frame(plan)

    st.markdown("")
    k1, k2, k3, k4 = st.columns(4)
    allocated = sum(float(a["allocation_usd"]) for a in plan["allocations"])
    budget = float(request["budget_usd"])
    with k1:
        st.markdown(kpi("Allocated", fmt_money(allocated), f"{100 * allocated / budget:.1f}% of budget"), unsafe_allow_html=True)
    with k2:
        st.markdown(kpi("Unallocated", fmt_money(plan["unallocated_budget_usd"])), unsafe_allow_html=True)
    with k3:
        st.markdown(kpi("Placements", str(len(plan["allocations"])), "recommended ad/scope pairs"), unsafe_allow_html=True)
    with k4:
        st.markdown(kpi("Citations", str(len(outcome["refs"])), "resolvable evidence refs"), unsafe_allow_html=True)

    st.markdown("")
    st.markdown('<div class="section-title">Recommended Allocations</div>', unsafe_allow_html=True)
    if plan["allocations"]:
        alloc_rows = []
        for allocation in plan["allocations"]:
            scope_id = allocation["scope"]["scope_id"]
            ad_id = allocation["ad_variant_id"]
            metric = plan["metrics"].get((scope_id, ad_id)) or {}
            primary = metric.get("primary") or {}
            secondary = metric.get("secondary") or {}
            scope = (metric.get("_meta") or {}).get("scope") or {}
            alloc_rows.append(
                {
                    "Ad variant": ad_id,
                    "Scope": scope_id,
                    "Region": scope.get("region") or scope.get("country") or "—",
                    "Allocation": float(allocation["allocation_usd"]),
                    "Primary metric": primary.get("name"),
                    "Primary value": primary.get("value"),
                    "Primary status": primary.get("status"),
                    "Protected metric": secondary.get("name"),
                    "Protected value": secondary.get("value"),
                    "Limit": secondary.get("limit"),
                    "Meets limit": secondary.get("meets_limit"),
                }
            )
        st.dataframe(
            pd.DataFrame(alloc_rows),
            width='stretch',
            hide_index=True,
            column_config={
                "Allocation": st.column_config.NumberColumn(format="$%.2f"),
                "Primary value": st.column_config.NumberColumn(format="%.4f"),
                "Protected value": st.column_config.NumberColumn(format="%.2f %%"),
                "Limit": st.column_config.NumberColumn(format="%.2f %%"),
            },
        )
    else:
        st.warning(
            "No placement clears the evidence bar. The agent never forces spending "
            "when the evidence does not support an allocation."
        )

    st.markdown("")
    lcol, rcol = st.columns([1.25, 1])

    with lcol:
        st.markdown('<div class="section-title">All Candidate Placements</div>', unsafe_allow_html=True)
        if not frame.empty:
            display = frame.copy()
            display["primary_value"] = display["primary_value"].round(4)
            st.dataframe(
                display[
                    ["scope_id", "region", "ad_variant_id", "allocation_usd",
                     "primary_metric", "primary_value", "primary_status",
                     "secondary_metric", "secondary_value", "secondary_limit",
                     "secondary_status", "fundable", "reason"]
                ].rename(
                    columns={
                        "scope_id": "Scope", "region": "Region", "ad_variant_id": "Ad",
                        "allocation_usd": "Allocation", "primary_metric": "Primary",
                        "primary_value": "Primary value", "primary_status": "Primary status",
                        "secondary_metric": "Protected", "secondary_value": "Protected value",
                        "secondary_limit": "Limit", "secondary_status": "Protected status",
                        "fundable": "Fundable", "reason": "Decision note",
                    }
                ),
                width='stretch',
                hide_index=True,
                height=320,
                column_config={
                    "Allocation": st.column_config.NumberColumn(format="$%.2f"),
                    "Primary value": st.column_config.NumberColumn(format="%.4f"),
                    "Protected value": st.column_config.NumberColumn(format="%.2f %%"),
                    "Limit": st.column_config.NumberColumn(format="%.2f %%"),
                },
            )

    with rcol:
        st.markdown('<div class="section-title">Measured vs Projected</div>', unsafe_allow_html=True)
        st.markdown(
            """
            <div style="font-size:0.85rem; color:#475569; line-height:1.6;">
            <span class="badge badge-measured">measured</span>
            observed from delivery and outcome reports published on or before the cutoff.<br>
            <span class="badge badge-projected">projected</span>
            derived from the request's own arithmetic (booking price × historical rate).<br>
            <span class="badge badge-pending">pending</span>
            the outcome report exists but is not yet published — funding is deferred.<br>
            <span class="badge badge-unavailable">unavailable</span>
            no usable report at the cutoff; this is not the same as a measured zero.
            </div>
            """,
            unsafe_allow_html=True,
        )

        if not frame.empty:
            status_counts = frame["primary_status"].fillna("unavailable").value_counts()
            fig = px.bar(
                status_counts.reset_index(),
                x="primary_status", y="count",
                labels={"primary_status": "Evidence status", "count": "Ad/scope pairs"},
                color_discrete_sequence=[SUCCESS, WARNING, ACCENT, MUTED],
            )
            st.plotly_chart(chart_base_layout(fig), width='stretch')

        if plan.get("scope_notes"):
            st.markdown('<div class="section-title">Why other scopes received nothing</div>', unsafe_allow_html=True)
            for note in plan["scope_notes"]:
                st.markdown(f"- {note}")

    st.markdown("")
    st.markdown('<div class="section-title">Decision Rationale</div>', unsafe_allow_html=True)
    st.markdown(outcome["rationale"])

    if outcome["refs"]:
        st.markdown("")
        st.markdown('<div class="section-title">Evidence Trail</div>', unsafe_allow_html=True)
        ref_rows = []
        for ref in outcome["refs"]:
            ref_rows.append(
                {
                    "Source ID": ref.get("source_id"),
                    "Evidence type": ref.get("evidence_type", "measured"),
                    "Detail": ref.get("detail"),
                }
            )
        st.dataframe(
            pd.DataFrame(ref_rows),
            width='stretch',
            hide_index=True,
            height=300,
        )

    st.markdown("")
    st.markdown('<div class="section-title">Independent Evaluator Verdict</div>', unsafe_allow_html=True)
    with st.spinner("Evaluating…"):
        row = {
            "case_id": request["case_id"],
            "allocations_json": json.dumps(plan["allocations"]),
            "unallocated_budget_usd": plan["unallocated_budget_usd"],
            "decision_metrics_json": json.dumps(metric_list(plan)),
            "creative_recommendations_json": json.dumps(outcome["creative"]),
            "comparisons_json": json.dumps(
                [{k: v for k, v in c.items() if not k.startswith("_")} for c in outcome["comparisons"]]
            ),
            "evidence_refs_json": json.dumps(outcome["refs"]),
            "rationale": outcome["rationale"],
        }
        verdict = evaluate_row(archive, request, row, known_ids)

    if verdict["status"] == "PASS":
        st.success(f"**PASS** — {request['case_id']} reconciles, respects every cap and limit, and every citation resolves.")
    else:
        st.error(f"**FAIL** — {request['case_id']}")
        for message in verdict["errors"]:
            st.markdown(f"- {message}")
    with st.expander("Evaluator steps"):
        for step in verdict.get("steps", []):
            st.markdown(f"- {step}")


# ---------------------------------------------------------------------------
# Page C — What-if Simulator
# ---------------------------------------------------------------------------

def page_what_if(archive, requests: list[dict[str, str]]) -> None:
    """Counterfactual reallocation using the existing what-if engine."""
    st.markdown(
        """
        <div class="hero">
          <h1>What-if Simulator</h1>
          <p>Move money between placements and see whether the plan gets better or worse — and why.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    labels = {
        r["case_id"]: f"{r['case_id']} · {r['campaign_id']} · {fmt_money(r['budget_usd'])}"
        for r in requests
    }
    case_id = st.selectbox(
        "Select a request",
        options=list(labels),
        format_func=lambda cid: labels[cid],
        key="whatif_case",
        index=(list(labels).index("case_38") if "case_38" in labels else 0),
    )
    request = request_by_id(requests, case_id)
    if request is None:
        st.error("Request not found.")
        return

    baseline = build_plan(archive, request)
    summary = summarize_plan(archive, request, baseline)

    b1, b2, b3, b4 = st.columns(4)
    with b1:
        st.markdown(kpi("Budget", fmt_money(summary["budget_usd"])), unsafe_allow_html=True)
    with b2:
        st.markdown(kpi("Allocated", fmt_money(summary["allocated_usd"]), f"{summary['budget_utilization_pct']:.1f}% utilized"), unsafe_allow_html=True)
    with b3:
        st.markdown(kpi("Placements", str(summary["placement_count"])), unsafe_allow_html=True)
    with b4:
        st.markdown(
            kpi(
                "Blended measured CPO",
                fmt_money(summary["blended_measured_cost_per_outcome"]),
                "from historical spend",
            ),
            unsafe_allow_html=True,
        )

    st.markdown("")
    mode = st.radio(
        "Simulation mode",
        ["Automatic alternatives", "Manual budget move"],
        horizontal=True,
        key="whatif_mode",
    )

    if mode == "Automatic alternatives":
        if st.button("✨ Generate alternatives", type="primary", key="gen_alt"):
            with st.spinner("Enumerating feasible reallocations…"):
                candidates = generate_counterfactuals(archive, request, baseline)
                st.session_state["whatif_candidates"] = candidates
                st.session_state["whatif_case_id"] = case_id

        candidates = st.session_state.get("whatif_candidates")
        if not candidates:
            st.caption("Press **Generate alternatives** to enumerate reallocations the planner did not choose.")
            return
        if st.session_state.get("whatif_case_id") != case_id:
            st.info("Case changed — regenerate alternatives for the new request.")
            return

        st.markdown("")
        st.markdown('<div class="section-title">Ranked Alternatives</div>', unsafe_allow_html=True)
        rows = []
        for candidate in candidates[:12]:
            rows.append(
                {
                    "Move": candidate.get("description") or candidate.get("move_description") or "—",
                    "Verdict": candidate.get("verdict", "—"),
                    "Score delta": candidate.get("score_delta"),
                    "Projected CPO": candidate.get("projected_cost_per_outcome"),
                    "Reasons": "; ".join(candidate.get("reasons") or [])[:220],
                }
            )
        if rows:
            st.dataframe(pd.DataFrame(rows), width='stretch', hide_index=True)
        else:
            st.info("No feasible alternative found for this request.")

    else:
        st.markdown(
            """
            <div style="font-size:0.88rem; color:#475569;">
            Use the existing move parser. Format: <code>move $30 from ad_05 to ad_07</code>.
            Multiple moves can be chained with <code>and</code>.
            </div>
            """,
            unsafe_allow_html=True,
        )
        move_text = st.text_input(
            "Move command",
            value="move $30 from ad_05 to ad_07",
            key="whatif_move",
        )
        if st.button("▶️ Run simulation", type="primary", key="run_move"):
            moves = parse_moves(move_text)
            if not moves:
                st.error("Could not parse a move from that text. Expected `move $30 from ad_05 to ad_07`.")
            else:
                with st.spinner("Simulating reallocation…"):
                    counterfactual, rejections = simulate_reallocation(archive, request, baseline, moves)
                    comparison = compare_plans(archive, request, baseline, counterfactual, moves)
                    st.session_state["whatif_comparison"] = comparison
                    st.session_state["whatif_rejections"] = rejections
                    st.session_state["whatif_case_id"] = case_id

        comparison = st.session_state.get("whatif_comparison")
        if comparison is None:
            st.caption("Press **Run simulation** to evaluate the move.")
            return
        if st.session_state.get("whatif_case_id") != case_id:
            st.info("Case changed — rerun the simulation for the new request.")
            return

        rejections = st.session_state.get("whatif_rejections") or []
        if rejections:
            st.markdown("")
            st.markdown('<div class="section-title">Feasibility Checks</div>', unsafe_allow_html=True)
            for rejection in rejections:
                st.error(f"**Rejected** — {rejection.move.describe()}: {rejection.reason}")
        else:
            st.success("All requested moves pass eligibility, scope caps, signed limits, and shared caps.")

        st.markdown("")
        st.markdown('<div class="section-title">Baseline vs Alternative</div>', unsafe_allow_html=True)
        verdict = comparison.verdict
        colour = {"better": SUCCESS, "worse": DANGER}.get(verdict, WARNING)
        icon = {"better": "🟢", "worse": "🔴"}.get(verdict, "🟡")
        st.markdown(
            f"<div style='font-size:1.05rem; font-weight:650; color:{colour};'>{icon} Verdict: {verdict.upper()}</div>",
            unsafe_allow_html=True,
        )

        base_summary = comparison.baseline
        alt_summary = comparison.counterfactual

        comp_rows = []
        for metric_name, label, better in [
            ("allocated_usd", "Allocated USD", None),
            ("unallocated_usd", "Unallocated USD", None),
            ("budget_utilization_pct", "Budget utilization %", None),
            ("placement_count", "Placements", None),
            ("blended_measured_cost_per_outcome", "Blended measured CPO", "lower"),
            ("blended_projected_cost_per_outcome", "Blended projected CPO", "lower"),
            ("blended_projected_outcomes", "Blended projected outcomes", "higher"),
        ]:
            base_value = base_summary.get(metric_name)
            alt_value = alt_summary.get(metric_name)
            delta = None
            if isinstance(base_value, (int, float)) and isinstance(alt_value, (int, float)):
                delta = alt_value - base_value
            comp_rows.append(
                {
                    "Metric": label,
                    "Baseline": base_value,
                    "Alternative": alt_value,
                    "Delta": delta,
                }
            )
        st.dataframe(
            pd.DataFrame(comp_rows),
            width='stretch',
            hide_index=True,
            column_config={
                "Baseline": st.column_config.NumberColumn(format="%.4f"),
                "Alternative": st.column_config.NumberColumn(format="%.4f"),
                "Delta": st.column_config.NumberColumn(format="%+.4f"),
            },
        )

        if comparison.reasons:
            st.markdown("**Why:**")
            for reason in comparison.reasons:
                st.markdown(f"- {reason}")
        if comparison.warnings:
            st.markdown("**Warnings:**")
            for warning in comparison.warnings:
                st.markdown(f"- {warning}")

        if comparison.changes:
            st.markdown("")
            st.markdown('<div class="section-title">Placement Changes</div>', unsafe_allow_html=True)
            st.dataframe(
                pd.DataFrame(comparison.changes),
                width='stretch',
                hide_index=True,
            )


# ---------------------------------------------------------------------------
# Page D — Statistical Intelligence
# ---------------------------------------------------------------------------

def page_statistics(archive, requests: list[dict[str, str]]) -> None:
    """A/B comparison intelligence: CIs, tests, MDE, prioritization."""
    st.markdown(
        """
        <div class="hero">
          <h1>Statistical Intelligence</h1>
          <p>Completed A/B comparisons with confidence intervals, significance tests, and effect size.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    labels = {
        r["case_id"]: f"{r['case_id']} · {r['campaign_id']}"
        for r in requests
    }
    case_id = st.selectbox(
        "Select a request",
        options=list(labels),
        format_func=lambda cid: labels[cid],
        key="stats_case",
    )
    request = request_by_id(requests, case_id)
    if request is None:
        st.error("Request not found.")
        return

    result = build_plan(archive, request)
    scope_ids = {
        s["scope_id"]
        for s in archive.scopes.get(request["case_id"], [])
        if s.get("eligible") == 1
    }
    comparisons = analyzed_comparisons(archive, request, scope_ids)

    if not comparisons:
        st.info(
            "No completed A/B comparison is relevant to this request at its cutoff. "
            "The agent only reports a comparison when the request asks for one or "
            "when it is directly relevant."
        )
        return

    for comparison in comparisons:
        stats = comparison.get("_statistics") or {}
        if not stats:
            continue
        st.markdown("")
        st.markdown(
            f'<div class="section-title">{comparison.get("comparison_id", "Comparison")} '
            f'· {comparison.get("status", "analyzed")}</div>',
            unsafe_allow_html=True,
        )

        varied = comparison.get("varied") or []
        held = comparison.get("held_fixed") or []
        st.markdown(
            f"**Varied:** {', '.join(varied) if varied else '—'}  |  "
            f"**Held fixed:** {', '.join(held) if held else '—'}"
        )
        if not comparison.get("_isolated", True):
            st.warning(
                "This comparison changed more than one element, so it reflects the "
                "full ad rather than an isolated cause."
            )

        arm_stats = stats.get("arm_stats") or []
        if arm_stats:
            arm_rows = []
            for arm in arm_stats:
                arm_rows.append(
                    {
                        "Arm": arm.get("name"),
                        "Spend": arm.get("spend_usd"),
                        "Outcomes": arm.get("outcomes"),
                        "CPO": arm.get("cpo_rate"),
                        "CPO 95% CI": arm.get("cpo_text"),
                        "MDE @80% power": arm.get("mde_text"),
                        "Status": arm.get("cpo_status"),
                    }
                )
            st.dataframe(
                pd.DataFrame(arm_rows),
                width='stretch',
                hide_index=True,
                column_config={
                    "Spend": st.column_config.NumberColumn(format="$%.2f"),
                    "Outcomes": st.column_config.NumberColumn(format="%d"),
                    "CPO": st.column_config.NumberColumn(format="$%.4f"),
                },
            )

        comparisons_stats = stats.get("comparisons") or []
        if comparisons_stats:
            st.markdown("**Hypothesis tests**")
            test_rows = []
            for item in comparisons_stats:
                prop = item.get("prop_test") or {}
                secondary = item.get("secondary_test") or {}
                ci_diff = prop.get("ci_diff")
                test_rows.append(
                    {
                        "Arm pair": " vs ".join(item.get("arm_pair") or ["—", "—"]),
                        "Outcome test": prop.get("status", "—"),
                        "p-value": prop.get("p_value"),
                        "z": prop.get("z"),
                        "95% CI for difference": (
                            f"[{ci_diff[0]:.4f}, {ci_diff[1]:.4f}]" if ci_diff else "—"
                        ),
                        "Protected test": secondary.get("status", "—"),
                        "Protected p": secondary.get("p_value"),
                    }
                )
            st.dataframe(
                pd.DataFrame(test_rows),
                width='stretch',
                hide_index=True,
                column_config={
                    "p-value": st.column_config.NumberColumn(format="%.4f"),
                    "z": st.column_config.NumberColumn(format="%.3f"),
                    "Protected p": st.column_config.NumberColumn(format="%.4f"),
                },
            )

        overall = stats.get("overall") or {}
        verdict = overall.get("overall_verdict", "inconclusive")
        if verdict == "better":
            st.success(f"Statistical verdict: **{verdict}** — evidence favours one arm.")
        elif verdict == "worse":
            st.warning(f"Statistical verdict: **{verdict}** — evidence favours the other arm.")
        elif verdict == "inconclusive_pending":
            st.warning(f"Statistical verdict: **{verdict}** — pending or insufficient data.")
        else:
            st.info(f"Statistical verdict: **{verdict}** — no statistically significant difference detected.")

        if overall.get("has_insufficient_evidence"):
            st.caption(
                "Some arms have small samples or pending outcome reports, so a "
                "statistical comparison is not feasible for them."
            )

        if comparison.get("finding"):
            with st.expander("Full finding text"):
                st.markdown(comparison["finding"])

    # Experiment prioritization (only meaningful with more than one comparison)
    analyzed = [c for c in comparisons if c.get("status") == "analyzed"]
    if len(analyzed) > 1:
        st.markdown("")
        st.markdown('<div class="section-title">Experiment Prioritization</div>', unsafe_allow_html=True)
        prioritized = prioritize_experiments(analyzed, request)
        factor_rows = []
        for item in prioritized:
            factors = item.get("priority_factors") or {}
            factor_rows.append(
                {
                    "Comparison": item.get("comparison_id"),
                    "Priority score": item.get("priority_score"),
                    "Evidence gap": factors.get("evidence_gap"),
                    "Sample size": factors.get("sample_size"),
                    "Potential impact": factors.get("potential_impact"),
                    "Confounding penalty": factors.get("confounding_penalty"),
                    "Pending resolution": factors.get("pending_resolution"),
                    "MDE ratio": factors.get("mde_ratio"),
                }
            )
        st.dataframe(
            pd.DataFrame(factor_rows),
            width='stretch',
            hide_index=True,
            column_config={
                "Priority score": st.column_config.NumberColumn(format="%.3f"),
                "Evidence gap": st.column_config.NumberColumn(format="%.3f"),
                "Sample size": st.column_config.NumberColumn(format="%.3f"),
                "Potential impact": st.column_config.NumberColumn(format="%.3f"),
                "Confounding penalty": st.column_config.NumberColumn(format="%.3f"),
                "Pending resolution": st.column_config.NumberColumn(format="%.3f"),
                "MDE ratio": st.column_config.NumberColumn(format="%.3f"),
            },
        )
        st.caption(
            "Six transparent factors, no hidden weights. Confounding penalty and "
            "pending resolution are gates, not rewards: a confounded or pending "
            "experiment scores lower, not higher."
        )


# ---------------------------------------------------------------------------
# Page E — Creative Intelligence
# ---------------------------------------------------------------------------

def page_creative(archive, requests: list[dict[str, str]]) -> None:
    """Creative recommendations and media analysis."""
    st.markdown(
        """
        <div class="hero">
          <h1>Creative Intelligence</h1>
          <p>Evidence-grounded keep / edit / make recommendations with the measurement behind them.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    labels = {
        r["case_id"]: f"{r['case_id']} · {r['campaign_id']}"
        for r in requests
    }
    case_id = st.selectbox(
        "Select a request",
        options=list(labels),
        format_func=lambda cid: labels[cid],
        key="creative_case",
    )
    request = request_by_id(requests, case_id)
    if request is None:
        st.error("Request not found.")
        return

    result = build_plan(archive, request)
    creative = narrative_creative(archive, request, result)

    if not creative:
        st.info(
            "This request does not ask for a creative recommendation. The agent "
            "only produces one when the client asks to keep, edit, make, or test "
            "creative work."
        )
        return

    for rec in creative:
        st.markdown("")
        st.markdown(
            f'<div class="section-title">Recommendation for {rec.get("ad_variant_id")}</div>',
            unsafe_allow_html=True,
        )
        st.markdown(f"**Element:** {rec.get('element')}")
        st.markdown(f"**Reference:** {rec.get('reference')}")
        st.markdown(f"**Proposed change:** {rec.get('proposed_change')}")
        st.markdown("**Reason:**")
        st.markdown(rec.get("reason") or "")
        if rec.get("source_id"):
            st.caption(f"Source: `{rec['source_id']}`")

    # Media descriptions
    st.markdown("")
    st.markdown('<div class="section-title">Media Observations</div>', unsafe_allow_html=True)
    try:
        from agent.vision import get_media_descriptions_for_ad
    except Exception as exc:  # pragma: no cover
        st.error(f"Vision module unavailable: {exc}")
        return

    ad_ids = [rec.get("ad_variant_id") for rec in creative if rec.get("ad_variant_id")]
    for ad_id in ad_ids:
        ad = archive.ads.get(ad_id) or {}
        descriptions = get_media_descriptions_for_ad(ad, DATASET_DIR)
        if not descriptions:
            st.markdown(f"**{ad_id}** — no media asset referenced.")
            continue
        for item in descriptions:
            st.markdown(f"**{ad_id}** · `{item.media_path}`")
            st.markdown(f"- Source: `{item.source}`")
            st.markdown(f"- {item.description}")
            if item.key_elements:
                st.markdown(f"- Key elements: {'; '.join(item.key_elements)}")
            if item.text_content:
                st.markdown(f"- Visible text: {'; '.join(item.text_content)}")

    st.markdown("")
    st.info(
        "Media observations come from the deterministic filename heuristic. "
        "Gemini vision mode is optional and activates only when a `GEMINI_API_KEY` "
        "secret is configured; without it the agent still produces the same "
        "recommendations from copy, comparisons, and measured performance.",
        icon="ℹ️",
    )


# ---------------------------------------------------------------------------
# Page F — Ask AdRank (conversational Q&A over the same backend)
# ---------------------------------------------------------------------------

# Example questions offered to a first-time visitor.  Each one is answerable
# from the supplied archive, so every suggestion returns a grounded answer.
SUGGESTED_QUESTIONS = [
    "Why did AdRank choose this advertisement?",
    "Explain the allocation for case_36.",
    "Which campaign has the lowest cost per outcome?",
    "Compare case_36 and case_38.",
    "Why was a what-if alternative classified as WORSE?",
    "What happens if I move $145 from ad_67 to ad_68 in case_38?",
    "Explain the statistical confidence of the comparison in case_36.",
    "What happens if I change the budget for case_36?",
    "Summarize the most important findings in this dataset.",
]


def _find_case(requests: list[dict[str, str]], case_id: str) -> dict[str, str] | None:
    """Look up a request by its ``case_XX`` identifier."""
    return request_by_id(requests, case_id)


def _case_ids_in(text: str) -> list[str]:
    """Extract every ``case_XX`` identifier mentioned in free text."""
    return [f"case_{n}" for n in re.findall(r"\bcase[_\s-]?(\d+)\b", text.lower())]


def _ad_ids_in(text: str) -> list[str]:
    """Extract every ``ad_XX`` identifier mentioned in free text."""
    return re.findall(r"\bad[_\s-]?(\d+)\b", text.lower())


def _objective_label(objective: str) -> str:
    return {
        "cost_per_outcome": "lowest cost per outcome",
        "max_confirmed_outcomes": "most confirmed outcomes",
        "net_value": "highest net value",
    }.get(objective, objective.replace("_", " "))


def _metric_for(plan: dict[str, Any], scope_id: str, ad_id: str) -> dict[str, Any] | None:
    return (plan.get("metrics") or {}).get((scope_id, ad_id))


def _format_ci(metric: dict[str, Any]) -> str:
    """Return the 95% CI text for a metric, or an empty string."""
    return metric.get("cpo_text") or ""


def _answer_allocation_question(
    archive,
    requests: list[dict[str, str]],
    question: str,
    case_id: str | None,
) -> tuple[str, dict[str, Any]]:
    """Explain why the planner chose the placements it chose for one case."""
    if not case_id:
        # Default to the highest-budget request so the answer is still concrete.
        case_id = max(requests, key=lambda r: float(r["budget_usd"]))["case_id"]

    request = _find_case(requests, case_id)
    if request is None:
        return (
            f"I could not find `{case_id}` in the supplied requests file. "
            f"Available cases run from `{requests[0]['case_id']}` to "
            f"`{requests[-1]['case_id']}`.",
            {},
        )

    result = build_plan(archive, request)
    allocations = result.get("allocations") or []
    budget = float(request["budget_usd"])
    allocated = sum(float(a["allocation_usd"]) for a in allocations)
    objective = request["objective"]

    lines: list[str] = []
    lines.append(
        f"**{case_id} · {request['campaign_id']}** — objective: {objective.replace('_', ' ')} "
        f"(AdRank ranks placements by {_objective_label(objective)}). "
        f"Budget {fmt_money(budget)}, cutoff `{request['as_of']}`."
    )
    lines.append("")

    if not allocations:
        lines.append(
            "AdRank recommended **no placement**. The agent never forces spending "
            "when the evidence at the cutoff does not support an allocation."
        )
    else:
        lines.append(
            f"AdRank funded **{len(allocations)} placement(s)** totalling "
            f"{fmt_money(allocated)} ({100 * allocated / budget:.1f}% of the "
            f"{fmt_money(budget)} budget); {fmt_money(result['unallocated_budget_usd'])} "
            "remained unallocated."
        )
        lines.append("")
        lines.append("| Ad | Scope | Allocation | Primary metric | Evidence | Protected metric |")
        lines.append("|---|---|---:|---|---|---|")
        for allocation in allocations:
            scope_id = allocation["scope"]["scope_id"]
            ad_id = allocation["ad_variant_id"]
            metric = _metric_for(result, scope_id, ad_id) or {}
            primary = metric.get("primary") or {}
            secondary = metric.get("secondary") or {}
            protected = (
                f"{secondary.get('name')} {secondary.get('value')}% "
                f"(limit {secondary.get('limit')}%)"
                if secondary.get("value") is not None
                else (secondary.get("name") or "—")
            )
            lines.append(
                f"| `{ad_id}` | `{scope_id}` | {fmt_money(allocation['allocation_usd'])} | "
                f"{primary.get('name')} = {fmt_number(primary.get('value'), 4)} "
                f"({primary.get('status')}) | {metric.get('cpo_text') or '—'} | {protected} |"
            )

    # Why the other candidates were excluded.
    excluded = [
        (key, metric)
        for key, metric in (result.get("metrics") or {}).items()
        if not is_fundable(metric)
    ]
    if excluded:
        lines.append("")
        lines.append("**Candidates the evidence gates rejected:**")
        for (scope_id, ad_id), metric in sorted(excluded):
            lines.append(
                f"- `{ad_id}` in `{scope_id}` — {excluded_reason(metric)} "
                f"(source: `{(metric.get('_meta') or {}).get('scope', {}).get('scope_id', scope_id)}`)"
            )

    if result.get("scope_notes"):
        lines.append("")
        lines.append("**Scope notes:**")
        for note in result["scope_notes"]:
            lines.append(f"- {note}")

    lines.append("")
    lines.append(
        "**Evidence source:** the delivery and outcome reports published on or before "
        f"`{request['as_of']}`, via `agent.planner.plan` and `agent.metrics.all_metrics`."
    )

    meta = {
        "case_id": case_id,
        "campaign_id": request["campaign_id"],
        "source": "agent.planner.plan / agent.metrics.all_metrics",
    }
    return "\n".join(lines), meta


def _answer_lowest_cpo_question(
    archive,
    requests: list[dict[str, str]],
    question: str,
) -> tuple[str, dict[str, Any]]:
    """Rank campaigns by their best measured, settled cost per outcome."""
    rows = []
    for request in requests:
        result = build_plan(archive, request)
        for (scope_id, ad_id), metric in (result.get("metrics") or {}).items():
            primary = metric.get("primary") or {}
            if primary.get("name") != "cost_per_outcome":
                continue
            if primary.get("status") != "confirmed" or primary.get("value") is None:
                continue
            if float(primary["value"]) <= 0:
                continue
            if not (metric.get("qualifying_outcomes") or 0):
                continue
            rows.append(
                {
                    "case_id": request["case_id"],
                    "campaign_id": request["campaign_id"],
                    "ad_variant_id": ad_id,
                    "scope_id": scope_id,
                    "cpo": float(primary["value"]),
                    "ci": metric.get("cpo_text") or "",
                    "outcomes": metric.get("qualifying_outcomes"),
                    "spend": metric.get("spend_usd"),
                }
            )

    if not rows:
        return (
            "No ad/scope pair in the archive has a **settled, measured** cost per "
            "outcome at its request cutoff, so there is no defensible 'lowest' to "
            "report. The archive does contain projected rates, but those are "
            "derived from booking price rather than measured outcomes, so ranking "
            "on them would not be evidence-grounded.",
            {},
        )

    rows.sort(key=lambda r: r["cpo"])
    best = rows[0]

    lines = [
        f"**Lowest measured cost per outcome:** `{best['ad_variant_id']}` in "
        f"`{best['scope_id']}` for **{best['campaign_id']}** ({best['case_id']}) at "
        f"**{fmt_money(best['cpo'])} per outcome**.",
        "",
        f"- Outcomes: {fmt_number(best['outcomes'], 0)} · Spend: {fmt_money(best['spend'])}",
        f"- Uncertainty: {best['ci'] or 'not available'}",
        "",
        "**Top five measured placements across the whole archive:**",
        "",
        "| Rank | Case | Campaign | Ad | Scope | Measured CPO | 95% CI |",
        "|---:|---|---|---|---|---:|---|",
    ]
    for rank, row in enumerate(rows[:5], start=1):
        lines.append(
            f"| {rank} | `{row['case_id']}` | {row['campaign_id']} | "
            f"`{row['ad_variant_id']}` | `{row['scope_id']}` | "
            f"{fmt_money(row['cpo'])} | {row['ci'] or '—'} |"
        )
    lines.append("")
    lines.append(
        "Every figure above is a **measured** rate from outcome reports published on "
        "or before each request's own cutoff; nothing here is projected."
    )

    meta = {
        "case_id": best["case_id"],
        "campaign_id": best["campaign_id"],
        "ad_variant_id": best["ad_variant_id"],
        "source": "agent.metrics.all_metrics (measured cost_per_outcome)",
    }
    return "\n".join(lines), meta


def _answer_compare_question(
    archive,
    requests: list[dict[str, str]],
    question: str,
    case_ids: list[str],
) -> tuple[str, dict[str, Any]]:
    """Compare two cases side by side."""
    if len(case_ids) < 2:
        # No explicit pair: compare the two largest budgets so the answer is
        # still concrete and grounded.
        ordered = sorted(requests, key=lambda r: float(r["budget_usd"]), reverse=True)
        case_ids = [ordered[0]["case_id"], ordered[1]["case_id"]]

    left_id, right_id = case_ids[0], case_ids[1]
    left = _find_case(requests, left_id)
    right = _find_case(requests, right_id)
    if left is None or right is None:
        missing = left_id if left is None else right_id
        return (
            f"I could not find `{missing}` in the supplied requests file, so I "
            "cannot compare it.",
            {},
        )

    left_plan = build_plan(archive, left)
    right_plan = build_plan(archive, right)

    def describe(request, plan) -> dict[str, Any]:
        allocations = plan.get("allocations") or []
        allocated = sum(float(a["allocation_usd"]) for a in allocations)
        budget = float(request["budget_usd"])
        outcomes = sum(
            int(m.get("qualifying_outcomes") or 0)
            for m in (plan.get("metrics") or {}).values()
            if (m.get("primary") or {}).get("status") == "confirmed"
        )
        summary = summarize_plan(archive, request, plan)
        return {
            "allocated": allocated,
            "budget": budget,
            "util": 100 * allocated / budget if budget else 0.0,
            "placements": len(allocations),
            "outcomes": outcomes,
            "blended_measured": summary.get("blended_measured_cost_per_outcome"),
            "blended_projected": summary.get("blended_projected_cost_per_outcome"),
            "unallocated": plan.get("unallocated_budget_usd"),
            "objective": request["objective"],
        }

    left_info = describe(left, left_plan)
    right_info = describe(right, right_plan)

    lines = [
        f"**{left_id} · {left['campaign_id']}** vs **{right_id} · {right['campaign_id']}**",
        "",
        "| Measure | {} | {} |".format(left_id, right_id),
        "|---|---:|---:|",
        f"| Objective | {left_info['objective'].replace('_', ' ')} | {right_info['objective'].replace('_', ' ')} |",
        f"| Budget | {fmt_money(left_info['budget'])} | {fmt_money(right_info['budget'])} |",
        f"| Allocated | {fmt_money(left_info['allocated'])} | {fmt_money(right_info['allocated'])} |",
        f"| Unallocated | {fmt_money(left_info['unallocated'])} | {fmt_money(right_info['unallocated'])} |",
        f"| Utilisation | {left_info['util']:.1f}% | {right_info['util']:.1f}% |",
        f"| Placements | {left_info['placements']} | {right_info['placements']} |",
        f"| Confirmed outcomes | {fmt_number(left_info['outcomes'], 0)} | {fmt_number(right_info['outcomes'], 0)} |",
        f"| Blended measured CPO | {fmt_money(left_info['blended_measured'])} | {fmt_money(right_info['blended_measured'])} |",
        f"| Blended projected CPO | {fmt_money(left_info['blended_projected'])} | {fmt_money(right_info['blended_projected'])} |",
        "",
        "**Funded placements**",
        "",
    ]

    for request, plan, label in ((left, left_plan, left_id), (right, right_plan, right_id)):
        allocations = plan.get("allocations") or []
        if not allocations:
            lines.append(f"- **{label}**: no placement cleared the evidence bar.")
            continue
        pieces = []
        for allocation in allocations:
            metric = _metric_for(plan, allocation["scope"]["scope_id"], allocation["ad_variant_id"]) or {}
            primary = metric.get("primary") or {}
            pieces.append(
                f"`{allocation['ad_variant_id']}` in `{allocation['scope']['scope_id']}` "
                f"({fmt_money(allocation['allocation_usd'])}, "
                f"{primary.get('name')} = {fmt_number(primary.get('value'), 4)})"
            )
        lines.append(f"- **{label}**: " + "; ".join(pieces))

    lines.append("")
    lines.append(
        "Both plans come from the same deterministic planner on the same archive; "
        "the comparison is a like-for-like read of two different requests, and each "
        "number respects its own request's `as_of` cutoff."
    )

    meta = {
        "case_id": f"{left_id} vs {right_id}",
        "source": "agent.planner.plan / agent.what_if.summarize_plan",
    }
    return "\n".join(lines), meta


def _answer_what_if_question(
    archive,
    requests: list[dict[str, str]],
    question: str,
    case_id: str | None,
) -> tuple[str, dict[str, Any]]:
    """Answer a "what if I move money" question using the what-if engine."""
    if not case_id:
        case_id = "case_38" if any(r["case_id"] == "case_38" for r in requests) else requests[0]["case_id"]

    request = _find_case(requests, case_id)
    if request is None:
        return (
            f"I could not find `{case_id}` in the supplied requests file, so I "
            "cannot run the simulation.",
            {},
        )

    baseline = build_plan(archive, request)
    moves = parse_moves(question)

    if not moves:
        candidates = generate_counterfactuals(archive, request, baseline)
        if not candidates:
            return (
                f"**{case_id}** produced no feasible alternative reallocation at "
                "its cutoff, so there is nothing to simulate. (This request may "
                "be an indivisible block quote, where the planner's choice is a "
                "single all-or-nothing booking.)",
                {"case_id": case_id, "source": "agent.what_if.generate_counterfactuals"},
            )
        best = candidates[0]
        move = best.get("move") or {}
        description = (
            f"move {fmt_money(move.get('amount_usd'))} from "
            f"`{move.get('from_ad')}` to `{move.get('to_ad')}`"
        )
        comparison = best.get("comparison") or {}
        verdict = comparison.get("verdict", "inconclusive")
        reasons = comparison.get("reasons") or []
        lines = [
            f"I could not parse an explicit move out of that question, so I ran "
            f"the engine's own enumeration over **{case_id}** and report the "
            f"top-ranked alternative instead.",
            "",
            f"**Move:** {description}",
            f"**Verdict:** {verdict.upper()}",
            "",
        ]
        for reason in reasons:
            lines.append(f"- {reason}")
        lines.append("")
        lines.append(
            "**To ask about a specific move**, phrase it like the simulator does: "
            "`move $30 from ad_05 to ad_07`. Multiple moves can be chained with `and`."
        )
        meta = {
            "case_id": case_id,
            "source": "agent.what_if.generate_counterfactuals",
        }
        return "\n".join(lines), meta

    counterfactual, rejections = simulate_reallocation(archive, request, baseline, moves)
    if rejections:
        lines = [
            f"**{case_id}** — the requested move cannot be applied:",
            "",
        ]
        for rejection in rejections:
            lines.append(f"- **{rejection.move.describe()}**: {rejection.reason}")
        lines.append("")
        lines.append(
            "The baseline plan for this case is unchanged. Try a smaller amount or "
            "a placement that has spend capacity in the target scope."
        )
        meta = {"case_id": case_id, "source": "agent.what_if.simulate_reallocation"}
        return "\n".join(lines), meta

    comparison = compare_plans(archive, request, baseline, counterfactual, moves)
    base = comparison.baseline
    alt = comparison.counterfactual

    lines = [
        f"**{case_id} · {request['campaign_id']}** — simulating "
        + " and ".join(m.describe() for m in moves),
        "",
        f"**Verdict: {comparison.verdict.upper()}**",
        "",
    ]
    if comparison.reasons:
        lines.append("**Why:**")
        for reason in comparison.reasons:
            lines.append(f"- {reason}")
        lines.append("")
    if comparison.warnings:
        lines.append("**Warnings:**")
        for warning in comparison.warnings:
            lines.append(f"- {warning}")
        lines.append("")

    lines.append("| Measure | Baseline | Alternative | Delta |")
    lines.append("|---|---:|---:|---:|")
    for metric_name, label, decimals in [
        ("allocated_usd", "Allocated USD", 2),
        ("unallocated_usd", "Unallocated USD", 2),
        ("budget_utilization_pct", "Budget utilisation %", 2),
        ("placement_count", "Placements", 0),
        ("blended_measured_cost_per_outcome", "Blended measured CPO", 4),
        ("blended_projected_cost_per_outcome", "Blended projected CPO", 4),
        ("blended_projected_outcomes", "Blended projected outcomes", 0),
    ]:
        base_value = base.get(metric_name)
        alt_value = alt.get(metric_name)
        delta = None
        if isinstance(base_value, (int, float)) and isinstance(alt_value, (int, float)):
            delta = alt_value - base_value
        fmt = lambda v: "—" if v is None else f"{float(v):,.{decimals}f}"
        lines.append(
            f"| {label} | {fmt(base_value)} | {fmt(alt_value)} | "
            f"{'—' if delta is None else f'{delta:+,.{decimals}f}'} |"
        )

    if comparison.changes:
        lines.append("")
        lines.append("**Placement changes**")
        lines.append("")
        lines.append("| Ad | Scope | Baseline | Alternative | Measured CPO |")
        lines.append("|---|---|---:|---:|---:|")
        for change in comparison.changes:
            lines.append(
                f"| `{change.get('ad_variant_id')}` | `{change.get('scope_id')}` | "
                f"{fmt_money(change.get('baseline_allocation_usd'))} | "
                f"{fmt_money(change.get('counterfactual_allocation_usd'))} | "
                f"{fmt_money(change.get('measured_cost_per_outcome'))} |"
            )

    lines.append("")
    lines.append(
        "**Source:** `agent.what_if.simulate_reallocation` and "
        "`agent.what_if.compare_plans` — the same engine the What-if Simulator page uses."
    )
    meta = {
        "case_id": case_id,
        "verdict": comparison.verdict,
        "source": "agent.what_if.compare_plans",
    }
    return "\n".join(lines), meta


def _answer_worse_question(
    archive,
    requests: list[dict[str, str]],
    question: str,
    case_id: str | None,
) -> tuple[str, dict[str, Any]]:
    """Explain why an alternative was classified as WORSE."""
    if not case_id:
        case_id = "case_38" if any(r["case_id"] == "case_38" for r in requests) else requests[0]["case_id"]

    request = _find_case(requests, case_id)
    if request is None:
        return (
            f"I could not find `{case_id}` in the supplied requests file.",
            {},
        )

    baseline = build_plan(archive, request)
    candidates = generate_counterfactuals(archive, request, baseline)
    if not candidates:
        return (
            f"**{case_id}** has no feasible alternative reallocation at its cutoff, "
            "so no alternative can be classified as WORSE. This request is likely "
            "an indivisible block quote, where the planner's choice is a single "
            "all-or-nothing booking.",
            {"case_id": case_id, "source": "agent.what_if.generate_counterfactuals"},
        )

    worse = [c for c in candidates if (c.get("comparison") or {}).get("verdict") == "worse"]
    if not worse:
        best = candidates[0]
        comparison = best.get("comparison") or {}
        return (
            f"I enumerated every feasible alternative for **{case_id}** and **none "
            f"of them was classified as WORSE** — the top-ranked alternative is "
            f"`{(comparison.get('verdict') or 'inconclusive').upper()}`.",
            {"case_id": case_id, "source": "agent.what_if.generate_counterfactuals"},
        )

    worst = worse[0]
    comparison = worst.get("comparison") or {}
    move = worst.get("move") or {}
    base = comparison.get("baseline") or {}
    alt = comparison.get("counterfactual") or {}

    # `move` is the serialised form, so build the description from its fields
    # rather than expecting a pre-rendered "description" key.
    move_text = (
        f"move {fmt_money(move.get('amount_usd'))} from {move.get('from_ad')} "
        f"to {move.get('to_ad')}"
    )

    lines = [
        f"**{case_id} · {request['campaign_id']}** — the alternative classified as "
        f"WORSE is: **{move_text}**",
        "",
        f"**Move:** {fmt_money(move.get('amount_usd'))} from `{move.get('from_ad')}` "
        f"(`{move.get('from_scope_id')}`) to `{move.get('to_ad')}` "
        f"(`{move.get('to_scope_id')}`)",
        "",
        "**Why it is WORSE:**",
    ]
    for reason in comparison.get("reasons") or []:
        lines.append(f"- {reason}")
    if comparison.get("warnings"):
        lines.append("")
        lines.append("**Warnings:**")
        for warning in comparison["warnings"]:
            lines.append(f"- {warning}")

    lines.append("")
    lines.append("| Measure | Baseline | Alternative | Delta |")
    lines.append("|---|---:|---:|---:|")
    for metric_name, label, decimals in [
        ("allocated_usd", "Allocated USD", 2),
        ("unallocated_usd", "Unallocated USD", 2),
        ("budget_utilization_pct", "Budget utilisation %", 2),
        ("blended_measured_cost_per_outcome", "Blended measured CPO", 4),
        ("blended_projected_cost_per_outcome", "Blended projected CPO", 4),
        ("blended_projected_outcomes", "Blended projected outcomes", 0),
    ]:
        base_value = base.get(metric_name)
        alt_value = alt.get(metric_name)
        delta = None
        if isinstance(base_value, (int, float)) and isinstance(alt_value, (int, float)):
            delta = alt_value - base_value
        fmt = lambda v: "—" if v is None else f"{float(v):,.{decimals}f}"
        lines.append(
            f"| {label} | {fmt(base_value)} | {fmt(alt_value)} | "
            f"{'—' if delta is None else f'{delta:+,.{decimals}f}'} |"
        )

    # Name the measured rates that drove the verdict, if they are available.
    for change in comparison.get("changes") or []:
        lines.append(
            f"- `{change.get('ad_variant_id')}` in `{change.get('scope_id')}` measured "
            f"{fmt_money(change.get('measured_cost_per_outcome'))} per outcome on "
            f"{fmt_number(change.get('measured_outcomes'), 0)} confirmed outcomes."
        )

    lines.append("")
    lines.append(
        "The verdict comes from the measured efficiency of the two placements, not "
        "from the size of the move. The source is "
        "`agent.what_if.compare_plans`, the same function the What-if Simulator page uses."
    )

    meta = {
        "case_id": case_id,
        "verdict": "worse",
        "source": "agent.what_if.compare_plans",
    }
    return "\n".join(lines), meta


def _answer_statistics_question(
    archive,
    requests: list[dict[str, str]],
    question: str,
    case_id: str | None,
) -> tuple[str, dict[str, Any]]:
    """Explain the statistical confidence behind a comparison.

    The backend's `analyzed_comparisons` returns a comparison only when the
    request's question refers to a completed comparison.  Since the user is
    explicitly asking about the statistics, we construct a request variant that
    includes the necessary trigger words so the existing backend logic surfaces
    the relevant comparison — exactly as if the client had asked for it.
    """
    if not case_id:
        case_id = "case_38" if any(r["case_id"] == "case_38" for r in requests) else requests[0]["case_id"]

    request = _find_case(requests, case_id)
    if request is None:
        return (f"I could not find `{case_id}` in the supplied requests file.", {})

    scope_ids = {
        s["scope_id"]
        for s in archive.scopes.get(request["case_id"], [])
        if s.get("eligible") == 1
    }

    # The backend gates on the question containing "completed comparison", "A/B",
    # "control", "treatment", etc.  Augment the question so the existing gate
    # passes, then call the same function the Campaign Analysis page uses.
    analysis_request = dict(request)
    analysis_request["question"] = (
        (analysis_request.get("question") or "")
        + " Show the completed comparison results and their confidence intervals."
    )
    comparisons = analyzed_comparisons(archive, analysis_request, scope_ids)
    if not comparisons:
        # Last resort: try with the original request's question but with the
        # named comparison explicitly mentioned, if one exists.
        named = _named_comparison(analysis_request)
        if named:
            comparisons = analyzed_comparisons(archive, analysis_request, scope_ids)

    if not comparisons:
        return (
            f"**{case_id}** has no completed A/B comparison that is relevant to this "
            "request at its cutoff. The agent only reports a comparison when the "
            "request asks for one or when it is directly relevant, so there is no "
            "confidence interval to explain here.",
            {"case_id": case_id, "source": "agent.narrative.analyzed_comparisons"},
        )

    comparison = comparisons[0]
    stats = comparison.get("_statistics") or {}
    overall = stats.get("overall") or {}

    lines = [
        f"**{case_id} · {request['campaign_id']}** — comparison "
        f"`{comparison.get('comparison_id')}` (reported "
        f"`{comparison.get('_reported_on', '—')}`).",
        "",
        f"**Varied:** {', '.join(comparison.get('varied') or []) or '—'}  |  "
        f"**Held fixed:** {', '.join(comparison.get('held_fixed') or []) or '—'}",
        "",
    ]
    if not comparison.get("_isolated", True):
        lines.append(
            "> This comparison changed more than one element, so it reflects the "
            "full ad rather than an isolated cause — the confidence interval is "
            "about the ad, not about the single element."
        )
        lines.append("")

    arm_stats = stats.get("arm_stats") or []
    if arm_stats:
        lines.append("**Arm-level uncertainty**")
        lines.append("")
        lines.append("| Arm | Spend | Outcomes | Cost per outcome | 95% CI | MDE @80% power |")
        lines.append("|---|---:|---:|---:|---|---|")
        for arm in arm_stats:
            # ArmStats is a dataclass, use attribute access
            lines.append(
                f"| {getattr(arm, 'name', '—')} | {fmt_money(getattr(arm, 'spend_usd', None))} | "
                f"{fmt_number(getattr(arm, 'outcomes', None), 0)} | {fmt_money(getattr(arm, 'cpo_rate', None))} | "
                f"{getattr(arm, 'cpo_text', '') or '—'} | {getattr(arm, 'mde_text', '') or '—'} |"
            )
        lines.append("")

    for item in stats.get("comparisons") or []:
        prop = item.get("prop_test") or {}
        ci_diff = prop.get("ci_diff")
        pair = " vs ".join(item.get("arm_pair") or ["—", "—"])
        lines.append(f"**Hypothesis test — {pair}**")
        lines.append("")
        lines.append(f"- Outcome test status: **{prop.get('status', '—')}**")
        if prop.get("p_value") is not None:
            lines.append(f"- p-value: **{float(prop['p_value']):.4f}** (two-sided, α = 0.05)")
        if prop.get("z") is not None:
            lines.append(f"- z statistic: {float(prop['z']):.3f}")
        if ci_diff:
            lines.append(
                f"- 95% CI for the difference in outcome rate: "
                f"[{float(ci_diff[0]):.4f}, {float(ci_diff[1]):.4f}]"
            )
        secondary = item.get("secondary_test") or {}
        if secondary:
            lines.append(
                f"- Protected-metric test: {secondary.get('status', '—')}"
                + (
                    f" (p = {float(secondary['p_value']):.4f})"
                    if secondary.get("p_value") is not None
                    else ""
                )
            )
        lines.append("")

    verdict = overall.get("overall_verdict", "inconclusive")
    lines.append(f"**Overall statistical verdict: `{verdict}`**")
    if overall.get("has_insufficient_evidence"):
        lines.append("")
        lines.append(
            "> Some arms have small samples or pending outcome reports, so a "
            "statistical comparison is not feasible for them — the agent reports "
            "that plainly rather than implying significance."
        )
    if comparison.get("finding"):
        lines.append("")
        lines.append("**Finding as written by the agent**")
        lines.append("")
        lines.append(comparison["finding"])

    lines.append("")
    lines.append(
        "**Source:** `agent.statistics.analyze_comparison` (Wilson intervals for "
        "rates, Wilson–Hilferty for Poisson counts, two-proportion z-test) via "
        "`agent.narrative.analyzed_comparisons`."
    )

    meta = {
        "case_id": case_id,
        "comparison_id": comparison.get("comparison_id"),
        "verdict": verdict,
        "source": "agent.statistics.analyze_comparison",
    }
    return "\n".join(lines), meta


def _answer_budget_question(
    archive,
    requests: list[dict[str, str]],
    question: str,
    case_id: str | None,
) -> tuple[str, dict[str, Any]]:
    """Show how the allocation changes when the budget is scaled."""
    if not case_id:
        return (
            "To answer a budget-sensitivity question I need to know which case. "
            "Name a case (for example `case_36`) and I will show how the planner "
            "behaves at different budget levels.",
            {},
        )

    request = _find_case(requests, case_id)
    if request is None:
        return (f"I could not find `{case_id}` in the supplied requests file.", {})

    base_budget = float(request["budget_usd"])
    # Try ±50% and ±20% around the base budget.
    test_budgets = [
        base_budget * 0.5,
        base_budget * 0.8,
        base_budget,
        base_budget * 1.2,
        base_budget * 1.5,
    ]

    lines = [
        f"**{case_id} · {request['campaign_id']}** — objective: "
        f"{request['objective'].replace('_', ' ')} (base budget {fmt_money(base_budget)})",
        "",
        "| Budget | Allocated | Unallocated | Utilisation | Placements | Top ad/scope |",
        "|---:|---:|---:|---:|---:|---|",
    ]

    for b in test_budgets:
        test_request = dict(request)
        test_request["budget_usd"] = str(b)
        result = build_plan(archive, test_request)
        allocations = result.get("allocations") or []
        allocated = sum(float(a["allocation_usd"]) for a in allocations)
        util = 100 * allocated / b if b else 0.0
        unalloc = float(result.get("unallocated_budget_usd") or 0.0)
        top = ""
        if allocations:
            top_alloc = max(allocations, key=lambda a: float(a["allocation_usd"]))
            top = f"`{top_alloc['ad_variant_id']}` in `{top_alloc['scope']['scope_id']}` ({fmt_money(top_alloc['allocation_usd'])})"
        lines.append(
            f"| {fmt_money(b)} | {fmt_money(allocated)} | {fmt_money(unalloc)} | "
            f"{util:.1f}% | {len(allocations)} | {top} |"
        )

    lines.append("")
    lines.append(
        "The planner ranks placements by **measured efficiency** (lowest cost per "
        "outcome, highest net value per dollar, or most confirmed outcomes).  When "
        "the budget grows, it simply continues down that ranked list until the "
        "budget or spend capacity is exhausted.  When the budget shrinks, it keeps "
        "the top-ranked placements and drops the lowest-ranked ones first."
    )
    lines.append("")
    lines.append("**Source:** `agent.planner.plan` re-run in memory with a modified budget "
                 "(the archive and cutoff are unchanged).")

    meta = {
        "case_id": case_id,
        "campaign_id": request["campaign_id"],
        "source": "agent.planner.plan with scaled budget",
    }
    return "\n".join(lines), meta


def _answer_summary_question(
    archive,
    requests: list[dict[str, str]],
) -> tuple[str, dict[str, Any]]:
    """Summarise the most important findings across the whole archive."""
    if "portfolio" not in st.session_state:
        portfolio = []
        for request in requests:
            result = build_plan(archive, request)
            allocations = result.get("allocations") or []
            metrics = result.get("metrics") or {}
            outcomes = sum(
                int(m.get("qualifying_outcomes") or 0)
                for m in metrics.values()
                if (m.get("primary") or {}).get("status") == "confirmed"
            )
            portfolio.append(
                {
                    "case_id": request["case_id"],
                    "campaign_id": request["campaign_id"],
                    "objective": request["objective"],
                    "budget_usd": float(request["budget_usd"]),
                    "allocated_usd": sum(float(a["allocation_usd"]) for a in allocations),
                    "placements": len(allocations),
                    "confirmed_outcomes": outcomes,
                    "candidate_ads": len(metrics),
                    "fundable_ads": sum(1 for m in metrics.values() if is_fundable(m)),
                }
            )
        st.session_state["portfolio"] = portfolio

    portfolio = pd.DataFrame(st.session_state["portfolio"])
    total_budget = portfolio["budget_usd"].sum()
    total_allocated = portfolio["allocated_usd"].sum()
    total_outcomes = int(portfolio["confirmed_outcomes"].sum())
    total_candidates = int(portfolio["candidate_ads"].sum())
    total_fundable = int(portfolio["fundable_ads"].sum())
    total_placements = int(portfolio["placements"].sum())

    zero_spend = []
    for request in requests:
        result = build_plan(archive, request)
        for (scope_id, ad_id), metric in (result.get("metrics") or {}).items():
            if metric.get("spend_usd") and not metric.get("qualifying_outcomes"):
                zero_spend.append((request["case_id"], ad_id, scope_id, metric["spend_usd"]))

    lines = [
        f"**{len(portfolio)} scored requests · {portfolio['campaign_id'].nunique()} campaigns**",
        "",
        f"- Total budget: **{fmt_money(total_budget)}**",
        f"- Total allocated: **{fmt_money(total_allocated)}** "
        f"({100 * total_allocated / total_budget:.1f}% utilisation)",
        f"- Funded placements: **{total_placements:,}**",
        f"- Confirmed outcomes at cutoff: **{total_outcomes:,}**",
        "",
        "**Most important findings**",
        "",
        f"1. **Most money is not spent.** {fmt_money(total_budget - total_allocated)} of the "
        f"{fmt_money(total_budget)} budget stayed unallocated. AdRank refuses to force "
        "spending when the evidence bar is not met — an empty allocation is a valid "
        "decision, not a failure.",
        f"2. **The evidence gate is the binding constraint.** Of {total_candidates:,} "
        f"candidate ad/scope pairs, only {total_fundable:,} were fundable, and they "
        f"produced {total_placements:,} placements. The gates are: a settled primary "
        "outcome, a protected metric that clears its limit, spend capacity, and — for "
        "cost per outcome — a confidence interval that is not wider than 5× the point "
        "estimate.",
        f"3. **Spend with no return is visible and excluded.** "
        f"{len(zero_spend):,} ad/scope pair(s) had money spent and zero qualifying "
        "outcomes at the cutoff; the conservation-of-money rule keeps them unfunded.",
    ]

    # Which objective dominates, and the best measured CPO.
    best_cpo = None
    for request in requests:
        result = build_plan(archive, request)
        for (scope_id, ad_id), metric in (result.get("metrics") or {}).items():
            primary = metric.get("primary") or {}
            if primary.get("name") != "cost_per_outcome":
                continue
            if primary.get("status") != "confirmed" or not primary.get("value"):
                continue
            if not (metric.get("qualifying_outcomes") or 0):
                continue
            if best_cpo is None or float(primary["value"]) < best_cpo["cpo"]:
                best_cpo = {
                    "cpo": float(primary["value"]),
                    "ad": ad_id,
                    "scope": scope_id,
                    "case": request["case_id"],
                    "campaign": request["campaign_id"],
                    "ci": metric.get("cpo_text") or "",
                }
    if best_cpo:
        lines.append(
            f"4. **The best measured efficiency in the archive** is "
            f"`{best_cpo['ad']}` in `{best_cpo['scope']}` ({best_cpo['campaign']}, "
            f"{best_cpo['case']}) at {fmt_money(best_cpo['cpo'])} per outcome "
            f"— {best_cpo['ci'] or 'no CI available'}."
        )

    lines.append("")
    lines.append(
        "**Source:** `agent.planner.plan` run over every scored request in "
        "`marketing_requests.csv`, using each request's own `as_of` cutoff."
    )

    meta = {
        "case_id": f"{len(portfolio)} requests",
        "source": "agent.planner.plan across all scored requests",
    }
    return "\n".join(lines), meta


def _answer_creative_question(
    archive,
    requests: list[dict[str, str]],
    question: str,
    case_id: str | None,
) -> tuple[str, dict[str, Any]]:
    """Explain the creative recommendation for a case."""
    if not case_id:
        case_id = max(requests, key=lambda r: float(r["budget_usd"]))["case_id"]

    request = _find_case(requests, case_id)
    if request is None:
        return (f"I could not find `{case_id}` in the supplied requests file.", {})

    result = build_plan(archive, request)
    creative = narrative_creative(archive, request, result)
    if not creative:
        return (
            f"**{case_id}** does not ask for a creative recommendation, so the agent "
            "does not produce one. The agent only recommends creative work when the "
            "client asks to keep, edit, make, or test creative.",
            {"case_id": case_id, "source": "agent.narrative.creative_recommendations"},
        )

    rec = creative[0]
    lines = [
        f"**{case_id} · {request['campaign_id']}** — creative recommendation for "
        f"`{rec.get('ad_variant_id')}`",
        "",
        f"- **Element:** {rec.get('element')}",
        f"- **Reference:** {rec.get('reference')}",
        f"- **Proposed change:** {rec.get('proposed_change')}",
        "",
        "**Reason:**",
        "",
        rec.get("reason") or "",
        "",
    ]
    if rec.get("source_id"):
        lines.append(f"**Source:** `{rec['source_id']}`")
    lines.append("")
    lines.append(
        "The recommendation is grounded in the delivered copy, the comparison "
        "evidence, and measured performance — not on a general creative opinion."
    )
    meta = {
        "case_id": case_id,
        "ad_variant_id": rec.get("ad_variant_id"),
        "source": "agent.narrative.creative_recommendations",
    }
    return "\n".join(lines), meta


def _answer_generic_question(
    archive,
    requests: list[dict[str, str]],
    question: str,
    case_id: str | None,
    ad_ids: list[str],
) -> tuple[str, dict[str, Any]]:
    """Handle an ad-specific or otherwise generic question about a case."""
    if case_id:
        request = _find_case(requests, case_id)
        if request is not None:
            result = build_plan(archive, request)
            if ad_ids:
                lines = []
                found = False
                for (scope_id, ad_id), metric in sorted((result.get("metrics") or {}).items()):
                    if ad_id not in ad_ids:
                        continue
                    found = True
                    primary = metric.get("primary") or {}
                    secondary = metric.get("secondary") or {}
                    lines.append(
                        f"**`{ad_id}` in `{scope_id}`** ({case_id} · {request['campaign_id']})"
                    )
                    lines.append("")
                    lines.append(f"- Primary metric: {primary.get('name')} = "
                                 f"{fmt_number(primary.get('value'), 4)} ({primary.get('status')})")
                    lines.append(f"- Outcomes: {fmt_number(metric.get('qualifying_outcomes'), 0)} "
                                 f"· Spend: {fmt_money(metric.get('spend_usd'))}")
                    ci = _format_ci(metric)
                    if ci:
                        lines.append(f"- Uncertainty: {ci}")
                    lines.append(f"- Protected metric: {secondary.get('name')} = "
                                 f"{secondary.get('value')}% (limit {secondary.get('limit')}%) "
                                 f"— meets limit: {secondary.get('meets_limit')}")
                    lines.append(f"- Fundable: **{is_fundable(metric)}**"
                                 + (f" — {excluded_reason(metric)}" if not is_fundable(metric) else ""))
                    funded = [
                        a for a in (result.get("allocations") or [])
                        if a["ad_variant_id"] == ad_id and a["scope"]["scope_id"] == scope_id
                    ]
                    if funded:
                        lines.append(f"- Allocation: {fmt_money(funded[0]['allocation_usd'])}")
                    lines.append("")
                if found:
                    lines.append(
                        "**Source:** `agent.metrics.all_metrics` and `agent.planner.is_fundable`."
                    )
                    return "\n".join(lines), {
                        "case_id": case_id,
                        "ad_variant_id": ", ".join(ad_ids),
                        "source": "agent.metrics.all_metrics",
                    }
            return _answer_allocation_question(archive, requests, question, case_id)

    return (
        "I could not tie that question to a specific case, so I cannot ground an "
        "answer. Name a case (for example `case_36`) and I will explain the "
        "allocation, the evidence behind it, and what was rejected.",
        {},
    )


def _answer_generic_question(
    archive,
    requests: list[dict[str, str]],
    question: str,
    case_id: str | None,
    ad_ids: list[str],
) -> tuple[str, dict[str, Any]]:
    """Handle an ad-specific or otherwise generic question about a case."""
    # If an ad_id is mentioned but no case, search for the ad in all requests
    # and answer using the first request where it appears as a candidate.
    if ad_ids and not case_id:
        for request in requests:
            result = build_plan(archive, request)
            found_any = False
            lines = []
            for (scope_id, ad_id), metric in sorted((result.get("metrics") or {}).items()):
                if ad_id not in ad_ids:
                    continue
                found_any = True
                primary = metric.get("primary") or {}
                secondary = metric.get("secondary") or {}
                lines.append(
                    f"**`{ad_id}` in `{scope_id}`** ({request['case_id']} · {request['campaign_id']})"
                )
                lines.append("")
                lines.append(f"- Primary metric: {primary.get('name')} = "
                             f"{fmt_number(primary.get('value'), 4)} ({primary.get('status')})")
                lines.append(f"- Outcomes: {fmt_number(metric.get('qualifying_outcomes'), 0)} "
                             f"· Spend: {fmt_money(metric.get('spend_usd'))}")
                ci = _format_ci(metric)
                if ci:
                    lines.append(f"- Uncertainty: {ci}")
                lines.append(f"- Protected metric: {secondary.get('name')} = "
                             f"{secondary.get('value')}% (limit {secondary.get('limit')}%) "
                             f"— meets limit: {secondary.get('meets_limit')}")
                lines.append(f"- Fundable: **{is_fundable(metric)}**"
                             + (f" — {excluded_reason(metric)}" if not is_fundable(metric) else ""))
                funded = [
                    a for a in (result.get("allocations") or [])
                    if a["ad_variant_id"] == ad_id and a["scope"]["scope_id"] == scope_id
                ]
                if funded:
                    lines.append(f"- Allocation: {fmt_money(funded[0]['allocation_usd'])}")
                lines.append("")
            if found_any:
                lines.append(
                    "**Source:** `agent.metrics.all_metrics` and `agent.planner.is_fundable`."
                )
                return "\n".join(lines), {
                    "ad_variant_id": ", ".join(ad_ids),
                    "source": "agent.metrics.all_metrics (found across requests)",
                }

    if case_id:
        request = _find_case(requests, case_id)
        if request is not None:
            result = build_plan(archive, request)
            if ad_ids:
                lines = []
                found = False
                for (scope_id, ad_id), metric in sorted((result.get("metrics") or {}).items()):
                    if ad_id not in ad_ids:
                        continue
                    found = True
                    primary = metric.get("primary") or {}
                    secondary = metric.get("secondary") or {}
                    lines.append(
                        f"**`{ad_id}` in `{scope_id}`** ({case_id} · {request['campaign_id']})"
                    )
                    lines.append("")
                    lines.append(f"- Primary metric: {primary.get('name')} = "
                                 f"{fmt_number(primary.get('value'), 4)} ({primary.get('status')})")
                    lines.append(f"- Outcomes: {fmt_number(metric.get('qualifying_outcomes'), 0)} "
                                 f"· Spend: {fmt_money(metric.get('spend_usd'))}")
                    ci = _format_ci(metric)
                    if ci:
                        lines.append(f"- Uncertainty: {ci}")
                    lines.append(f"- Protected metric: {secondary.get('name')} = "
                                 f"{secondary.get('value')}% (limit {secondary.get('limit')}%) "
                                 f"— meets limit: {secondary.get('meets_limit')}")
                    lines.append(f"- Fundable: **{is_fundable(metric)}**"
                                 + (f" — {excluded_reason(metric)}" if not is_fundable(metric) else ""))
                    funded = [
                        a for a in (result.get("allocations") or [])
                        if a["ad_variant_id"] == ad_id and a["scope"]["scope_id"] == scope_id
                    ]
                    if funded:
                        lines.append(f"- Allocation: {fmt_money(funded[0]['allocation_usd'])}")
                    lines.append("")
                if found:
                    lines.append(
                        "**Source:** `agent.metrics.all_metrics` and `agent.planner.is_fundable`."
                    )
                    return "\n".join(lines), {
                        "case_id": case_id,
                        "ad_variant_id": ", ".join(ad_ids),
                        "source": "agent.metrics.all_metrics",
                    }
                # ad_ids mentioned but none found in this case — be explicit.
                lines = [
                    f"None of the requested ad variants ({', '.join(ad_ids)}) appear as "
                    f"candidates for **{case_id} · {request['campaign_id']}**. "
                    f"The available candidates are:"
                ]
                for (scope_id, ad_id), metric in sorted((result.get("metrics") or {}).items()):
                    primary = metric.get("primary") or {}
                    lines.append(
                        f"- `{ad_id}` in `{scope_id}` — {primary.get('name')} = "
                        f"{fmt_number(primary.get('value'), 4)} ({primary.get('status')})"
                    )
                lines.append("")
                lines.append(
                    "If you meant a different case, specify it (for example `case_50` for `ad_05`)."
                )
                return "\n".join(lines), {"case_id": case_id, "ad_variant_id": ", ".join(ad_ids)}

            return _answer_allocation_question(archive, requests, question, case_id)

    return (
        "I could not tie that question to a specific case or ad, so I cannot ground an "
        "answer. Name a case (for example `case_36`) or an ad variant (for example `ad_05`) "
        "and I will explain the allocation, the evidence behind it, and what was rejected.",
        {},
    )


def answer_question(
    archive,
    requests: list[dict[str, str]],
    question: str,
) -> tuple[str, dict[str, Any]]:
    """Route a natural-language question to the right backend computation.

    This is a deterministic intent router, not a language model.  Each branch
    calls the same backend functions the CLI and the other pages use, so every
    number in an answer comes from the archive or from a backend calculation —
    nothing is generated.
    """
    q = question.strip()
    lowered = q.lower()

    case_ids = _case_ids_in(lowered)
    case_id = case_ids[0] if case_ids else None
    ad_ids = [f"ad_{n}" for n in _ad_ids_in(lowered)]

    wants_budget = bool(re.search(r"\bchange.*budget\b|\bbudget.*change\b|\bincrease.*budget\b|\bdecrease.*budget\b|\bscale.*budget\b|\bdifferent budget\b", lowered))
    wants_move = bool(re.search(r"\bwhat (?:if|happens)\b|\bmove\b|\bshift\b|\breallocat", lowered))
    wants_worse = bool(re.search(r"\bworse\b|\bclassified as\b|\bverdict\b", lowered))
    wants_stats = bool(re.search(
        r"\bstatistic|\bconfidence\b|\bsignifican|\bp-?value\b|\bconfidence interval\b|\bci\b",
        lowered,
    ))
    wants_lowest = bool(re.search(
        r"\blowest\b|\bcheapest\b|\bbest\b|\bhighest\b|\bmost\b", lowered,
    ))
    wants_compare = bool(re.search(r"\bcompare\b|\bversus\b|\bvs\.?\b|\bdifference between\b", lowered))
    wants_summary = bool(re.search(
        r"\bsummar|\bmost important\b|\bkey findings\b|\boverview\b|\bhighlights\b", lowered,
    ))
    wants_allocation = bool(re.search(
        r"\ballocat|\bwhy did\b|\bwhy does\b|\bwhy was\b|\bwhy is\b|\bchosen\b|\bselect", lowered,
    ))
    # Creative keywords without the loose \bad\b — require specific creative terms.
    wants_creative = bool(re.search(
        r"\bcreative\b|\bcopy\b|\bimage\b|\bvideo\b|\bopening\b|\bheadline\b|\bcta\b"
        r"|\bcall to action\b|\bmessage\b|\bwording\b|\bangle\b|\bframing\b", lowered),
    )

    # Order matters: the most specific question wins.
    if wants_worse and ("what-if" in lowered or "alternative" in lowered or wants_move or "worse" in lowered):
        if "worse" in lowered or "classified" in lowered:
            return _answer_worse_question(archive, requests, question, case_id)

    if wants_summary:
        return _answer_summary_question(archive, requests)

    if wants_stats and not wants_summary:
        return _answer_statistics_question(archive, requests, question, case_id)

    if wants_budget:
        return _answer_budget_question(archive, requests, question, case_id)

    if wants_move and not wants_compare:
        return _answer_what_if_question(archive, requests, question, case_id)

    if wants_compare:
        return _answer_compare_question(archive, requests, question, case_ids)

    if wants_lowest and ("cost per outcome" in lowered or "cpo" in lowered or "cheapest" in lowered):
        return _answer_lowest_cpo_question(archive, requests, question)

    # An ad-specific question: focus on that ad (with or without a case).
    if ad_ids:
        return _answer_generic_question(archive, requests, question, case_id, ad_ids)

    if wants_allocation:
        return _answer_allocation_question(archive, requests, question, case_id)

    if wants_creative and case_id and not ad_ids:
        return _answer_creative_question(archive, requests, question, case_id)

    if wants_lowest:
        return _answer_lowest_cpo_question(archive, requests, question)

    return _answer_generic_question(archive, requests, question, case_id, ad_ids)


def page_ask(archive, requests: list[dict[str, str]]) -> None:
    """Conversational Q&A page over the deterministic backend."""
    st.markdown(
        """
        <div class="hero">
          <h1>Ask AdRank</h1>
          <p>Ask about allocations, evidence, statistics, and what-if scenarios.
             Every answer is computed from the campaign archive — nothing is invented.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if "ask_history" not in st.session_state:
        st.session_state["ask_history"] = []

    # Controls row: clear chat + suggested questions.
    head_left, head_right = st.columns([1, 3])
    with head_left:
        if st.button("🗑️ Clear chat", key="ask_clear"):
            st.session_state["ask_history"] = []
            st.rerun()
    with head_right:
        st.caption(
            "Answers are produced by the deterministic rule engine — the same "
            "planner, statistics, and what-if code the CLI uses. 0 API calls, "
            "0 tokens, $0 cost."
        )

    st.markdown("")

    # Suggested questions, shown only while the conversation is empty.
    if not st.session_state["ask_history"]:
        st.markdown('<div class="section-title">Try one of these</div>', unsafe_allow_html=True)
        suggestion_texts = SUGGESTED_QUESTIONS
        for start in range(0, len(suggestion_texts), 2):
            pair = suggestion_texts[start:start + 2]
            cols = st.columns(len(pair))
            for col, text in zip(cols, pair):
                with col:
                    if st.button(text, key=f"ask_sugg_{start}_{text[:18]}", use_container_width=True):
                        st.session_state["ask_pending"] = text
                        st.rerun()

    # Render the conversation.
    for entry in st.session_state["ask_history"]:
        with st.chat_message(entry["role"], avatar="🎯" if entry["role"] == "assistant" else "🧑"):
            st.markdown(entry["content"])
            meta = entry.get("meta") or {}
            if meta:
                chips = []
                for label, key in [
                    ("Case", "case_id"),
                    ("Campaign", "campaign_id"),
                    ("Ad", "ad_variant_id"),
                    ("Comparison", "comparison_id"),
                ]:
                    if meta.get(key):
                        chips.append(f"**{label}:** `{meta[key]}`")
                if meta.get("verdict"):
                    chips.append(f"**Verdict:** `{meta['verdict']}`")
                if meta.get("source"):
                    chips.append(f"**Source:** `{meta['source']}`")
                if chips:
                    st.markdown(
                        "<div style='font-size:0.78rem; color:#64748B;'>"
                        + " · ".join(chips)
                        + "</div>",
                        unsafe_allow_html=True,
                    )

    pending = st.session_state.pop("ask_pending", None)
    typed = st.chat_input("Ask about allocations, evidence, statistics, or what-if scenarios…")

    question = pending or typed
    if not question:
        st.markdown("")
        st.markdown('<div class="section-title">What you can ask</div>', unsafe_allow_html=True)
        st.markdown(
            """
            - **Allocations** — "Explain the allocation for case_36."
            - **Ad detail** — "Why did AdRank choose ad_05 in case_36?"
            - **Ranking** — "Which campaign has the lowest cost per outcome?"
            - **Comparison** — "Compare case_36 and case_38."
            - **What-if** — "What happens if I move $30 from ad_05 to ad_07 in case_38?"
            - **Verdicts** — "Why was a what-if alternative classified as WORSE?"
            - **Statistics** — "Explain the statistical confidence of the comparison in case_38."
            - **Summary** — "Summarize the most important findings in this dataset."
            """
        )
        return

    st.session_state["ask_history"].append({"role": "user", "content": question})

    with st.chat_message("user", avatar="🧑"):
        st.markdown(question)

    with st.chat_message("assistant", avatar="🎯"):
        with st.spinner("Computing from the campaign archive…"):
            try:
                answer, meta = answer_question(archive, requests, question)
            except Exception as exc:  # pragma: no cover - defensive
                answer = (
                    "The backend raised an error while answering that question "
                    f"(`{exc}`). I have not produced an answer, because I will not "
                    "guess at one."
                )
                meta = {}
        st.markdown(answer)
        if meta:
            chips = []
            for label, key in [
                ("Case", "case_id"),
                ("Campaign", "campaign_id"),
                ("Ad", "ad_variant_id"),
                ("Comparison", "comparison_id"),
            ]:
                if meta.get(key):
                    chips.append(f"**{label}:** `{meta[key]}`")
            if meta.get("verdict"):
                chips.append(f"**Verdict:** `{meta['verdict']}`")
            if meta.get("source"):
                chips.append(f"**Source:** `{meta['source']}`")
            if chips:
                st.markdown(
                    "<div style='font-size:0.78rem; color:#64748B;'>"
                    + " · ".join(chips)
                    + "</div>",
                    unsafe_allow_html=True,
                )

    st.session_state["ask_history"].append(
        {"role": "assistant", "content": answer, "meta": meta}
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    page = sidebar()

    if not os.path.isdir(DATASET_DIR):
        st.error(
            f"Dataset directory not found: `{DATASET_DIR}`.\n\n"
            "Point the `ADRANK_DATASET` environment variable at the supplied "
            "campaign archive, or restore `dataset/` next to this file."
        )
        st.stop()

    try:
        archive = get_archive(DATASET_DIR)
        requests = get_requests(DATASET_DIR)
    except Exception as exc:
        st.error(f"Could not load the campaign archive: {exc}")
        st.stop()

    # Gemini availability: read the key from Streamlit secrets, never display it.
    gemini_ok = False
    try:
        gemini_ok = bool(st.secrets.get("GEMINI_API_KEY")) or bool(os.environ.get("GEMINI_API_KEY"))
    except Exception:
        gemini_ok = bool(os.environ.get("GEMINI_API_KEY"))
    st.session_state["gemini_available"] = gemini_ok

    if page == "Dashboard":
        page_dashboard(archive, requests)
    elif page == "Campaign Analysis":
        page_analysis(archive, requests, get_known_ids(DATASET_DIR))
    elif page == "What-if Simulator":
        page_what_if(archive, requests)
    elif page == "Statistical Intelligence":
        page_statistics(archive, requests)
    elif page == "Creative Intelligence":
        page_creative(archive, requests)
    else:
        page_ask(archive, requests)

    st.markdown(
        '<div class="footer-note">AdRank Agent · deterministic rule engine · '
        "0 API calls · 0 tokens · $0 cost</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
