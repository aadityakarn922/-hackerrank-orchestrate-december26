# HackerRank Orchestrate - December 2026

## Are the Campaigns Working?

Build an agent that tells a marketing agency where to spend its clients' remaining campaign budgets.

Across 30 client campaigns, decide which ads to fund, where to run them, and how much to spend. Use each client's goal, the metric they need to protect, and the evidence available at the decision date.

Inspect the copy, image, or video when it could change your recommendation. Use completed A/B comparisons to explain what the evidence supports, or propose a future test when the client needs more evidence.

Read [`problem_statement.md`](./problem_statement.md) for the complete challenge contract.

---

## Architecture

This submission implements a **deterministic rule engine** with an optional **evidence-grounded creative intelligence** layer.

```
┌─────────────────────────────────────────────────────────────────┐
│                      code/main.py                               │
│  Entry point: loads archive, iterates requests, writes output  │
└─────────────────────────┬───────────────────────────────────────┘
                          │
        ┌─────────────────┼─────────────────┐
        ▼                 ▼                 ▼
┌───────────────┐ ┌───────────────┐ ┌───────────────┐
│  planner.py   │ │  narrative.py │ │  creative.py  │
│  (optimizer)  │ │  (analyst)    │ │  (vision)     │
└───────┬───────┘ └───────┬───────┘ └───────┬───────┘
        │                 │                 │
        └─────────────────┼─────────────────┘
                          ▼
                ┌───────────────────┐
                │  evaluator.py     │
                │  (8 validation    │
                │   checks)         │
                └───────────────────┘
```

### Core modules (`code/agent/`)

| Module | Responsibility |
|--------|----------------|
| `data.py` | Loads 8 SQLite tables + CSV briefs/requests into an in-memory `Archive` |
| `metrics.py` | Reconstructs spend, outcomes, secondary metrics at `as_of`; tracks `pending` vs `confirmed` |
| `planner.py` | Budget optimizer — ranks by objective, enforces caps/eligibility/limits, hard fundability rules |
| `narrative.py` | A/B analysis, rationale, evidence refs, proposed tests, creative recommendations (deterministic) |
| `creative.py` | Evidence-grounded creative intelligence — visual obs + performance + causal A/B evidence |
| `vision.py` | Media descriptions (filename heuristic + optional Gemini vision) |
| `parse.py` | Question parsing (regex fallback + optional Gemini structured extraction) |
| `gemini_client.py` | Quota-safe client: circuit breaker, prompt/media caches, zero-API fallback |
| `what_if.py` | **Budget what-if simulator** — explicit reallocations, auto-generated counterfactuals, measured-vs-hypothetical comparison |
| `evaluator.py` | 8 checks: budget reconciliation, eligibility, caps, citations, rationale consistency, causal claims, comparison arms, test costs, funded ad evidence |

### Budget what-if simulator (`what_if.py`)

A counterfactual decision engine that answers: *if the client moved money between placements, would the plan get better or worse, and why?*

- **Explicit moves**: `move $30 from ad_05 to ad_07` — validated against eligibility, scope caps, signed limits, shared caps, and indivisibility rules
- **Auto mode**: enumerates feasible alternatives the planner did not choose and ranks them
- **Honest metrics**: every figure is a *measured* rate from the archive at `as_of`; hypothetical estimates are explicitly labelled and never presented as guaranteed
- **Baseline preservation**: the original plan is deep-copied before any simulation; rejected moves leave it untouched

### Deterministic mode (default)
- **0 external dependencies** — pure Python standard library
- **0 API calls** — reproducible, no credentials needed
- **500/500 PASS** on evaluator

### Enhanced mode (`--enhanced`)
- Enables Gemini vision for media description and creative reasoning
- Requires `GEMINI_API_KEY` environment variable
- Graceful fallback: if quota exhausted or key missing, reverts to deterministic path
- Caches media descriptions on disk and prompts in memory

---

## Installation

```bash
# Clone
git clone https://github.com/interviewstreet/hackerrank-orchestrate-december26.git
cd hackerrank-orchestrate-december26

# Deterministic mode: no dependencies needed (Python 3.10+)
python3 code/main.py

# Enhanced mode: install google-genai and set API key
pip install -r requirements.txt
export GEMINI_API_KEY="your-key-here"
python3 code/main.py --enhanced
```

### GEMINI_API_KEY Configuration

The enhanced mode uses Google's Gemini API via the `google-genai` SDK.

```bash
# Option 1: Export in shell
export GEMINI_API_KEY="your-key-here"

# Option 2: Use a .env file (add to .gitignore!)
echo "GEMINI_API_KEY=your-key-here" > .env
# Then source it or use python-dotenv

# Option 3: GOOGLE_API_KEY also works (fallback)
export GOOGLE_API_KEY="your-key-here"
```

**Model**: `gemini-3.8-flash` (default in `gemini_client.py`)

---

## Commands

### Normal mode (deterministic, 0 API calls)

```bash
# Full 500-case run → writes output.csv at repo root
python3 code/main.py

# Verify 37 worked samples against dataset/sample_output.csv
python3 code/main.py --sample-check
```

### Budget what-if simulator

```bash
# Explicit move on one case (requires --case-id or --limit=1)
python3 code/main.py --what-if "move \$30 from ad_05 to ad_07" --case-id case_38

# Generate alternatives the planner did not choose
python3 code/main.py --what-if auto --case-id case_38
```

### Enhanced mode (Gemini vision + creative intelligence)

```bash
# Full run with vision (requires GEMINI_API_KEY)
python3 code/main.py --enhanced

# Sample check with vision
python3 code/main.py --enhanced --sample-check
```

### Testing & Evaluation

```bash
# Full audit: all 500 cases through planner + evaluator (no output.csv written)
PYTHONPATH=code python3 -m traces.audit_test
# → cases: 500   PASS: 500   FAIL: 0

# Edge-case test suite: 49 assertions across 5 audit areas
PYTHONPATH=code python3 -m traces.edge_case_test
# → RESULT: 49 passed, 0 failed

# Enhanced mode spot check (5 representative cases, requires GEMINI_API_KEY)
PYTHONPATH=code python3 -m traces.grounded_test
```

---

## Dataset

The supplied performance figures are synthetic. Each request is a separate client decision from the campaign archive. Use `case_id` to find the evidence for that request and `campaign_id` to find the shared brief.

| File or folder | Contents |
| --- | --- |
| `dataset/marketing_requests.csv` | 500 scored requests with decision dates, budgets, and metric rules |
| `dataset/sample_marketing_requests.csv` | 37 sample requests |
| `dataset/sample_output.csv` | 37 worked plans matched to the sample requests by `case_id` |
| `dataset/campaign_briefs/` | Goals, target audiences, success criteria, budgets, and deadlines for 30 campaigns |
| `dataset/ads.sqlite` | Client and competitor ad copy, call-to-action labels, and media paths |
| `dataset/media/` | Creative assets referenced in the ad catalog |
| `dataset/case_scopes.sqlite` | Markets, audiences, placements, eligibility, and scope caps |
| `dataset/delivery_report.sqlite` | Ads that ran, delivery dates, impressions, engagement, and spend |
| `dataset/outcome_reports.sqlite` | Funnel counts and qualifying outcomes by reporting date |
| `dataset/secondary_reports.sqlite` | Secondary metric counts, denominators, and observation windows |
| `dataset/ad_limits.sqlite` | Ad-specific spending and fulfillment limits |
| `dataset/ab_tests.sqlite` | Completed A/B comparisons and the deliveries assigned to each arm |
| `dataset/video_segment_metrics.sqlite` | Playback and CTA engagement by timestamp range for selected videos |
| `dataset/output.csv` | Blank submission template |

See the [problem statement](problem_statement.md#input) for how to use the request fields and reporting cutoff.

---

## Output

Write `output.csv` with these columns in this exact order.

```text
case_id,allocations_json,unallocated_budget_usd,decision_metrics_json,creative_recommendations_json,comparisons_json,evidence_refs_json,rationale
```

Include exactly 500 data rows, one per scored `case_id`. Each plan gives the recommended ad variants, scopes, and amounts, plus the unallocated budget, supporting metrics and citations, and a brief rationale. Include a creative recommendation or A/B comparison where the request calls for one.

Each `_json` column holds a JSON array of objects. Use `[]` for an empty array, `null` for a pending or undefined value, and `0` for a measured zero. Use the [JSON field guide](./dataset/output_json.md) as references.

---

## Evaluation

Scoring considers whether each plan uses eligible ads and placements, reconciles to the request budget, and supports the client's objective and secondary limit. It also considers whether the metrics, creative recommendations, comparison findings or test proposals, citations, and rationale follow from the evidence available by `as_of`.

Build and run an evaluator on your agent's full scored run. Check how the agent retrieved evidence, reasoned about the available results, and reached its final decision.

**Results (deterministic mode):**

| Metric | Value |
|--------|-------|
| Scored cases | 500 |
| Verdicts | 500 PASS / 0 FAIL |
| Wall time | ~0.5s (0.9 ms/request) |
| API calls | 0 |
| Tokens | 0 |
| Estimated cost | $0.00 |

**Evaluation reports (generated in `code/evaluation/`):**

- `evaluation/evaluation.md` — Per-case verdicts with evidence summary
- `evaluation/usage_report.md` — Token usage and cost analysis

---

## Packaging and Submission

| Item | Description |
| --- | --- |
| `code.zip` | Runnable agent, evaluator, and tools, plus prompts, dependencies, configuration templates, a solution README, scored agent traces, and both evaluation reports |
| `output.csv` | Generated campaign plans for the 500 scored requests |
| `chat_transcript.zip` | Development log and exported coding-agent session traces |

### Create `code.zip`

**macOS and Linux**

```bash
(cd code && zip -r ../code.zip . -x '__pycache__/*' '*/__pycache__/*' '.venv/*' '*/.venv/*' 'node_modules/*' '*/node_modules/*')
```

**Windows PowerShell**

```powershell
Compress-Archive -Path .\code\* -DestinationPath .\code.zip
```

The reports land at `evaluation/evaluation.md` and `evaluation/usage_report.md` inside the ZIP.

### Submit with Orchestrate MCP

1. Open the [December challenge](https://www.hackerrank.com/contests/hackerrank-orchestrate-december26/challenges/are-the-campaigns-working), click **Setup MCP**, and follow the instructions for your coding assistant. If prompted, sign in with the HackerRank account you registered with and authorize the connection.
2. Open this repository in your assistant. When your solution is ready, ask **\"Help me prepare my December Orchestrate submission.\"** Your assistant can check the live requirements and help prepare `code.zip`, `output.csv`, and `chat_transcript.zip` using [SUBMISSION.md](SUBMISSION.md).
3. Review the files, then ask **\"Upload my prepared files and ask me before final submission.\"** Check the file list and any warnings before confirming. After final submission, complete the AI interview before its deadline.

You can also upload directly on the challenge page. See [Step 3 · Submit your work](https://help.hackerrank.com/articles/3728112689-hackerrank-orchestrate?lang=en#step-3-submit-your-work) for both options.

---

## Development Transcript

Keep an append-only `log.txt` beside `AGENTS.md`. Each turn should include `User Prompt`, `Agent Response Summary`, `Actions`, and `Context`. Mark any summaries, omissions, and redactions. Follow the [development transcript format](./AGENTS.md#development-transcript).

Export the coding-agent sessions you used to build the solution into `agent-trace.zip`. Put it alongside `log.txt` at the root of `chat_transcript.zip`. Follow the [trace export instructions](./agent_trace_instructions.md).

```text
chat_transcript.zip
├── log.txt
└── agent-trace.zip
```

---

## Key Implementation Decisions

### Budget Optimization
- **Three objectives**: `cost_per_outcome` (minimize), `max_confirmed_outcomes` (maximize), `net_value` (maximize)
- **Hard fundability**: every funded ad must have settled, positive primary metric (zero outcomes → excluded)
- **Caps respected**: scope `max_spend_usd`, ad limits, shared caps, secondary metric limits
- **Never force spending**: unallocated budget allowed when no eligible placement clears evidence bar

### A/B Testing
- Only *reported-by-cutoff* comparisons analyzed
- Multi-variable comparisons (e.g., "both cup composition and featured flavor") → **not isolated**
- Pending arms labelled `pending`, never `confirmed`
- Creative layer agrees with narrative layer on isolation status

### Incomplete Data
- **Zero** (measured 0 outcomes) ≠ **Missing** (no report) ≠ **Pending** (report not yet published)
- `as_of` cutoff strictly enforced — 0 violations across 500 cases
- Rationale flags funded ads with open reports ("still expected")

### Creative Intelligence
- Visual observations from media (filename heuristic or Gemini vision)
- Performance evidence from reconstructed metrics
- Causal attribution only when A/B comparison is **isolated** (single visual change)
- Unsupported causal claims rejected by evaluator

### Gemini Safety
- Circuit breaker on `RESOURCE_EXHAUSTED` — short-circuits all subsequent calls
- In-memory prompt cache + on-disk media cache
- Cache consulted **before** API key check (serves cached responses without key)
- Zero API calls in deterministic mode; graceful fallback in enhanced mode

---

## License

This project is a submission for the HackerRank Orchestrate December 2026 challenge.


Building **AdRank Agent** was a valuable hands-on experience in applying AI, data analysis, statistical reasoning, and software engineering to a real-world marketing decision problem.

Throughout the HackerRank Orchestrate challenge, I developed a system that goes beyond simple campaign ranking by combining performance analysis, budget allocation, statistical intelligence, what-if simulations, creative insights, and explainable recommendations.

I also extended the project with an interactive Streamlit dashboard and Ask AdRank, making the system easier to explore and understand.

This journey strengthened my understanding of designing modular systems, making evidence-based decisions, handling uncertainty, testing edge cases, and turning technical ideas into practical applications.

**The challenge is complete, but the learning continues.**
