# Token usage and cost analysis

## Run

- Requests scored: **500**
- Wall time: **0.5s** (1.0 ms per request)
- Execution model: deterministic rule engine in `code/agent/` (Python standard library only)

## Models and tokens

| Provider | Model | Calls | Input tokens | Output tokens | Estimated cost |
| --- | --- | ---: | ---: | ---: | ---: |
| none | deterministic agent | 0 | 0 | 0 | $0.00 |

Total tokens: **0**. Average per request: **0**. Estimated total cost: **$0.00**;
estimated cost per request: **$0.00**.

The planner does not call a hosted model. Evidence retrieval, metric reconstruction, ranking,
evaluation, and narration are all local functions over the supplied SQLite/CSV/JSON archive,
so the submitted `output.csv` is exactly reproducible and no API keys or credentials are used.
