# AdRank Agent — Streamlit Community Cloud Deployment

This guide explains how to deploy the AdRank Agent dashboard to [Streamlit Community Cloud](https://share.streamlit.io/).

## Prerequisites

- A GitHub account
- The AdRank Agent repository pushed to GitHub
- The original HackerRank dataset (SQLite + CSV files)

## 1. Push the Repository to GitHub

```bash
cd hackerrank-orchestrate-december26
git init
git add .
git commit -m "feat: AdRank Agent with Streamlit frontend"
git branch -M main
git remote add origin https://github.com/<your-username>/hackerrank-orchestrate-december26.git
git push -u origin main
```

**Do not commit:**
- `output.csv` (submission artifact)
- `code.zip` (submission artifact)
- `chat_transcript.zip` (submission artifact)
- `dataset/` (large binary files)
- `.streamlit/secrets.toml` (real secrets)

The `.gitignore` already excludes these.

## 2. Host the Dataset

Streamlit Cloud does **not** include the HackerRank dataset. You have two options:

### Option A: GitHub Release (recommended for demos)
1. Create a GitHub Release in your repo
2. Upload `dataset.tar.gz` (the entire `dataset/` folder compressed) as a release asset
3. In the app, use the `ADRANK_DATASET` environment variable or modify `streamlit_app.py` to download and extract it on first run.

### Option B: Cloud Storage (S3, GCS, Azure Blob)
1. Upload the dataset to a public/private bucket
2. Add a download script that runs at startup (or use `st.cache_resource` with a download function)

### Option C: Local development only
For the interview demo, run locally where the dataset is present:
```bash
streamlit run streamlit_app.py
```

## 3. Deploy on Streamlit Community Cloud

1. Go to https://share.streamlit.io/
2. Click **New app**
3. Connect your GitHub account
4. Select the repository: `hackerrank-orchestrate-december26`
5. Branch: `main`
6. Main file path: `streamlit_app.py`
7. Click **Deploy!**

## 4. Configure Secrets

After the first deploy (which will fail without the dataset):

1. In the Streamlit Cloud dashboard, open your app
2. Click **Settings** → **Secrets**
3. Paste the contents of `.streamlit/secrets.toml.example` with real values:

```toml
GEMINI_API_KEY = "your-actual-gemini-api-key"
# ADRANK_DATASET = "/mount/src/hackerrank-orchestrate-december26/dataset"  # if using mounted volume
```

4. Save — the app will redeploy automatically

## 5. (Optional) Persistent Dataset via Streamlit Volume

If you want the dataset to persist across deploys without downloading each time:

1. In Streamlit Cloud, go to **Settings** → **Volumes**
2. Create a volume (e.g., `dataset-volume`)
3. Mount it at `/dataset`
4. Update `ADRANK_DATASET` secret to `/dataset`
5. Pre-populate the volume by running a one-time job or using the GitHub Actions workflow below

## 6. CI: Auto-populate Dataset Volume (GitHub Actions)

```yaml
# .github/workflows/populate-dataset.yml
name: Populate Dataset Volume
on:
  workflow_dispatch:
  push:
    branches: [main]
    paths:
      - 'dataset/**'

jobs:
  upload:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - name: Upload dataset to Streamlit volume
        uses: streamlit/volume-upload-action@v1
        with:
          volume: dataset-volume
          source: dataset/
```

## 7. Verify the Deployment

After redeploying with secrets:

1. The app should show "Gemini enhanced" badge in the sidebar (if key is valid)
2. Navigate to **Campaign Analysis** → select any case → click **Analyze request**
3. Verify the planner runs and shows allocations
4. Test **What-if Simulator** with `case_38`
5. Verify **Statistical Intelligence** shows CIs, p-values, prioritization
6. Test **Ask AdRank** with a question like "Explain the allocation for case_36"

## 8. Interview Demo Checklist

- [ ] App loads without errors
- [ ] Dashboard shows portfolio KPIs and charts
- [ ] Campaign Analysis runs planner + evaluator on any case
- [ ] What-if Simulator (auto + manual) works on `case_38`
- [ ] Statistical Intelligence shows CIs, p-values, prioritization
- [ ] Creative Intelligence shows media observations
- [ ] **Ask AdRank** answers grounded questions (allocations, comparisons, what-if, statistics, summary)
- [ ] No real API keys or secrets visible in UI
- [ ] Deterministic fallback works when Gemini key is removed

## Troubleshooting

| Issue | Fix |
|-------|-----|
| `ModuleNotFoundError` for `code.agent.*` | Ensure `sys.path` includes `code/` — `streamlit_app.py` handles this |
| Dataset not found | Set `ADRANK_DATASET` secret to the correct path |
| Gemini key not picked up | Check **Secrets** tab in Streamlit Cloud; key must be `GEMINI_API_KEY` |
| App times out on first load | First run builds portfolio cache; subsequent loads are fast |
| Charts not rendering | Plotly requires `kaleido` for static export — not needed for interactive |

## Local Development

```bash
# Install dependencies
pip install -r requirements.txt

# Run locally (dataset must be at ./dataset)
streamlit run streamlit_app.py

# Run with a custom dataset path
ADRANK_DATASET=/path/to/dataset streamlit run streamlit_app.py
```

---

**Important:** The HackerRank submission artifacts (`output.csv`, `code.zip`, `chat_transcript.zip`) are **not** needed for the Streamlit app and should stay out of the Git history.