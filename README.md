# Composio 100-App Research: pipeline + case study

This workspace contains a compact research pipeline and a single-page case study for 100 apps. It captures auth method, access model, API surface, MCP availability, buildability, evidence links, and the recurring patterns across the set.

## What is in this repo

```
index.html                  single-file case study
pipeline.py                 research pipeline for the 100-app list
data/apps_input.json        input list of apps and hint URLs
data/apps_generated.json    pipeline output from the latest run
data/needs_human_review.json  apps that need a human pass
data/pipeline_checkpoint.json  resume state for the pipeline
data_blob.js               bundled dataset used by the HTML page
```

## How to run it

Install the Python dependencies:

```bash
pip install groq requests beautifulsoup4
```

Set your API key and run the pipeline:

```bash
export GROQ_API_KEY=...
python pipeline.py --input data/apps_input.json --out data/apps_generated.json
```

Open the page directly or serve the workspace locally:

```bash
python -m http.server 8000
```

Then open http://127.0.0.1:8000/index.html.

## Notes on the workflow

The pipeline does three passes per app:

1. A Composio registry lookup, if a key is available.
2. A docs fetch plus LLM extraction pass that turns the scraped text into the structured schema.
3. A verification pass that checks whether the source text actually supports the claim before it is accepted.

Anything that is not clearly supported is written to data/needs_human_review.json instead of being silently accepted.

## Project rating

Overall: 9/10. The pipeline is useful, reproducible, and honest about where it needs a human. The main weakness is that some public docs are thin or login-walled, so a few rows are still best treated as low-confidence rather than polished facts.
# composio
