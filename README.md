# FactorRepro

IEOR 4570 Final Project (Capstone Agent).

FactorRepro reads an asset-pricing paper, works out how it builds its factor, checks that method against a frozen
copy of the Ken French Data Library, and rebuilds the factor only when the data can support it. Every number in the
report comes from the computation engine and is checked against the official reference series. Approximations need
the user's approval and stay labelled as approximate.

**Deployed agent:** TODO (Cloud Run URL)

## Tasks for the grader

Each task should finish in under 5 minutes.

1. **TODO: exact replication.** Steps: ... What you should see: ...
2. **TODO: change method or dates.** Steps: ... What you should see: ...
3. **TODO: mismatch handled.** Steps: ... What you should see: ...

## Concepts used

| Concept | Group | Where it lives |
| --- | --- | --- |
| TODO | TODO | TODO |

## How it works

B reads the paper (`factorrepro/retrieval.py`, `extractor.py`, `critic.py`), C matches it to the data and builds an
execution plan (`compatibility.py`, `compiler.py`, `policy.py`), and A computes and checks the numbers
(`factorrepro/engine/`). `factorrepro/orchestrator.py` runs the steps in order.

## Data

Frozen Ken French Data Library snapshots in `data/snapshots/<date>/`, each with a `manifest.json` (source URL,
download date, sha256). The app makes no data downloads at runtime. `factorrepro/data_pipeline/` rebuilds snapshots
during development.

## Running locally

```bash
uv sync
uv run app.py            # http://localhost:8000
uv run pytest
```

Vertex AI calls need `GOOGLE_CLOUD_PROJECT` (in `.env` or `--gcp-project`) and local Google credentials.

## Deployment

Cloud Run with continuous deployment from GitHub (Cloud Build builds the `Dockerfile`). Set the Cloud Run request
timeout to at least 300 seconds.

## Team

TODO: names and module ownership (A: data and engine, B: paper reading and web app, C: matching, evals and deployment).
