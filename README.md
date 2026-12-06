# FactorRepro

IEOR 4570 Final Project (Capstone Agent).

FactorRepro reads an asset-pricing paper, works out how it builds its factor, checks that method against a frozen
copy of the Ken French Data Library, and rebuilds the factor only when the data can support it. Every number in the
report comes from the computation engine and is checked against the official reference series. Approximations need
the user's approval and stay labelled as approximate.

**Deployed agent:** TODO (Cloud Run URL)

## What the user gets

1. **Read.** The agent searches the PDF page by page and fills a table of the paper's method (sort variable,
   breakpoints, weighting, formation window, long and short legs, sample). Every value carries a quote and a page
   number that you can open. A second-pass critic re-reads the pages behind fields that look inconsistent.
2. **Match.** The table is compared with every dataset in the library that could build that factor. The result is
   one of: exact match, approximate (needs your approval), needs information (the paper leaves something out), or
   not possible with this data.
3. **Rebuild and check.** A deterministic engine computes the monthly long-short returns, compares them with the
   official series month by month (tolerance 2 basis points), and shows whether the effect still works after the
   paper's sample (returns before, during and after, plus CAPM and FF5+Momentum alphas).

Every result gets a label:

| Label | Meaning |
| --- | --- |
| A | Rebuilt and matches the official series |
| B | Rebuilt exactly as the paper describes, but there is no official series to compare with |
| C | Approximate: the data could not follow the paper exactly and the user approved a stated substitute |
| D | Not run: the paper leaves out something the rebuild needs, or the data cannot support it |

The language model only reads the paper. It never computes a number.

## Tasks for the grader

Open the deployed link. Each task finishes in about 1 to 3 minutes; the agent's time budget is 240 seconds. The
"Agent activity" panel shows each model call, page search and engine step while it runs.

1. **Exact replication of a known factor.**
   Steps: under **Demo papers** choose `HML-example.pdf`. The goal box fills with the detected factor (value). Leave
   the sample window empty and click **Read paper**.
   What you should see: the stepper reaches "Exact match" and runs on its own. The result shows label **A**, a chart
   of the rebuilt HML against the official Fama-French series, a maximum monthly error below 2 bps, and the
   "Does it still work?" panel. Under "How the agent got there", click any page chip to see the quote the value came
   from.

2. **An approximation that needs your approval (human in the loop).**
   Steps: choose `jt1993.pdf` (Jegadeesh and Titman 1993). The goal fills with momentum. Click **Read paper**.
   What you should see: the paper's decile, equal-weighted, multi-month holding design does not match the library's
   data exactly, so the match step stops at "Approximate" and lists each difference (paper vs data). Nothing is
   computed until you click **Approve and run the approximation**. After that the result shows label **C** and
   states which substitute was used.

3. **Your own sample window.**
   Steps: choose `Momentum-example.pdf`, type `2000-01` as Start and `2020-12` as End, then click **Read paper**.
   What you should see: the factor is rebuilt only over 2000-01 to 2020-12 and still compared with the official
   series over those months. If you type an invalid month such as `2000-13`, the agent stops before reading the
   paper and reports the sample window as a blocking difference ("Not possible with this data").

Past runs are kept in **History** in the sidebar (stored in your browser only) and can be reopened without
running again.

## Concepts used

| Concept | Group | Where it lives |
| --- | --- | --- |
| Structured output | Tools and Harnesses | `factorrepro/research_spec.py` (Pydantic ResearchSpec, every field with value, status and evidence), `factorrepro/extractor.py` (JSON reply validated and repaired) |
| Guardrails | Tools and Harnesses | `factorrepro/extractor.py` `enforce_evidence` (a value without a verified quote becomes unknown), `factorrepro/retrieval.py` `verify_quote`, `factorrepro/compiler.py` (never invents columns; blocks market, direction and date mismatches), `factorrepro/orchestrator.py` `StepTimer` (time budget) |
| Human-in-the-loop approval | Tools and Harnesses | `factorrepro/orchestrator.py` `execute` (approximate plans run only with the matching `plan_hash`), `app.py` `/api/run`, approval button in `static/index.html` |
| Generator/Critic pattern | Multi-Agent | `factorrepro/extractor.py` (generator), `factorrepro/critic.py` (rule checks plus a second model pass that may only change flagged fields) |
| Filesystem RAG | RAG | `factorrepro/retrieval.py` (one text file per page, BM25 `search` and `read_page` tools the extractor calls) |
| Offline eval suite | Evaluation | `evals/runner.py` with `evals/tasks/fixtures_tasks.yaml` and `evals/fixtures/F1`-`F4`; `factorrepro/engine/selfcheck.py` and `error_cases.py` (30 deliberate construction mistakes, all caught); reference comparison in `factorrepro/engine/reference.py` |
| Generating charts | Text2SQL | `factorrepro/engine/metrics.py` `export_payload` (series and wealth data), drawn as SVG in `static/index.html` (rebuilt vs official, monthly error strip, before/after-sample panel) |

## How it works

B reads the paper (`factorrepro/retrieval.py`, `extractor.py`, `critic.py`), C matches it to the data and builds an
execution plan (`bridge.py`, `compatibility.py`, `compiler.py`, `policy.py`), and A computes and checks the numbers
(`factorrepro/engine/`). `factorrepro/orchestrator.py` runs the steps in order and streams progress events to the
page (`/api/extract/stream`). The model is Gemini on Vertex AI (`vertex_ai/gemini-3.5-flash` by default, set with
`FACTORREPRO_MODEL`), called through `factorrepro/llm.py`.

Factors the library can build: value (HML), size (SMB), momentum (2x3 and deciles), profitability (RMW), investment
(CMA), short- and long-term reversal, plus decile spreads for accruals, net share issues, beta, variance,
idiosyncratic volatility and earnings-to-price. The matching rules are in `registry/methods.yaml`, the datasets in
`registry/datasets.yaml`, and the constructions in `registry/constructions.yaml`.

## Data

Frozen Ken French Data Library snapshots in `data/snapshots/<date>/`, each with a `manifest.json` (source URL,
download date, sha256). The app makes no data downloads at runtime. `factorrepro/data_pipeline/` rebuilds snapshots
during development. Demo papers are in `papers/`.

## Running locally

```bash
uv sync
uv run app.py            # http://localhost:8000
uv run pytest            # 264 tests
uv run python -m factorrepro.engine.selfcheck   # engine catches 30/30 deliberate mistakes
uv run python -m evals.runner                   # offline eval tasks, writes evals/outputs/
```

Vertex AI calls need `GOOGLE_CLOUD_PROJECT` (in `.env` or `--gcp-project`) and local Google credentials.

## Deployment

Cloud Run with continuous deployment from GitHub (Cloud Build builds the `Dockerfile`). Set the Cloud Run request
timeout to at least 300 seconds.

## Team

TODO: names and module ownership (A: data and engine, B: paper reading and web app, C: matching, evals and deployment).
