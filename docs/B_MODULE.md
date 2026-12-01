# B module: paper reading, orchestration and API

Owner: B (Joy). Covers B1–B5 (backend part) and Cloud Run deployment. The front end belongs to A (Jason).

## Files

| File | What it does |
|---|---|
| `factorrepro/retrieval.py` | PDF → one text file per page (cached by file hash), BM25 page search, appendix detection, `verify_quote` |
| `factorrepro/research_spec.py` | `ResearchSpec` (the paper requirement form): 16 fields, each `{value, status, evidence[{page, quote}]}` |
| `factorrepro/tools.py` | `search_pages` / `read_page` tools the model may call, with a call budget and a UI log |
| `factorrepro/llm.py` | One JSON model call through LiteLLM (Vertex AI Gemini by default); logs tokens and seconds |
| `factorrepro/extractor.py` | Generator: seed retrieval → model reads pages, may call tools → validated spec → quotes checked |
| `factorrepro/critic.py` | Critic: rule checks + independent re-read → at most one revision; unflagged changes reverted |
| `factorrepro/orchestrator.py` | Order B → C → A → report; approval token; time budget; interim stand-in for C's planner |
| `app.py` | JSON API (below), `/chat`, `/healthz` |
| `tests/test_retrieval.py`, `test_extractor_critic.py`, `test_orchestrator.py`, `test_app.py` | Offline tests with a scripted model (`tests/fake_llm.py`) and a synthetic PDF |

## Guardrails that live in code (not in the UI)

- A field marked stated/inferred needs a quote that is actually on the cited page; otherwise it becomes `unknown`.
- Model output that fails the schema gets one repair attempt, then the run stops as a technical error.
- The Critic sees paper text only (no returns, no reference series). Its issues need a verified quote. The revision may only change flagged fields.
- Nothing is computed for `needs_information` / `unsupported`. An `approximate` plan runs only when `approval == plan_hash`. The hash covers the spec values, dates, execution and differences, so any change voids the approval.
- Report numbers are formatted from A's `export_payload`; the model writes no numbers.
- Model/PDF/timeout failures are reported as technical problems, never as "cannot be replicated". Total budget 240 s.

## For C: what B sends and what B expects back

B sends a `ResearchSpec` (`factorrepro/research_spec.py`). `spec.values()` gives a flat `{field: value}` with `None` for unknown. Vocabularies are defined at the top of the file. If C prefers to keep it in `schemas.py`, move the classes there and re-export them from `research_spec.py`, so there is still one definition.

B calls `factorrepro.compiler.plan_execution(spec, start=None, end=None) -> dict` as soon as it exists:

```python
{"status": "exact" | "approximate" | "needs_information" | "unsupported",
 "differences": [{"field": ..., "paper": ..., "data": ..., "severity": "blocking" | "approximation" | "unverified"}],
 "missing": [...],
 "execution": {"preset_id": "mom_2x3", "start": "YYYY-MM", "end": "YYYY-MM"}
              # or {"dataset_id": ..., "legs": [{"column": ..., "weight": ...}], "start", "end"}
              # or None
 "requires_confirmation": bool,
 "explanation": str}
```

Until then, `orchestrator._interim_plan` stands in. It is a placeholder (family → preset; unknown fields count as unverified differences), not C's logic. `orchestrator.grade` (A/B/C/D labels) should also move to C's `policy.py`.

## For A (front end): API

| Call | Body | Returns |
|---|---|---|
| `GET /api/papers` | – | bundled PDFs in `papers/`, upload limits |
| `POST /api/papers` | multipart `file` | `{paper_id, title, n_pages, appendix_start}`; 400 with a reason (scanned, too big, >60 pages) |
| `POST /api/papers/bundled` | `{name}` | same as upload |
| `GET /api/papers/{id}/pages/{n}` | – | `{page, text, is_appendix}` for the evidence viewer |
| `GET /api/papers/{id}/search?q=` | – | `{hits: [{page, score, snippet, is_appendix}]}` |
| `POST /api/extract` | `{paper_id, goal, use_critic}` | `{spec, unknown_fields, extraction, critic, tool_calls, llm_calls, timings}` |
| `POST /api/plan` | `{paper_id, spec, start?, end?}` | plan incl. `status`, `differences`, `plan_hash` |
| `POST /api/run` | `{paper_id, goal, spec?, start?, end?, approval?, use_critic}` | `{status, label, report, plan, payload, tool_calls, timings, ...}` |

Approval flow: call `/api/run` with the spec. If `status == "needs_confirmation"`, show `plan.differences`. On Accept, call again with `approval = plan.plan_hash`; on Cancel, call with `approval = "cancel"`. If the user edits dates, call again without approval.

`payload` is A's `metrics.export_payload` output (`metrics`, `reference`, `validated`, `series[{month, return, wealth}]`). Charts should use it directly.

Each `critic.changes` item is `{field, before, after}`; `spec_before`/`spec_after` are both included for the "核对记录" panel.

## Running and testing

```bash
uv sync
uv run pytest                       # offline; engine tests skip until A's branch is merged
uv run app.py --gcp-project <PROJECT_ID>
```

Model: `FACTORREPRO_MODEL` (default `vertex_ai/gemini-2.5-flash`), `GOOGLE_CLOUD_PROJECT`, `GOOGLE_CLOUD_LOCATION` (default `us-central1`). Locally run `gcloud auth application-default login` first.

## Deploying to Cloud Run (B)

1. Enable the Cloud Run, Cloud Build, Artifact Registry and Vertex AI APIs.
2. Give the service's runtime service account the **Vertex AI User** role.
3. Cloud Run → Create service → "Continuously deploy from a repository" → GitHub `hchaenc/IEOR4570_FactorRepro`, branch `^main$`, build type Dockerfile.
4. Settings: request timeout 300 s, memory 2 GiB, 1–2 vCPU, **maximum instances 1** (uploaded papers live in the instance's `/tmp`; with more instances a later request can land on an instance without the file). Allow unauthenticated access so graders can open it.
5. Environment variables: `GOOGLE_CLOUD_PROJECT=<id>`, `FACTORREPRO_MODEL=<model>`. Do not put keys in the repo.
6. Check: `/healthz`, then run one bundled paper end to end. Put the URL into `README.md` and `submission.json`.
