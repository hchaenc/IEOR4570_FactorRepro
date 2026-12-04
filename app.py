"""Owner: B. FastAPI app: the page, the JSON API the front end calls, POST /chat and GET /healthz.

Endpoints only. The pipeline lives in factorrepro/ (B extract -> C match/compile -> A compute);
factorrepro.orchestrator runs it. No database: the browser keeps paper_id, the extracted spec and the
plan_hash, and sends them back; the server re-checks everything (an approval only works for the exact
plan it was given for).

API (all JSON):
  GET  /api/papers                         bundled demo papers + limits
  POST /api/papers            (multipart)  upload a PDF -> paper meta (paper_id, n_pages, title)
  POST /api/papers/bundled    {name}       load a PDF shipped in papers/
  GET  /api/papers/{id}/pages/{n}          one page's text (evidence viewer)
  GET  /api/papers/{id}/search?q=...       BM25 page search (evidence viewer)
  POST /api/extract   {paper_id, goal, use_critic}           -> ResearchSpec + retrieval and critic logs
  POST /api/extract/stream  same request                    -> NDJSON progress and final extract result
  POST /api/plan      {paper_id, spec, start?, end?}         -> match status, differences, plan_hash
  POST /api/run       {paper_id, goal, spec?, start?, end?, approval?, use_critic}
                      approval = plan_hash to accept an approximate plan, "cancel" to stop
  POST /chat          Project 1 shape; message = goal, plus paper_id/approval/start/end
"""

import argparse
import asyncio
import hashlib
import json
import logging
import os
import uuid
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from threading import Event

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

HERE = Path(__file__).parent
load_dotenv(HERE / ".env")

from factorrepro import detect, orchestrator, retrieval  # noqa: E402  (after .env is loaded)
from factorrepro.llm import LLMError  # noqa: E402
from factorrepro.research_spec import ResearchSpec  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run FactorRepro.")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8000)))
    parser.add_argument("--gcp-project", help="Google Cloud project for Vertex AI calls.")
    return parser.parse_args()


class ChatRequest(BaseModel):
    message: str
    session_id: str | None = None
    paper_id: str | None = None
    spec: dict | None = None      # send back the spec from the previous turn so an approval refers to it
    approval: str | None = None
    start: str | None = None
    end: str | None = None
    use_critic: bool = True


class ToolCall(BaseModel):
    agent: str  # "Extractor", "Critic", "Compiler", "Engine", ...
    name: str
    args: dict
    result: str  # truncated for display


class ChatResponse(BaseModel):
    response: str
    session_id: str
    tool_calls: list[ToolCall] = []
    status: str | None = None  # completed / needs_confirmation / needs_information / unsupported / ...
    run: dict | None = None    # full orchestrator output for the UI (spec, plan, payload, timings)


class BundledRequest(BaseModel):
    name: str


class ExtractRequest(BaseModel):
    paper_id: str
    goal: str = Field(min_length=3, max_length=1000)
    use_critic: bool = True


class PlanRequest(BaseModel):
    paper_id: str
    spec: dict
    start: str | None = None
    end: str | None = None


class RunRequest(BaseModel):
    paper_id: str
    goal: str = Field(min_length=3, max_length=1000)
    spec: dict | None = None
    start: str | None = None
    end: str | None = None
    approval: str | None = None
    use_critic: bool = True


app = FastAPI(title="FactorRepro")
app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")

DEMO_TARGETS = {
    "ff1993.pdf": "value",
    "jt1993.pdf": "momentum",
    "HML-example.pdf": "value",
    "Momentum-example.pdf": "momentum",
    "RMW-example.pdf": "profitability",
    "CMA-example.pdf": "investment",
    "ST_Rev-example.pdf": "short_term_reversal",
    "LT_Rev-example.pdf": "long_term_reversal",
}


@lru_cache(maxsize=1)
def _demo_targets_by_id(paths: tuple[Path, ...]) -> dict[str, str]:
    return {hashlib.sha256(path.read_bytes()).hexdigest()[:16]: DEMO_TARGETS[path.name]
            for path in paths if path.name in DEMO_TARGETS}


def _paper(paper_id: str) -> retrieval.PaperDocument:
    doc = retrieval.load_paper(paper_id)
    if doc is None:  # new Cloud Run instance: bundled papers can be rebuilt, uploads cannot
        for path in retrieval.list_bundled_papers():
            try:
                d = retrieval.ingest_pdf(path)
            except retrieval.PaperReadError:
                continue
            if d.paper_id == paper_id:
                return d
        raise HTTPException(404, f"paper {paper_id} not found on this server; upload it again")
    return doc


def _meta(doc: retrieval.PaperDocument) -> dict:
    targets = _demo_targets_by_id(tuple(retrieval.list_bundled_papers()))
    factors = detect.detect_factors(doc, example_target=targets.get(doc.paper_id))
    return {**doc.to_meta(), "factors": factors}


@app.get("/")
def index() -> FileResponse:
    return FileResponse(HERE / "static" / "index.html")


@app.get("/healthz")
def healthz() -> dict:
    return {"ok": True}


@app.get("/api/papers")
def list_papers() -> dict:
    return {"bundled": [p.name for p in retrieval.list_bundled_papers()],
            "limits": {"max_mb": retrieval.MAX_PDF_BYTES // (1024 * 1024), "max_pages": retrieval.MAX_PAGES}}


@app.post("/api/papers")
async def upload_paper(file: UploadFile = File(...)) -> dict:
    data = await file.read(retrieval.MAX_PDF_BYTES + 1)
    try:
        doc = retrieval.ingest_pdf_bytes(data, file.filename or "upload.pdf")
    except retrieval.PaperReadError as e:
        raise HTTPException(400, str(e)) from e
    return _meta(doc)


@app.post("/api/papers/bundled")
def load_bundled(req: BundledRequest) -> dict:
    match = [p for p in retrieval.list_bundled_papers() if p.name == req.name]
    if not match:
        raise HTTPException(404, f"no bundled paper named {req.name!r}")
    try:
        return _meta(retrieval.ingest_pdf(match[0]))
    except retrieval.PaperReadError as e:
        raise HTTPException(400, str(e)) from e


@app.get("/api/papers/{paper_id}/pages/{page}")
def read_page(paper_id: str, page: int) -> dict:
    doc = _paper(paper_id)
    try:
        return {"page": page, "text": doc.read_page(page), "is_appendix": doc.is_appendix(page)}
    except retrieval.PaperReadError as e:
        raise HTTPException(400, str(e)) from e


@app.get("/api/papers/{paper_id}/search")
def search_paper(paper_id: str, q: str, k: int = 5) -> dict:
    return {"query": q, "hits": [h.to_dict() for h in _paper(paper_id).search(q, k=min(k, 10))]}


@app.post("/api/extract")
def extract(req: ExtractRequest) -> dict:
    return _read_paper(req, _paper(req.paper_id))


def _read_paper(req: ExtractRequest, doc: retrieval.PaperDocument,
                on_progress: Callable[[str, dict], None] | None = None) -> dict:
    try:
        return orchestrator.read_paper(doc, req.goal, use_critic=req.use_critic, on_progress=on_progress)
    except orchestrator.PipelineTimeout as e:
        raise HTTPException(504, str(e)) from e
    except (LLMError, orchestrator.extractor.ExtractionError) as e:
        raise HTTPException(502, f"technical problem while reading the paper: {e}") from e


@app.post("/api/extract/stream")
def extract_stream(req: ExtractRequest) -> StreamingResponse:
    doc = _paper(req.paper_id)

    async def events():
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[tuple[str, dict]] = asyncio.Queue()
        closed = Event()

        def emit(kind: str, data: dict) -> None:
            if not closed.is_set():
                loop.call_soon_threadsafe(queue.put_nowait, (kind, data))

        def read() -> None:
            try:
                result = _read_paper(req, doc, on_progress=emit)
            except HTTPException as error:
                emit("error", {"message": error.detail})
            except Exception:
                logging.getLogger(__name__).exception("Unexpected error while reading the paper")
                emit("error", {"message": "Unexpected error while reading the paper."})
            else:
                emit("result", result)

        worker = asyncio.create_task(run_in_threadpool(read))
        try:
            while True:
                try:
                    kind, data = await asyncio.wait_for(queue.get(), timeout=10)
                except asyncio.TimeoutError:
                    kind, data = "heartbeat", {}
                yield json.dumps({"type": kind, "data": data}) + "\n"
                if kind in ("result", "error"):
                    break
        finally:
            closed.set()
            worker.cancel()

    return StreamingResponse(events(), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"})


@app.post("/api/plan")
def plan(req: PlanRequest) -> dict:
    _paper(req.paper_id)
    try:
        spec = ResearchSpec.model_validate(req.spec)
    except ValueError as e:
        raise HTTPException(422, f"invalid spec: {e}") from e
    if spec.paper_id != req.paper_id:
        raise HTTPException(400, "the spec belongs to a different paper")
    return orchestrator.plan(spec, req.start, req.end)


@app.post("/api/run")
def run(req: RunRequest) -> dict:
    doc = _paper(req.paper_id)
    try:
        return orchestrator.run(doc, req.goal, spec=req.spec, start=req.start, end=req.end,
                                approval=req.approval, use_critic=req.use_critic)
    except ValueError as e:  # spec validation / wrong paper
        raise HTTPException(422, str(e)) from e


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    session_id = req.session_id or str(uuid.uuid4())
    if not req.paper_id:
        return ChatResponse(response="Upload or choose a paper first, then describe the factor to study.",
                            session_id=session_id, status="needs_information")
    doc = _paper(req.paper_id)
    try:
        out = orchestrator.run(doc, req.message, spec=req.spec, start=req.start, end=req.end,
                               approval=req.approval, use_critic=req.use_critic)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    return ChatResponse(response=out.get("report", ""), session_id=session_id,
                        tool_calls=[ToolCall(**t) for t in out.get("tool_calls", [])],
                        status=out.get("status"), run=out)


if __name__ == "__main__":
    args = parse_args()
    if args.gcp_project:
        os.environ["GOOGLE_CLOUD_PROJECT"] = args.gcp_project
    uvicorn.run(app, host=args.host, port=args.port)
