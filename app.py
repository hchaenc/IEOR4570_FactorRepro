"""Owner: B. FastAPI app: the page, POST /chat (Project 1 response shape) and GET /healthz.

Endpoints only. The pipeline lives in factorrepro/ (B extract -> C match/compile -> A compute).
Until factorrepro.orchestrator is implemented, /chat returns a placeholder answer.
"""

import argparse
import os
import uuid
from pathlib import Path

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

HERE = Path(__file__).parent
load_dotenv(HERE / ".env")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run FactorRepro.")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8000)))
    parser.add_argument("--gcp-project", help="Google Cloud project for Vertex AI calls.")
    return parser.parse_args()


class ChatRequest(BaseModel):
    message: str
    session_id: str | None = None


class ToolCall(BaseModel):
    agent: str  # "Extractor", "Critic", "Compiler", "Engine", ...
    name: str
    args: dict
    result: str  # truncated for display


class ChatResponse(BaseModel):
    response: str
    session_id: str
    tool_calls: list[ToolCall] = []
    status: str | None = None  # completed / needs_information / unsupported (set by C's policy)


app = FastAPI(title="FactorRepro")
app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(HERE / "static" / "index.html")


@app.get("/healthz")
def healthz() -> dict:
    return {"ok": True}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    session_id = req.session_id or str(uuid.uuid4())
    # TODO(B): call factorrepro.orchestrator once B/C/A modules are connected.
    return ChatResponse(
        response="FactorRepro pipeline is not connected yet.",
        session_id=session_id,
        status=None,
    )


if __name__ == "__main__":
    args = parse_args()
    if args.gcp_project:
        os.environ["GOOGLE_CLOUD_PROJECT"] = args.gcp_project
    uvicorn.run(app, host=args.host, port=args.port)
