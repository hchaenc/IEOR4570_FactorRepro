"""Owner: B. HTTP API: upload, page/search, plan and the approval round-trip. Model calls are faked."""

import json

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

import app as app_module  # noqa: E402
from factorrepro import orchestrator, retrieval  # noqa: E402
from factorrepro.llm import LLMError  # noqa: E402

from .conftest import FIX  # noqa: E402
from .fake_llm import FakeLLM, field, momentum_fields, submit  # noqa: E402


@pytest.fixture
def client(workdir):
    return TestClient(app_module.app)


def _upload(client, name="synthetic_paper.pdf"):
    with open(FIX / name, "rb") as f:
        return client.post("/api/papers", files={"file": (name, f, "application/pdf")})


def test_health_and_index(client):
    assert client.get("/healthz").json() == {"ok": True}
    assert client.get("/").status_code == 200


def test_upload_page_and_search(client):
    r = _upload(client)
    assert r.status_code == 200, r.text
    meta = r.json()
    assert meta["n_pages"] == 6 and meta["appendix_start"] == 5
    pid = meta["paper_id"]
    page = client.get(f"/api/papers/{pid}/pages/5").json()
    assert page["is_appendix"] and "t-12 to t-2" in page["text"]
    hits = client.get(f"/api/papers/{pid}/search", params={"q": "winners losers prior returns"}).json()["hits"]
    assert hits[0]["page"] == 5
    assert client.get(f"/api/papers/{pid}/pages/9").status_code == 400
    assert client.get("/api/papers/0000000000000000/pages/1").status_code == 404


def test_scanned_upload_gets_clear_400(client):
    r = _upload(client, "blank_scan.pdf")
    assert r.status_code == 400 and "scanned" in r.json()["detail"]


def test_extract_then_approval_round_trip(client, monkeypatch):
    fake = FakeLLM({"extract": [submit(momentum_fields(
                        weighting=field("equal", "stated", 5, "Portfolio returns are value-weighted")))],
                    "critic": [{"verdict": "ok", "issues": []}]})
    monkeypatch.setattr(orchestrator, "default_llm", lambda: fake)
    pid = _upload(client).json()["paper_id"]
    ext = client.post("/api/extract", json={"paper_id": pid, "goal": "momentum factor"}).json()
    spec = ext["spec"]
    assert spec["weighting"]["value"] == "equal" and ext["critic"]["verdict"] == "ok"

    plan = client.post("/api/plan", json={"paper_id": pid, "spec": spec}).json()
    assert plan["status"] == "approximate"
    body = {"paper_id": pid, "goal": "momentum factor", "spec": spec, "start": "2000-01", "end": "2009-12"}
    first = client.post("/api/run", json=body).json()
    assert first["status"] == "needs_confirmation" and first["payload"] is None
    token = first["plan"]["plan_hash"]
    cancelled = client.post("/api/run", json={**body, "approval": "cancel"}).json()
    assert cancelled["status"] == "cancelled"
    stale = client.post("/api/run", json={**body, "start": "2001-01", "approval": token}).json()
    assert stale["status"] == "needs_confirmation"  # dates changed -> old approval invalid


def test_invalid_dates_report_the_same_blocking_difference_in_plan_and_run(client, monkeypatch):
    pid = _upload(client).json()["paper_id"]
    spec = {"paper_id": pid, "user_goal": "rebuild", **momentum_fields()}
    request = {"paper_id": pid, "spec": spec, "start": "2000-13"}
    monkeypatch.setattr(orchestrator, "read_paper", lambda *_a, **_kw: pytest.fail("Unexpected paper extraction"))

    response = client.post("/api/plan", json=request)
    assert response.status_code == 200
    plan = response.json()
    assert plan["status"] == "unsupported" and plan["execution"] is None
    (diff,) = plan["differences"]
    assert (diff["field"], diff["severity"]) == ("sample_window", "blocking")

    for run_spec in (spec, None):
        response = client.post("/api/run", json={**request, "goal": "rebuild", "spec": run_spec})
        assert response.status_code == 200
        result = response.json()
        assert result["status"] == "unsupported" and result["payload"] is None
        assert result["plan"]["differences"] == [diff]


def test_chat_without_paper_asks_for_one(client):
    r = client.post("/chat", json={"message": "momentum"}).json()
    assert r["status"] == "needs_information"


def test_extract_stream_reports_tools_before_final_spec(client, monkeypatch):
    fake = FakeLLM({"extract": [{"action": "read_page", "page": 5}, submit(momentum_fields())],
                    "critic": [{"verdict": "ok", "issues": []}]})
    monkeypatch.setattr(orchestrator, "default_llm", lambda: fake)
    pid = _upload(client).json()["paper_id"]
    with client.stream("POST", "/api/extract/stream", json={"paper_id": pid, "goal": "momentum factor"}) as response:
        assert response.status_code == 200
        events = [json.loads(line) for line in response.iter_lines()]

    assert [event["type"] for event in events] == ["phase", "tool", "model", "model", "tool", "model", "model",
                                                   "phase", "model", "model", "tool", "result"]
    assert events[0]["data"]["name"] == "extract"
    tools = [event["data"] for event in events if event["type"] == "tool"]
    assert [tool["name"] for tool in tools] == ["seed_search", "read_page", "review"]
    assert events[7]["data"]["name"] == "critic"
    models = [event["data"] for event in events if event["type"] == "model"]
    assert [(m["purpose"], m["state"]) for m in models] == [("extract", "start"), ("extract", "done")] * 2 + [
        ("critic", "start"), ("critic", "done")]
    assert all(m["ok"] and m["seconds"] >= 0 for m in models if m["state"] == "done")
    assert events[-1]["data"]["tool_calls"] == tools
    assert events[-1]["data"]["spec"]["factor_family"]["value"] == "momentum"


def test_extract_stream_reports_model_failure_after_tools(client, monkeypatch):
    fake = FakeLLM({"extract": [LLMError("provider unavailable")]})
    monkeypatch.setattr(orchestrator, "default_llm", lambda: fake)
    pid = _upload(client).json()["paper_id"]
    response = client.post("/api/extract/stream", json={"paper_id": pid, "goal": "momentum factor"})
    events = [json.loads(line) for line in response.iter_lines()]
    assert [event["type"] for event in events] == ["phase", "tool", "model", "model", "error"]
    assert events[3]["data"]["ok"] is False
    assert "provider unavailable" in events[-1]["data"]["message"]


def test_upload_suggests_the_papers_factors(client):
    meta = _upload(client).json()
    fams = [f["family"] for f in meta["factors"]]
    assert fams[0] == "momentum" and "value" in fams  # "Momentum and Value in Synthetic Returns"
    top = meta["factors"][0]
    assert top["supported"] and top["goal"] and top["pages"]


@pytest.mark.parametrize(("name", "family"), [
    ("HML-example.pdf", "value"),
    ("Momentum-example.pdf", "momentum"),
    ("RMW-example.pdf", "profitability"),
    ("CMA-example.pdf", "investment"),
    ("ST_Rev-example.pdf", "short_term_reversal"),
    ("LT_Rev-example.pdf", "long_term_reversal"),
])
def test_demo_paper_suggests_only_its_designated_factor(client, name, family):
    response = client.post("/api/papers/bundled", json={"name": name})
    assert response.status_code == 200, response.text
    assert [factor["family"] for factor in response.json()["factors"]] == [family]


def test_renamed_reversal_demo_is_recognised_by_content(client):
    paper = next(path for path in retrieval.list_bundled_papers() if path.name == "LT_Rev-example.pdf")
    response = client.post("/api/papers", files={"file": ("renamed.pdf", paper.read_bytes(), "application/pdf")})
    assert response.status_code == 200, response.text
    assert [factor["family"] for factor in response.json()["factors"]] == ["long_term_reversal"]
