"""Owner: B. HTTP API: upload, page/search, plan and the approval round-trip. Model calls are faked."""

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

import app as app_module  # noqa: E402
from factorrepro import orchestrator  # noqa: E402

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


def test_chat_without_paper_asks_for_one(client):
    r = client.post("/chat", json={"message": "momentum"}).json()
    assert r["status"] == "needs_information"


def test_upload_suggests_the_papers_factors(client):
    meta = _upload(client).json()
    fams = [f["family"] for f in meta["factors"]]
    assert fams[0] == "momentum" and "value" in fams  # "Momentum and Value in Synthetic Returns"
    top = meta["factors"][0]
    assert top["supported"] and top["goal"] and top["pages"]
