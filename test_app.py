import threading
import time
from io import BytesIO

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from pydantic import ValidationError

import access
import api
import jobs
import storage
import workflow
from settings import settings


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "data_dir", tmp_path / "records")
    monkeypatch.setattr(access, "REGISTRY", tmp_path / "accounts.json")
    monkeypatch.setattr(access, "SERVICE", tmp_path / "sql-service.key")
    for user in ("admin", "alice", "bob"):
        access.manage(user, "create")
    with TestClient(api.app) as session:
        session.headers.update(auth("admin"))
        yield session


def auth(name):
    return {
        "Authorization": "Bearer "
        + (access.REGISTRY.parent / (name + ".key")).read_text()
    }


def ready(client, key):
    for _ in range(150):
        response = client.get("/documents/" + key)
        if response.json()["status"] != "queued":
            return response.json()
        time.sleep(0.02)
    pytest.fail("Job timed out")


def page():
    stream = BytesIO()
    Image.new("RGB", (125, 130), "white").save(stream, format="PNG")
    return stream.getvalue()


def test_supervision_and_duplicate(monkeypatch, client):
    monkeypatch.setattr(workflow, "read_text", lambda image: ("Discharge", 0.7))
    decisions = iter(["enhance", "vision", "extract"])

    def ask(prompt, schema=None, image=None):
        if image is not None:
            return "Discharge MRN-1 Sample Patient"
        if schema is workflow.Decision:
            return schema(action=next(decisions), concern="")
        return schema(
            type="discharge_summary",
            summary={"mrn": "MRN-1", "patient_name": "Sample Patient"},
            uncertainties=[],
        )

    monkeypatch.setattr(workflow, "ask", ask)
    for _ in range(2):
        result = client.post("/documents", files={"file": page()}).json()
        result = ready(client, result["document_id"])
        assert result["steps"] == ["ocr", "enhance", "vision", "extract"]
        assert result["draft"]["discharge_date"] is None
    assert len(client.get("/documents").json()) == 1
    url = "/documents/" + result["document_id"]
    assert client.get(url + "/image").content == page()
    assert (
        client.post(
            url + "/approve",
            json={"summary": result["draft"], "verified_discharge": False},
        ).status_code
        == 422
    )
    assert (
        client.post(
            url + "/approve",
            json={"summary": result["draft"], "verified_discharge": True},
        ).status_code
        == 409
    )


def test_invalid_inputs(client):
    assert client.post("/documents", files={"file": b"invalid"}).status_code == 422
    assert client.post("/samples/501").status_code == 422
    with pytest.raises(ValidationError):
        workflow.Summary(admission_date="2026-03-05", discharge_date="2026-01-01")


def test_loop_ends_on_repeated_tool(monkeypatch):
    monkeypatch.setattr(workflow, "read_text", lambda image: ("blur", 0.1))
    monkeypatch.setattr(
        workflow,
        "ask",
        lambda *args: workflow.Decision(action="enhance", concern="blur"),
    )
    result = workflow.analyze(page())
    assert result["steps"] == ["ocr", "enhance"]
    assert result["warnings"]


def test_agent_contracts(monkeypatch, client):
    calls = []

    async def post(url, **kwargs):
        calls.append((url, kwargs))
        return api.httpx.Response(
            200, json={"answer": "OK"}, request=api.httpx.Request("POST", url)
        )

    monkeypatch.setattr(api.app.state.client, "post", post)
    monkeypatch.setattr(settings, "medguide_token", "test")
    for agent in ("records", "medguide"):
        assert (
            client.post(
                "/ask/" + agent,
                json={"question": "Example?", "conversation_id": "alpha"},
            ).json()["answer"]
            == "OK"
        )
    assert calls[0][0].endswith("/v1/query")
    assert calls[0][1]["json"] == {"question": "Example?"}
    assert calls[1][0].endswith("/api/chat")
    assert calls[1][1]["headers"]["Authorization"] == "Bearer test"
    assert calls[1][1]["headers"]["X-Conversation-ID"] != "alpha"
    assert calls[1][1]["json"] == {"message": "Example?", "history": []}


def test_isolation_and_revocation(client, monkeypatch):
    monkeypatch.setattr(storage, "analyze", lambda raw: {"text": "private"})
    assert client.get("/documents", headers={"Authorization": ""}).status_code == 401
    result = client.post("/documents", headers=auth("alice"), files={"file": page()})
    key = result.json()["document_id"]
    ready(client, key)
    bob = auth("bob")
    assert client.get("/documents", headers=bob).json() == []
    url = "/documents/" + key
    for suffix in ("", "/image"):
        assert client.get(url + suffix, headers=bob).status_code == 404
    assert client.post(url + "/retry", headers=bob).status_code == 404
    assert (
        client.post(
            url + "/approve",
            headers=bob,
            json={"verified_discharge": True, "summary": {}},
        ).status_code
        == 404
    )
    assert (
        client.post(
            "/ask/records", headers=bob, json={"question": "List patients"}
        ).status_code
        == 403
    )
    access.manage("bob", "revoke")
    assert client.get("/documents", headers=bob).status_code == 401


def test_parallel_and_bounded(client, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    gate = threading.Event()
    started = threading.Barrier(3)
    calls = []

    def blocked(raw):
        calls.append(raw)
        started.wait(5)
        gate.wait(5)
        return {"text": "sample"}

    monkeypatch.setattr(storage, "analyze", blocked)
    monkeypatch.setattr(settings, "queue_limit", 2)

    def upload(raw):
        return client.post("/documents", files={"file": raw})

    try:
        with ThreadPoolExecutor(8) as pool:
            results = list(pool.map(upload, [page(), page() + b"2"] * 4))
        started.wait(5)
        assert all(r.status_code == 202 for r in results)
        assert len(calls) == 2
        assert upload(page() + b"3").status_code == 429
        assert len(client.get("/documents?limit=1").json()) == 1
        assert (
            client.post(
                "/documents", headers={"Content-Length": "999999999"}
            ).status_code
            == 413
        )
    finally:
        gate.set()
    ready(client, results[0].json()["document_id"])


def test_stale_review(client, monkeypatch):
    monkeypatch.setattr(storage, "analyze", lambda raw: {"text": "draft"})
    key = client.post("/documents", files={"file": page()}).json()["document_id"]
    ready(client, key)
    assert client.post("/documents/" + key + "/retry").is_success
    assert ready(client, key)["revision"] == 2
    with pytest.raises(jobs.Conflict):
        jobs.approve(access.Account("admin", True), key, workflow.Summary(), 1)
