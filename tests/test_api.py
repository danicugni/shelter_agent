from types import SimpleNamespace

from fastapi.testclient import TestClient

import api
from test_agent import plan


def test_page_password_and_answer(monkeypatch):
    monkeypatch.setenv("APP_PASSWORD", "secret")
    response = SimpleNamespace(stop_reason="end_turn", parsed_output=plan(kind="impossible"))
    llm = SimpleNamespace(messages=SimpleNamespace(parse=lambda **_: response))
    monkeypatch.setattr(api, "Anthropic", lambda: llm)
    client = TestClient(api.app)
    files = {"file": ("t.csv", b"a,b\n1,2\n", "text/csv")}
    assert client.get("/").status_code == 200
    assert client.post("/api/ask", data={"question": "?"}, files=files).status_code == 401
    ok = client.post("/api/ask", data={"question": "?"}, files=files,
                     headers={"X-App-Password": "secret"})
    assert ok.json()["kind"] == "impossible"
