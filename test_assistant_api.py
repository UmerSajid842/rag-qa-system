import os

from fastapi.testclient import TestClient


def test_assistant_api_contract(tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_STORE_DIR", str(tmp_path / "storage"))
    monkeypatch.setenv("RAG_UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setenv("USE_OPENAI", "0")
    import api

    client = TestClient(api.app)
    response = client.post("/assistant/query", json={"prompt": "What are my strongest projects?"})
    assert response.status_code == 200
    assert "conversation_id" in response.json()

    action = client.post(
        "/assistant/actions/plan",
        json={"action_type": "edit_file", "payload": {"path": "README.md"}, "reason": "Improve documentation"},
    )
    assert action.status_code == 200
    approval_id = action.json()["approval_id"]
    assert action.json()["status"] == "pending"

    cancelled = client.post(f"/assistant/actions/{approval_id}/cancel")
    assert cancelled.status_code == 200
    assert cancelled.json()["status"] == "cancelled"

    root_request = client.post("/workspace/roots/request", json={"root": str(tmp_path), "label": "Test workspace"})
    assert root_request.status_code == 200
    assert root_request.json()["status"] == "pending"
