from pathlib import Path

from reportlab.pdfgen import canvas
from fastapi.testclient import TestClient


def make_pdf(path: Path, text: str) -> None:
    pdf = canvas.Canvas(str(path))
    pdf.drawString(72, 720, text)
    pdf.save()


def test_pdf_ingestion_persistence_and_replacement(tmp_path, monkeypatch):
    monkeypatch.setenv("USE_OPENAI", "0")
    from rag_pipeline import RAGQASystem

    pdf = tmp_path / "guide.pdf"
    make_pdf(pdf, "The launch year is 2026. The platform uses Python.")
    rag = RAGQASystem(str(tmp_path / "storage"))
    assert rag.add_document(str(pdf), source_name="guide.pdf") == 1
    assert rag.document_count() == 1
    assert rag.query("What is the launch year?")["grounded"] is True

    reloaded = RAGQASystem(str(tmp_path / "storage"))
    assert reloaded.document_count() == 1
    assert reloaded.delete_document("guide.pdf") == 1
    assert reloaded.document_count() == 0


def test_api_health_and_json_contract(tmp_path, monkeypatch):
    monkeypatch.setenv("USE_OPENAI", "0")
    monkeypatch.setenv("RAG_STORE_DIR", str(tmp_path / "storage"))
    monkeypatch.setenv("RAG_UPLOAD_DIR", str(tmp_path / "uploads"))
    from api import app

    client = TestClient(app)
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "healthy"

    invalid = client.post("/query", json={"question": ""})
    assert invalid.status_code == 422


def test_relevance_guardrail(tmp_path, monkeypatch):
    monkeypatch.setenv("USE_OPENAI", "0")
    from rag_pipeline import RAGQASystem

    pdf = tmp_path / "facts.pdf"
    make_pdf(pdf, "The capital of France is Paris.")
    rag = RAGQASystem(str(tmp_path / "storage"), min_relevance_score=0.2)
    rag.add_document(str(pdf), source_name="facts.pdf")
    result = rag.query("What is the orbital speed of Mars?")
    assert result["grounded"] is False
