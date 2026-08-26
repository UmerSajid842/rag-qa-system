from pathlib import Path

from reportlab.pdfgen import canvas

from assistant_core import AssistantStore, PersonalAssistant
from rag_pipeline import RAGQASystem


def make_pdf(path: Path, text: str) -> None:
    pdf = canvas.Canvas(str(path))
    pdf.drawString(72, 720, text)
    pdf.save()


def test_source_filter_limits_evidence_and_returns_confidence(tmp_path):
    alpha = tmp_path / "alpha.pdf"
    beta = tmp_path / "beta.pdf"
    make_pdf(alpha, "The alpha project uses a concise retrieval workflow.")
    make_pdf(beta, "The beta project uses a different reporting workflow.")

    rag = RAGQASystem(str(tmp_path / "storage"), min_relevance_score=0.01)
    rag.add_document(str(alpha), source_name="alpha.pdf")
    rag.add_document(str(beta), source_name="beta.pdf")

    result = rag.query("What workflow does the alpha project use?", source="alpha.pdf")

    assert result["grounded"] is True
    assert result["confidence"] in {"high", "medium", "low"}
    assert result["evidence_count"] == len(result["sources"])
    assert result["sources"]
    assert all(source["source"] == "alpha.pdf" for source in result["sources"])
    assert "alpha" in result["answer"].lower()


def test_feedback_is_validated_and_audited(tmp_path):
    rag = RAGQASystem(str(tmp_path / "storage"))
    store = AssistantStore(str(tmp_path / "assistant.sqlite3"))
    assistant = PersonalAssistant(rag, store)

    feedback = assistant.record_feedback("conversation-123", "helpful", "Clear answer")

    assert feedback == {
        "status": "recorded",
        "conversation_id": "conversation-123",
        "rating": "helpful",
        "comment": "Clear answer",
    }
    assert any(event["event_type"] == "answer_feedback" for event in store.recent_audit())

    try:
        assistant.record_feedback("conversation-123", "unknown")
    except ValueError as exc:
        assert "helpful" in str(exc)
    else:
        raise AssertionError("Invalid feedback rating was accepted")
