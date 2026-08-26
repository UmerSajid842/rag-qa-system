from __future__ import annotations

import shutil
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from assistant_core import AssistantStore, PersonalAssistant
from config import settings
from rag_pipeline import RAGQASystem
from workspace import WorkspaceManager
from voice import VoiceUnavailable, synthesize_speech, transcribe_audio


rag = RAGQASystem(str(settings.store_dir), min_relevance_score=settings.min_relevance_score)
assistant_store = AssistantStore(str(settings.store_dir / "assistant.sqlite3"))
assistant = PersonalAssistant(rag, assistant_store)
workspace = WorkspaceManager(str(settings.store_dir / "workspaces.json"))
app = FastAPI(title="Umer Work Assistant API", version="3.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.cors_origins),
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Content-Type", "Authorization"],
)


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=settings.default_top_k, ge=1, le=settings.max_top_k)
    source: str | None = Field(default=None, max_length=255)


class AssistantQueryRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=4000)
    conversation_id: str | None = None
    top_k: int = Field(default=settings.default_top_k, ge=1, le=settings.max_top_k)
    source: str | None = Field(default=None, max_length=255)


class DraftRequest(BaseModel):
    instruction: str = Field(min_length=1, max_length=3000)
    approved_context: str = Field(default="", max_length=12000)


class ActionPlanRequest(BaseModel):
    action_type: str = Field(min_length=1, max_length=100)
    payload: dict = Field(default_factory=dict)
    reason: str = Field(min_length=1, max_length=2000)


class WorkspaceRequest(BaseModel):
    root: str = Field(min_length=1, max_length=1000)
    label: str | None = Field(default=None, max_length=100)


class SpeechRequest(BaseModel):
    text: str = Field(min_length=1, max_length=10000)


class FeedbackRequest(BaseModel):
    conversation_id: str = Field(min_length=1, max_length=100)
    rating: str = Field(pattern="^(helpful|not_helpful)$")
    comment: str = Field(default="", max_length=1000)


@app.get("/")
def read_root():
    return {"status": "ok", "service": "Umer Work Assistant API", "documents": rag.document_count()}


@app.get("/health")
def health():
    return {"status": "healthy", "environment": settings.environment, "documents": rag.document_count()}


@app.get("/ready")
def ready():
    return {"ready": True, "documents": rag.document_count(), "storage": str(settings.store_dir)}


@app.get("/documents")
def list_documents():
    return {"documents": rag.list_documents(), "total_chunks": rag.document_count()}


@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    request_id = uuid.uuid4().hex[:12]
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail={"request_id": request_id, "message": "Only PDF files are supported."})

    original_name = Path(file.filename).name
    safe_stem = Path(original_name).stem[:100] or "document"
    stored_path = settings.upload_dir / f"{uuid.uuid4().hex}_{safe_stem}.pdf"
    size = 0
    started = time.perf_counter()
    try:
        with stored_path.open("wb") as output:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > settings.max_upload_bytes:
                    raise HTTPException(status_code=413, detail={"request_id": request_id, "message": "PDF exceeds the upload size limit."})
                output.write(chunk)
        chunks_added = rag.add_document(str(stored_path), source_name=original_name)
        return {
            "status": "success",
            "request_id": request_id,
            "filename": original_name,
            "bytes": size,
            "chunks_added": chunks_added,
            "total_chunks": rag.document_count(),
            "latency_ms": round((time.perf_counter() - started) * 1000, 2),
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail={"request_id": request_id, "message": str(exc)}) from exc
    finally:
        await file.close()
        if stored_path.exists():
            stored_path.unlink()


@app.delete("/documents/{source_name}")
def delete_document(source_name: str):
    deleted = rag.delete_document(Path(source_name).name)
    if deleted == 0:
        raise HTTPException(status_code=404, detail="Document not found.")
    return {"status": "deleted", "source": Path(source_name).name, "chunks_deleted": deleted}


@app.post("/query")
def query_rag(request: QueryRequest):
    try:
        return rag.query(request.question, k=request.top_k, source=request.source)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Internal query error.") from exc


@app.post("/assistant/query")
def assistant_query(request: AssistantQueryRequest):
    try:
        return assistant.query(request.prompt, request.conversation_id, request.top_k, request.source)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/assistant/feedback")
def assistant_feedback(request: FeedbackRequest):
    try:
        return assistant.record_feedback(request.conversation_id, request.rating, request.comment)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/assistant/draft")
def assistant_draft(request: DraftRequest):
    return assistant.draft(request.instruction, request.approved_context)


@app.post("/assistant/actions/plan")
def plan_action(request: ActionPlanRequest):
    return assistant.plan_action(request.action_type, request.payload, request.reason)


@app.post("/assistant/actions/{approval_id}/approve")
def approve_action(approval_id: str):
    try:
        return assistant.approve_action(approval_id)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/assistant/actions/{approval_id}/cancel")
def cancel_action(approval_id: str):
    try:
        return assistant.cancel_action(approval_id)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.get("/assistant/audit")
def assistant_audit(limit: int = 50):
    return {"events": assistant_store.recent_audit(min(max(limit, 1), 200))}


@app.post("/voice/transcribe")
async def voice_transcribe(file: UploadFile = File(...)):
    voice_dir = settings.store_dir / "voice"
    voice_dir.mkdir(parents=True, exist_ok=True)
    path = voice_dir / f"{uuid.uuid4().hex}_{Path(file.filename or 'audio').name}"
    try:
        with path.open("wb") as output:
            shutil.copyfileobj(file.file, output)
        transcript = transcribe_audio(str(path))
        return {"transcript": transcript}
    except VoiceUnavailable as exc:
        raise HTTPException(status_code=501, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        await file.close()
        if path.exists():
            path.unlink()


@app.post("/voice/query")
async def voice_query(file: UploadFile = File(...)):
    voice_dir = settings.store_dir / "voice"
    voice_dir.mkdir(parents=True, exist_ok=True)
    path = voice_dir / f"{uuid.uuid4().hex}_{Path(file.filename or 'audio').name}"
    try:
        with path.open("wb") as output:
            shutil.copyfileobj(file.file, output)
        transcript = transcribe_audio(str(path))
        result = assistant.query(transcript)
        result["transcript"] = transcript
        return result
    except VoiceUnavailable as exc:
        raise HTTPException(status_code=501, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        await file.close()
        if path.exists():
            path.unlink()


@app.post("/voice/speak")
def voice_speak(request: SpeechRequest):
    target = settings.store_dir / "voice" / f"{uuid.uuid4().hex}.wav"
    try:
        output = synthesize_speech(request.text, str(target))
        return FileResponse(output, media_type="audio/wav", filename="assistant-response.wav")
    except VoiceUnavailable as exc:
        raise HTTPException(status_code=501, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/workspace/roots")
def list_workspace_roots():
    return {"roots": workspace.list_roots()}


@app.post("/workspace/roots/request")
def request_workspace_root(request: WorkspaceRequest):
    return assistant.plan_action(
        "approve_workspace_root",
        {"root": request.root, "label": request.label},
        "Approve this folder for indexing into the personal knowledge base.",
    )


@app.post("/workspace/roots/{approval_id}/approve")
def approve_workspace_root(approval_id: str):
    approval = assistant_store.get_approval(approval_id)
    if not approval or approval["action_type"] != "approve_workspace_root":
        raise HTTPException(status_code=404, detail="Workspace approval not found.")
    result = assistant.approve_action(approval_id)
    payload = approval["payload"]["payload"]
    result["workspace"] = workspace.add_root(payload["root"], payload.get("label"))
    assistant_store.log("workspace_root_added", result["workspace"])
    return result


@app.post("/workspace/index")
def index_workspace(request: WorkspaceRequest):
    documents = workspace.to_documents(request.root)
    for document in documents:
        rag.delete_document(str(document.metadata.get("source")))
    indexed = rag.vector_store.add_documents(documents)
    assistant_store.log("workspace_indexed", {"root": request.root, "documents": indexed})
    return {"status": "indexed", "root": request.root, "files_indexed": indexed, "total_chunks": rag.document_count()}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=settings.host, port=settings.port)
