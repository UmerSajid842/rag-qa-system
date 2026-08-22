# RAG Document Intelligence API

[![CI](https://github.com/UmerSajid842/rag-qa-system/actions/workflows/ci.yml/badge.svg)](https://github.com/UmerSajid842/rag-qa-system/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-174A72.svg)](LICENSE)

A production-oriented document question-answering service that ingests PDF files, persists a searchable knowledge base, retrieves relevant passages, and returns source-grounded answers through a Gradio interface and FastAPI API.

> **Start here:** This is an end-to-end RAG engineering project, not a notebook-only prototype. It is designed to make retrieval behavior inspectable through sources, relevance checks, API validation, automated tests, and containerized local deployment.

| Recruiter evidence | Where to review it |
|---|---|
| Live interaction | [Open the portfolio RAG demonstration](https://umershowcase-9jm3bans.manus.space/demos/rag) |
| Architecture | [See the system flow](#architecture) and source layout below |
| Run locally | `pip install -r requirements.txt` then `python app.py` |
| Test it | `pip install -r requirements-dev.txt` then `pytest -q` |
| Container workflow | `docker compose up --build` |
| Key trade-off | The default mode uses deterministic local TF-IDF retrieval; optional Chroma/OpenAI support is documented separately. |

## What I built and why

The goal was to turn PDF question answering into a reviewable product workflow rather than an opaque response generator. The system validates uploads, indexes page-aware chunks, retrieves passages, applies a relevance guardrail, and returns an answer with its source file, page, chunk, relevance, and latency metadata. It also separates a low-cost deterministic local path from optional hosted embedding and generative modes.

## Engineering decisions and boundaries

| Decision | Rationale | Boundary |
|---|---|---|
| Persistent TF-IDF retrieval by default | Enables transparent, low-cost local demonstrations without an API key. | It is not a substitute for a managed vector database at scale. |
| Relevance threshold before answering | Prefers an explicit no-information response over unsupported answers. | Thresholds still need domain-specific evaluation for real deployments. |
| Page- and chunk-level citations | Lets a reviewer inspect the evidence used for a response. | Uploaded documents still require appropriate authorization and retention controls. |
| Docker plus health/readiness endpoints | Gives the project a repeatable local deployment path. | Public deployment needs identity, rate limiting, scanning, observability, and backups. |

> The default local mode is designed to be reliable, inspectable, and inexpensive for a portfolio deployment. It uses persistent TF-IDF retrieval and deterministic extractive answering. Optional OpenAI/Chroma support is available for teams that need hosted embeddings and generative responses.

## Professional project summary

I built this system as an end-to-end RAG product rather than a notebook-only experiment. The workflow includes secure upload handling, PDF extraction, overlapping chunking, persistent indexing, relevance thresholds, source metadata, document replacement and deletion, JSON API validation, health/readiness endpoints, CORS controls, operational limits, structured latency fields, automated tests, Docker deployment, and persistent volumes.

## Architecture

```text
Client / Gradio UI
        │
        ▼
FastAPI upload/query service ── health/readiness/document management
        │
        ▼
PDF validation → page extraction → overlapping chunks
        │
        ▼
Persistent local TF-IDF store or optional Chroma/OpenAI store
        │
        ▼
Top-k retrieval → relevance guardrail → grounded answer
        │
        ▼
Answer + source file + page + chunk + relevance + latency
```

## Key capabilities

| Capability | Implementation |
|---|---|
| PDF ingestion | File-type validation, bounded streaming upload, safe filenames, page-aware extraction, and OCR guidance for scanned PDFs. |
| Retrieval | Persistent TF-IDF n-gram index with cosine similarity and configurable top-k retrieval. |
| Grounding | Minimum relevance threshold and an explicit not-enough-information response. |
| Sources | Every answer includes source name, page, chunk, relevance score, and extracted preview. |
| Persistence | Atomic JSON index writes with reload support across process restarts. |
| Document management | List indexed documents, replace a document by source name, and delete a document. |
| API quality | Pydantic request validation, consistent JSON responses, request IDs for upload errors, and HTTP health/readiness endpoints. |
| Security controls | Upload size limit, PDF-only validation, path-safe names, CORS allowlist, secret template, and non-root Docker user. |
| Operations | Dockerfile, Compose configuration, health check, structured latency fields, tests, and environment configuration. |

## API

Start the API locally:

```bash
uvicorn api:app --host 127.0.0.1 --port 8000
```

### Health and readiness

```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/ready
```

### Upload a PDF

```bash
curl -X POST http://127.0.0.1:8000/upload \\
  -F "file=@document.pdf"
```

The response includes the original filename, indexed chunk count, total indexed chunks, request ID, upload size, and processing latency.

### List documents

```bash
curl http://127.0.0.1:8000/documents
```

### Ask a grounded question

```bash
curl -X POST http://127.0.0.1:8000/query \\
  -H "Content-Type: application/json" \\
  -d '{"question":"What is this document about?","top_k":4}'
```

A query response includes `answer`, `sources`, `grounded`, `document_count`, and `latency_ms`. If no retrieved passage clears the configured relevance threshold, the service returns an explicit no-information answer instead of guessing.

### Delete a document

```bash
curl -X DELETE http://127.0.0.1:8000/documents/document.pdf
```

## Gradio interface

Run the interactive interface:

```bash
python app.py
```

The interface supports multiple PDF uploads, indexing status, indexed-document listing, document deletion, question answering, source previews, relevance labels, and latency display.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
cp .env.example .env
```

The local mode requires no API key. The optional hosted mode is installed separately:

```bash
pip install -r requirements-openai.txt
export USE_OPENAI=1
export OPENAI_API_KEY=your_key_in_the_environment_only
```

Never commit a real API key, uploaded PDF, local storage index, or user data.

## Configuration

Important environment variables include:

| Variable | Default | Purpose |
|---|---:|---|
| `RAG_STORE_DIR` | `./storage` | Persistent retrieval index location. |
| `RAG_UPLOAD_DIR` | `./uploads` | Temporary upload directory. |
| `MAX_UPLOAD_BYTES` | `10485760` | Maximum PDF size in bytes. |
| `MAX_FILES_PER_REQUEST` | `5` | Maximum files accepted by the UI request. |
| `DEFAULT_TOP_K` | `4` | Number of passages retrieved by default. |
| `MAX_TOP_K` | `10` | Upper bound for client-controlled retrieval. |
| `MIN_RELEVANCE_SCORE` | `0.03` | Minimum similarity score for a grounded response. |
| `CORS_ORIGINS` | Local Gradio origins | Explicit browser-origin allowlist. |
| `USE_OPENAI` | `0` | Select local or optional hosted mode. |

## Testing and quality checks

Install development dependencies and run tests:

```bash
pip install -r requirements-dev.txt
pytest
```

The test suite covers persistence and reload behavior, source deletion, API health, JSON validation, and relevance guardrails. The repository also contains the real-PDF integration test scripts used during validation.

## Docker deployment

Build and run the API:

```bash
docker build -t rag-document-intelligence .
docker run --rm -p 8000:8000 \\
  -v rag-storage:/app/storage \\
  -v rag-uploads:/app/uploads \\
  rag-document-intelligence
```

Or use Compose:

```bash
docker compose up --build
```

The image runs as a non-root user, exposes a health check, and uses named volumes for the index and uploads. Before internet-facing deployment, place the service behind TLS and an authenticated gateway, configure rate limits, and restrict CORS to the real frontend origin.

## Project structure

```text
├── app.py                    # Gradio interface
├── api.py                    # FastAPI service
├── config.py                # Environment-backed settings
├── rag_pipeline.py          # Retrieval and answer orchestration
├── vector_store.py          # Ingestion, persistence, retrieval, sources
├── requirements.txt         # Core runtime dependencies
├── requirements-openai.txt  # Optional hosted mode dependencies
├── requirements-dev.txt     # Test and development dependencies
├── test_production.py       # Automated production-oriented tests
├── Dockerfile               # Non-root container image
├── docker-compose.yml       # Persistent local deployment
├── .env.example             # Safe configuration template
└── pytest.ini               # Test configuration
```

## Production-readiness boundaries

This project is now production-oriented, but a real production deployment still requires an authenticated user model, tenant isolation, antivirus or content scanning for uploads, OCR for scanned documents, durable object storage, a managed vector database at scale, rate limiting, audit logs, metrics export, tracing, backups, key management, a benchmark of expected questions, and human review for high-risk domains.

The default local answerer is intentionally deterministic and extractive. It is suitable for transparent demonstrations and source inspection. Hosted LLM mode should be evaluated for faithfulness, prompt injection resistance, cost, latency, privacy, and failure recovery before use with sensitive documents.

## Personal assistant layer

The RAG service now includes a personal-work assistant layer. It records conversations, preserves source references, creates recruiter or portfolio drafts, plans actions, and records approvals and audit events. The assistant does not execute a file change or external action merely because a prompt asks for it.

Ask a source-grounded assistant question:

```bash
curl -X POST http://127.0.0.1:8000/assistant/query \\
  -H "Content-Type: application/json" \\
  -d '{"prompt":"What are my strongest machine-learning projects?"}'
```

Create a draft for review:

```bash
curl -X POST http://127.0.0.1:8000/assistant/draft \\
  -H "Content-Type: application/json" \\
  -d '{"instruction":"Draft a concise recruiter response for a junior ML Engineer role."}'
```

Plan an action without executing it:

```bash
curl -X POST http://127.0.0.1:8000/assistant/actions/plan \\
  -H "Content-Type: application/json" \\
  -d '{"action_type":"edit_file","payload":{"path":"README.md"},"reason":"Add the assistant architecture section."}'
```

The response contains an approval ID and explicitly states that no action has been executed. The approval and cancellation endpoints record the decision. An execution adapter must still be deliberately implemented for each action type; unknown actions are never executed.

## Approved project-folder knowledge

The assistant can index local project folders only after a folder-approval request is accepted. This prevents a prompt or uploaded document from silently expanding its access scope.

```bash
curl -X POST http://127.0.0.1:8000/workspace/roots/request \\
  -H "Content-Type: application/json" \\
  -d '{"root":"D:/rag-qa-system","label":"RAG project"}'
```

After reviewing the returned approval request, approve it explicitly:

```bash
curl -X POST http://127.0.0.1:8000/workspace/roots/<approval_id>/approve
```

Then index the approved folder:

```bash
curl -X POST http://127.0.0.1:8000/workspace/index \\
  -H "Content-Type: application/json" \\
  -d '{"root":"D:/rag-qa-system"}'
```

The indexer ignores virtual environments, Git internals, dependency directories, generated storage, uploads, and build folders. It reads only a configured set of text-oriented extensions and stores relative source paths for citations.

## Laptop assistant interface

Run the assistant-facing Gradio application separately from the document upload interface:

```bash
python assistant_app.py
```

Open `http://127.0.0.1:7861`. The interface provides an Ask tab for source-grounded questions, a Draft tab for recruiter and portfolio drafts, an Action Approval tab that creates approval requests without executing them, and a Folder Access tab that requests explicit project-folder approval.

The laptop UI is intentionally a local web interface in this stage. It can later be wrapped in a Windows desktop shell or paired with a phone client while continuing to use the same FastAPI assistant core.

## Optional voice interface

Voice is an optional layer around the same assistant core. Install free/local voice dependencies:

```bash
pip install -r requirements-voice.txt
```

The API exposes:

| Endpoint | Purpose |
|---|---|
| `POST /voice/transcribe` | Convert an uploaded audio file into text with local `faster-whisper`. |
| `POST /voice/query` | Transcribe audio and send the transcript to the source-grounded assistant. |
| `POST /voice/speak` | Generate a local WAV response with `pyttsx3`. |

Voice components are optional because speech models can be large and hardware-dependent. The text assistant and approval system work without them.
