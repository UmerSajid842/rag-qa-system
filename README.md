# PDF Question Answering with Retrieval-Augmented Generation

An end-to-end **Retrieval-Augmented Generation (RAG)** application for asking questions about PDF documents. The project combines document processing, semantic retrieval, vector storage, language-model response generation, an interactive Gradio interface, and FastAPI endpoints.

## What I built

I built a modular RAG system that extracts text from uploaded PDFs, splits the text into searchable chunks, creates or loads embeddings, stores those vectors in ChromaDB, retrieves relevant context for a user question, and returns an answer together with source information. The application supports both a Gradio interface for interactive use and FastAPI endpoints for programmatic access.

The project also separates the core RAG pipeline, vector-store operations, metrics, API layer, and configuration. It includes a local model path for low-cost experimentation and an optional hosted-model path for higher-quality responses. The implementation is intended as an applied GenAI prototype and learning project; the current repository does not claim production deployment or independently validated enterprise performance.

## Technical contributions

| Area | Contribution |
|---|---|
| Document processing | PDF upload, text extraction, chunking, and indexing workflow. |
| Retrieval | Semantic search over ChromaDB with configurable top-k context retrieval. |
| Generation | Local Hugging Face option and optional hosted LLM configuration. |
| Interfaces | Gradio web interface plus FastAPI REST endpoints. |
| Engineering structure | Separate application, RAG pipeline, vector store, metrics, configuration, and documentation modules. |
| Reliability | Input validation, error handling, troubleshooting guidance, and source display. |
| Iteration | Improved context retrieval, noise filtering, table-of-contents handling, metadata filtering, and answer validation in the v2 pipeline. |

## Features

- Upload and index PDF documents.
- Split extracted text into overlapping chunks.
- Store embeddings in a persistent ChromaDB vector store.
- Retrieve relevant passages for a user question.
- Generate an answer from retrieved context.
- Display source information with the response.
- Use a local Hugging Face path or an optional hosted-model path.
- Access the system through a Gradio web interface or FastAPI REST API.

## Architecture

```text
PDF upload
   ↓
Text extraction with PyPDF2 / document loader
   ↓
Chunking with a recursive text splitter
   ↓
Embeddings
   ├── Local lightweight embedding path
   └── Optional hosted embedding path
   ↓
ChromaDB vector storage
   ↓
User question
   ↓
Similarity search with configurable top-k
   ↓
Context assembly
   ↓
Local or hosted question-answering model
   ↓
Answer plus source information
```

## Quick start

### Prerequisites

- Python 3.8 or newer.
- Approximately 4 GB RAM recommended for local experimentation.
- Additional disk space for downloaded models and the vector database.

### Installation

```bash
git clone https://github.com/UmerSajid842/rag-qa-system
cd rag-qa-system
python -m venv venv
source venv/bin/activate  # Windows: venv\\Scripts\\activate
pip install -r requirements.txt
```

For local Hugging Face mode, install the model dependencies if they are not already included in the environment:

```bash
pip install transformers torch
```

### Configuration

```bash
cp .env.example .env
```

Use the local configuration path first. If you enable a hosted provider, place a real key only in the local `.env` file and never commit it:

```env
USE_OPENAI=0
```

The value shown in `.env.example` is a placeholder only.

### Run the interface

```bash
python app.py
```

Then open the local Gradio address shown in the terminal. Upload a PDF, index it, enter a question, and inspect both the answer and its retrieved sources.

### Use the REST API

Upload a PDF:

```bash
curl -X POST "http://localhost:8000/upload" \\
  -F "file=@document.pdf"
```

Query the indexed content:

```bash
curl -X POST "http://localhost:8000/query" \\
  -H "Content-Type: application/json" \\
  -d '{"question": "What is machine learning?"}'
```

### Use the Python API

```python
from rag_pipeline import RAGQASystem

rag = RAGQASystem()
chunks = rag.add_document("mybook.pdf")
print(f"Indexed {chunks} chunks")

result = rag.query("What is deep learning?")
print(result["answer"])
print(f"Sources: {len(result['sources'])}")
```

## Project structure

```text
rag-qa-system/
├── app.py                  # Gradio web interface
├── api.py                  # FastAPI REST endpoints
├── rag_pipeline.py         # Core RAG orchestration
├── vector_store.py         # ChromaDB and retrieval operations
├── metrics.py              # Evaluation and measurement utilities
├── requirements.txt        # Python dependencies
├── .env.example            # Safe configuration template
├── docs/                   # Setup, usage, and architecture notes
├── screenshots/            # Interface and example-output images
└── README.md
```

## Evaluation and limitations

The original project notes include example latency, accuracy, cost, and chunk-count measurements. Those values are environment- and model-specific and should not be treated as general benchmarks without a reproducible evaluation set. A stronger evaluation should report retrieval hit rate or recall, answer faithfulness, answer correctness, latency, and cost separately using a documented set of questions and expected source passages.

This project should be described as an **applied RAG prototype**, not as a production-ready system, unless it has completed deployment, security, load, cost, monitoring, and failure-mode testing. Important limitations include memory overhead for large PDFs, model-loading time in local mode, dependence on provider connectivity in hosted mode, and the possibility of incorrect answers when retrieval returns incomplete or irrelevant context.

## Responsible use

The system can support research-paper exploration, documentation search, technical manuals, reports, and other document-review tasks. It should not be used as an authority for legal, medical, financial, or safety-critical decisions without qualified human verification.

## Future improvements

- Add a reproducible question-and-answer benchmark.
- Measure retrieval recall and answer faithfulness separately.
- Add document-level and chunk-level citation rendering.
- Add multi-document collections and session history.
- Add automated tests for ingestion, retrieval, API validation, and failure cases.
- Add authentication, rate limiting, logging, and secure deployment configuration before public hosting.
- Compare embedding and reranking strategies under the same evaluation protocol.
