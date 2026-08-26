from __future__ import annotations

import json
import os
from pathlib import Path

import gradio as gr

from config import settings
from rag_pipeline import RAGQASystem


rag = RAGQASystem(str(settings.store_dir), min_relevance_score=settings.min_relevance_score)
MAX_DISPLAY_SOURCES = 2
MAX_SOURCE_EXCERPT = 180


def _file_path(file_item) -> str:
    return str(file_item.name if hasattr(file_item, "name") else file_item)


def documents_status() -> str:
    documents = rag.list_documents()
    if not documents:
        return "No documents indexed."
    lines = [f"**{len(documents)} document(s), {rag.document_count()} chunk(s)**"]
    for item in documents:
        pages = ", ".join(str(page) for page in item.get("pages", [])) or "unknown"
        lines.append(f"- `{item['source']}` — {item['chunks']} chunks, pages: {pages}")
    return "\n".join(lines)


def document_choices() -> list[str]:
    return [str(item["source"]) for item in rag.list_documents()]


def upload_and_process(files):
    if not files:
        return "No PDF selected.", documents_status(), gr.update(choices=document_choices()), gr.update(choices=document_choices())
    file_list = files if isinstance(files, list) else [files]
    if len(file_list) > settings.max_files_per_request:
        return (
            f"Too many files. Maximum allowed: {settings.max_files_per_request}.",
            documents_status(),
            gr.update(choices=document_choices()),
            gr.update(choices=document_choices()),
        )

    messages: list[str] = []
    for item in file_list:
        path = Path(_file_path(item))
        if path.suffix.lower() != ".pdf":
            messages.append(f"Skipped {path.name}: only PDF files are supported.")
            continue
        try:
            chunks = rag.add_document(str(path), source_name=path.name)
            messages.append(f"Indexed {path.name}: {chunks} chunks")
        except Exception as exc:
            messages.append(f"Failed {path.name}: {exc}")
    messages.append(f"Knowledge base: {rag.document_count()} chunks")
    choices = document_choices()
    return "\n".join(messages), documents_status(), gr.update(choices=choices), gr.update(choices=choices)


def delete_document(source_name):
    if not source_name:
        return "Select a document first.", documents_status(), gr.update(choices=document_choices(), value=None), gr.update(choices=document_choices())
    try:
        deleted = rag.delete_document(source_name)
        if not deleted:
            return "Document not found.", documents_status(), gr.update(choices=document_choices()), gr.update(choices=document_choices())
        return (
            f"Deleted {source_name}: {deleted} chunks.",
            documents_status(),
            gr.update(choices=document_choices(), value=None),
            gr.update(choices=document_choices()),
        )
    except Exception as exc:
        return f"Delete failed: {exc}", documents_status(), gr.update(choices=document_choices()), gr.update(choices=document_choices())


def refresh_documents():
    choices = document_choices()
    update = gr.update(choices=choices, value=choices[0] if choices else None)
    return update, documents_status(), gr.update(choices=choices, value=None)


def _source_markdown(result: dict) -> str:
    sources = result.get("sources", [])[:MAX_DISPLAY_SOURCES]
    if not sources:
        return "No matching source passages found."

    lines = ["### Source citations"]
    for index, source in enumerate(sources, start=1):
        location = str(source.get("source", "unknown"))
        if source.get("page") is not None:
            location += f", page {source['page']}"
        excerpt = " ".join(str(source.get("text", "")).split())[:MAX_SOURCE_EXCERPT].rstrip(" ,;:")
        citation = f"{index}. **{location}** · relevance `{source.get('score', 0):.4f}`"
        if excerpt:
            citation += f"\n   > {excerpt}…"
        lines.append(citation)
    return "\n".join(lines)


def answer_question(question, source_name=None):
    try:
        result = rag.query(question, k=settings.default_top_k, source=source_name or None)
    except Exception as exc:
        return f"### Error\n\n{exc}"

    grounding = "grounded" if result.get("grounded") else "not grounded in a matching passage"
    answer = result.get("answer", "")
    sources = _source_markdown(result)
    return (
        f"### Answer ({grounding})\n\n{answer}\n\n"
        f"_Latency: {result.get('latency_ms', 0)} ms · Indexed chunks: {result.get('document_count', 0)}_\n\n"
        f"{sources}"
    )


def export_result(question, source_name=None):
    if not question or not question.strip():
        return "Enter a question before exporting."
    try:
        result = rag.query(question, k=settings.default_top_k, source=source_name or None)
        return json.dumps(result, indent=2, default=str)
    except Exception as exc:
        return json.dumps({"error": str(exc)}, indent=2)


with gr.Blocks(title="RAG Document Q&A") as demo:
    gr.Markdown("# Document Question Answering")
    gr.Markdown("Upload a PDF and ask a question. The system returns a concise answer followed by compact source citations.")

    with gr.Row():
        with gr.Column():
            file_input = gr.File(label="PDF documents", file_count="multiple", file_types=[".pdf"], type="filepath")
            upload_button = gr.Button("Upload and index", variant="primary")
            upload_status = gr.Textbox(label="Indexing status", lines=5)
            document_list = gr.Markdown(documents_status())
            document_select = gr.Dropdown(label="Document to delete", choices=document_choices(), allow_custom_value=False)
            source_filter = gr.Dropdown(label="Search within document (optional)", choices=document_choices(), allow_custom_value=False)
            delete_button = gr.Button("Delete selected document", variant="stop")
            delete_status = gr.Textbox(label="Delete status")
            refresh_button = gr.Button("Refresh documents")

            upload_button.click(upload_and_process, inputs=file_input, outputs=[upload_status, document_list, document_select, source_filter])
            delete_button.click(delete_document, inputs=document_select, outputs=[delete_status, document_list, document_select, source_filter])
            refresh_button.click(refresh_documents, outputs=[document_select, document_list, source_filter])

        with gr.Column():
            question_input = gr.Textbox(label="Question", placeholder="Ask something about the uploaded documents...", lines=3)
            ask_button = gr.Button("Ask question", variant="primary")
            answer_output = gr.Markdown()
            ask_button.click(answer_question, inputs=[question_input, source_filter], outputs=answer_output)
            question_input.submit(answer_question, inputs=[question_input, source_filter], outputs=answer_output)
            export_button = gr.Button("Export JSON result")
            json_output = gr.Code(language="json", label="Copyable JSON result")
            export_button.click(export_result, inputs=[question_input, source_filter], outputs=json_output)


if __name__ == "__main__":
    demo.launch(server_name=settings.host, server_port=int(os.getenv("GRADIO_SERVER_PORT", "7860")), share=False)
