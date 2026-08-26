from __future__ import annotations

import json
import os
import uuid

import gradio as gr

from assistant_core import AssistantStore, PersonalAssistant
from config import settings
from rag_pipeline import RAGQASystem
from voice import VoiceUnavailable, synthesize_speech, transcribe_audio
from workspace import WorkspaceManager


rag = RAGQASystem(str(settings.store_dir), min_relevance_score=settings.min_relevance_score)
store = AssistantStore(str(settings.store_dir / "assistant.sqlite3"))
assistant = PersonalAssistant(rag, store)
workspace = WorkspaceManager(str(settings.store_dir / "workspaces.json"))

MAX_DISPLAY_SOURCES = 2
MAX_SOURCE_EXCERPT = 180

CSS = """
:root { --brand: #10a37f; --ink: #202123; --muted: #6b7280; --panel: #f7f7f8; }
body { background: #ffffff; }
.gradio-container { max-width: 1500px !important; padding: 0 !important; }
#shell { min-height: 100vh; }
#sidebar { background: #f7f7f8; border-right: 1px solid #e5e7eb; padding: 18px 14px; }
#brand { font-size: 18px; font-weight: 700; color: var(--ink); margin: 5px 4px 18px; }
#brand span { color: var(--brand); }
#new-chat { border: 1px solid #d1d5db; border-radius: 8px; background: #fff; }
#conversation-list { color: #4b5563; font-size: 13px; }
#main { padding: 0 0 16px; }
#topbar { border-bottom: 1px solid #ececec; padding: 13px 24px 10px; }
#model-label { color: #374151; font-weight: 600; }
#chat { padding: 20px 7vw 0; min-height: 620px; }
#composer-wrap { padding: 14px 7vw 18px; background: linear-gradient(transparent, #fff 22%); }
#composer { border: 1px solid #d1d5db; border-radius: 14px; box-shadow: 0 2px 12px rgba(0,0,0,.06); padding: 7px; }
#send { border-radius: 10px; background: var(--brand); color: white; }
#voice-send { border-radius: 10px; }
#sources { margin: 8px 7vw 0; border-radius: 10px; background: #f8fafc; border: 1px solid #e5e7eb; padding: 10px 14px; }
#status { color: var(--muted); font-size: 12px; text-align: center; }
.drawer { margin: 0 7vw; }
@media (max-width: 900px) { #sidebar { display: none; } #chat, #composer-wrap { padding-left: 18px; padding-right: 18px; } #sources { margin-left: 18px; margin-right: 18px; } }
"""


def sources_markdown(result: dict) -> str:
    sources = result.get("sources", [])[:MAX_DISPLAY_SOURCES]
    if not sources:
        return "**Sources**\n\nNo matching source passages found."

    lines = ["**Sources used (top 2)**"]
    for index, source in enumerate(sources, start=1):
        excerpt = " ".join(str(source.get("text", "")).split())[:MAX_SOURCE_EXCERPT].rstrip(" ,;:")
        citation = (
            f"{index}. `{source.get('source', 'unknown')}` · "
            f"page {source.get('page', '?')} · relevance `{source.get('score', 0):.4f}`"
        )
        if excerpt:
            citation += f"\n   > {excerpt}…"
        lines.append(citation)
    return "\n".join(lines)


def answer_message(message, history, conversation_id):
    history = history or []
    if not message or not message.strip():
        return history, conversation_id or "", "", ""
    result = assistant.query(message.strip(), conversation_id or None)
    history = history + [[message.strip(), result["answer"]]]
    status = f"{'Grounded answer' if result.get('grounded') else 'No matching evidence'} · {result.get('latency_ms', 0)} ms"
    return history, result["conversation_id"], sources_markdown(result), status


def new_conversation():
    return [], "", "", "Ready for a new conversation."


def voice_message(audio_path, history, conversation_id):
    if not audio_path:
        return history or [], conversation_id or "", "", "Record or upload audio first.", None
    try:
        transcript = transcribe_audio(audio_path)
        result = assistant.query(transcript, conversation_id or None)
        history = (history or []) + [[transcript, result["answer"]]]
        spoken_audio = None
        try:
            spoken_path = settings.store_dir / "voice" / f"{uuid.uuid4().hex}.wav"
            spoken_audio = synthesize_speech(result["answer"], str(spoken_path))
        except VoiceUnavailable:
            pass
        status = f"Voice query · {'grounded' if result.get('grounded') else 'no matching evidence'} · {result.get('latency_ms', 0)} ms"
        return history, result["conversation_id"], sources_markdown(result), status, spoken_audio
    except VoiceUnavailable as exc:
        return history or [], conversation_id or "", "", f"Voice is optional: {exc}", None
    except Exception as exc:
        return history or [], conversation_id or "", "", f"Voice error: {exc}", None


def create_draft(instruction, context):
    if not instruction or not instruction.strip():
        return "Enter a drafting instruction."
    return json.dumps(assistant.draft(instruction.strip(), context or ""), indent=2, default=str)


def plan_action(action_type, payload, reason):
    try:
        parsed = json.loads(payload or "{}")
    except json.JSONDecodeError as exc:
        return f"Invalid JSON payload: {exc}"
    return json.dumps(assistant.plan_action(action_type, parsed, reason), indent=2, default=str)


def decide_action(approval_id, decision):
    if not approval_id or not approval_id.strip():
        return "Enter an approval ID."
    try:
        result = assistant.approve_action(approval_id.strip()) if decision == "approved" else assistant.cancel_action(approval_id.strip())
        return json.dumps(result, indent=2, default=str)
    except ValueError as exc:
        return f"Approval error: {exc}"


def request_workspace(root, label):
    return json.dumps(
        assistant.plan_action(
            "approve_workspace_root",
            {"root": root, "label": label},
            "Approve this folder for personal-work indexing.",
        ),
        indent=2,
    )


with gr.Blocks(title="Umer Work Assistant") as demo:
    conversation_id = gr.Textbox(visible=False)
    with gr.Row(elem_id="shell"):
        with gr.Column(scale=1, min_width=230, elem_id="sidebar"):
            gr.Markdown("Umer <span>Work Assistant</span>", elem_id="brand")
            new_chat = gr.Button("＋  New chat", elem_id="new-chat")
            gr.Markdown("### Your workspace", elem_id="conversation-list")
            gr.Markdown("RAG knowledge\n\nVoice ready\n\nApproval protected", elem_id="conversation-list")
            gr.Markdown("\n**Connected context**\n\nGitHub · Portfolio · FlyRank\n\nGmail · Google Workspace", elem_id="conversation-list")
            gr.Markdown("\n_Read-only by default. Every action needs your approval._", elem_id="status")

        with gr.Column(scale=5, elem_id="main"):
            with gr.Row(elem_id="topbar"):
                gr.Markdown("**Umer Work Assistant** · Personal knowledge and project copilot", elem_id="model-label")
                gr.Markdown("Local mode · Concise source-grounded answers · Approval protected", elem_id="status")

            chatbot = gr.Chatbot(height=620, show_label=False, elem_id="chat")
            sources = gr.Markdown("**Sources**\n\nAsk a question about your indexed work.", elem_id="sources")
            status = gr.Markdown("Ready", elem_id="status")

            with gr.Column(elem_id="composer-wrap"):
                with gr.Row(elem_id="composer"):
                    message = gr.Textbox(show_label=False, placeholder="Message Umer Work Assistant…", lines=2, scale=8)
                    send = gr.Button("Send", elem_id="send", scale=1)
                with gr.Row():
                    audio = gr.Audio(show_label=False, sources=["microphone", "upload"], type="filepath", scale=5)
                    voice_send = gr.Button("🎙 Voice", elem_id="voice-send", scale=1)
                gr.Markdown("Enter to send · Voice is optional · No action runs without approval", elem_id="status")

            with gr.Accordion("Draft a professional message", open=False, elem_id="drawer"):
                draft_instruction = gr.Textbox(label="What should I draft?", placeholder="Draft a concise recruiter response for an ML Engineer role.", lines=2)
                draft_context = gr.Textbox(label="Additional approved context", lines=3)
                draft_button = gr.Button("Create draft for review")
                draft_output = gr.Code(language="json", label="Draft and sources")
                draft_button.click(create_draft, inputs=[draft_instruction, draft_context], outputs=draft_output)

            with gr.Accordion("Action approval center", open=False, elem_id="drawer"):
                gr.Markdown("Plan an action first. Planning never executes the action.")
                action_type = gr.Textbox(label="Action type", placeholder="edit_file")
                action_payload = gr.Code(label="Payload JSON", value='{"path":"README.md"}', language="json")
                action_reason = gr.Textbox(label="Reason", lines=2)
                plan_button = gr.Button("Plan action")
                plan_output = gr.Code(language="json", label="Approval request")
                plan_button.click(plan_action, inputs=[action_type, action_payload, action_reason], outputs=plan_output)
                approval_id = gr.Textbox(label="Approval ID")
                with gr.Row():
                    approve_button = gr.Button("Approve", variant="primary")
                    cancel_button = gr.Button("Cancel")
                decision_output = gr.Code(language="json", label="Decision")
                approve_button.click(lambda value: decide_action(value, "approved"), inputs=approval_id, outputs=decision_output)
                cancel_button.click(lambda value: decide_action(value, "cancelled"), inputs=approval_id, outputs=decision_output)

            with gr.Accordion("Approve a project folder", open=False, elem_id="drawer"):
                folder_root = gr.Textbox(label="Folder path", placeholder="D:/rag-qa-system")
                folder_label = gr.Textbox(label="Label", placeholder="RAG project")
                folder_request_button = gr.Button("Request folder approval")
                folder_output = gr.Code(language="json", label="Folder approval request")
                folder_request_button.click(request_workspace, inputs=[folder_root, folder_label], outputs=folder_output)

    send.click(answer_message, inputs=[message, chatbot, conversation_id], outputs=[chatbot, conversation_id, sources, status])
    message.submit(answer_message, inputs=[message, chatbot, conversation_id], outputs=[chatbot, conversation_id, sources, status])
    voice_send.click(voice_message, inputs=[audio, chatbot, conversation_id], outputs=[chatbot, conversation_id, sources, status, audio])
    new_chat.click(new_conversation, outputs=[chatbot, conversation_id, sources, status])


if __name__ == "__main__":
    demo.launch(server_name=settings.host, server_port=int(os.getenv("ASSISTANT_PORT", "7861")), share=False, css=CSS)
