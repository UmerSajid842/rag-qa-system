from __future__ import annotations

import json
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Any

from rag_pipeline import RAGQASystem


class AssistantStore:
    def __init__(self, database_path: str = "./storage/assistant.sqlite3"):
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self):
        connection = sqlite3.connect(self.database_path)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize(self):
        with self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    created_at REAL NOT NULL,
                    title TEXT NOT NULL DEFAULT 'Assistant conversation'
                );
                CREATE TABLE IF NOT EXISTS messages (
                    id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS approvals (
                    id TEXT PRIMARY KEY,
                    action_type TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    decided_at REAL
                );
                CREATE TABLE IF NOT EXISTS audit_events (
                    id TEXT PRIMARY KEY,
                    event_type TEXT NOT NULL,
                    detail_json TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                """
            )

    def log(self, event_type: str, detail: dict[str, Any]):
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO audit_events VALUES (?, ?, ?, ?)",
                (uuid.uuid4().hex, event_type, json.dumps(detail, default=str), time.time()),
            )

    def message(self, conversation_id: str, role: str, content: str, metadata: dict[str, Any] | None = None):
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO messages VALUES (?, ?, ?, ?, ?, ?)",
                (uuid.uuid4().hex, conversation_id, role, content, json.dumps(metadata or {}, default=str), time.time()),
            )

    def approval(self, action_type: str, payload: dict[str, Any]) -> str:
        approval_id = uuid.uuid4().hex
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO approvals VALUES (?, ?, ?, ?, ?, ?)",
                (approval_id, action_type, json.dumps(payload, default=str), "pending", time.time(), None),
            )
        self.log("approval_requested", {"approval_id": approval_id, "action_type": action_type})
        return approval_id

    def get_approval(self, approval_id: str):
        with self._connect() as connection:
            row = connection.execute("SELECT * FROM approvals WHERE id = ?", (approval_id,)).fetchone()
        if not row:
            return None
        item = dict(row)
        item["payload"] = json.loads(item.pop("payload_json"))
        return item

    def decide(self, approval_id: str, decision: str):
        if decision not in {"approved", "cancelled"}:
            raise ValueError("Decision must be approved or cancelled.")
        with self._connect() as connection:
            cursor = connection.execute(
                "UPDATE approvals SET status = ?, decided_at = ? WHERE id = ? AND status = 'pending'",
                (decision, time.time(), approval_id),
            )
        if cursor.rowcount == 0:
            raise ValueError("Approval does not exist or is no longer pending.")
        self.log("approval_decided", {"approval_id": approval_id, "decision": decision})
        return self.get_approval(approval_id)

    def recent_audit(self, limit: int = 50):
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM audit_events ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [
            {**dict(row), "detail": json.loads(row["detail_json"])}
            for row in rows
        ]


class PersonalAssistant:
    def __init__(self, rag: RAGQASystem, store: AssistantStore):
        self.rag = rag
        self.store = store

    def query(
        self,
        prompt: str,
        conversation_id: str | None = None,
        top_k: int = 4,
        source: str | None = None,
    ):
        conversation_id = conversation_id or uuid.uuid4().hex
        self.store.message(conversation_id, "user", prompt)
        result = self.rag.query(prompt, k=top_k, source=source)
        result["conversation_id"] = conversation_id
        self.store.message(
            conversation_id,
            "assistant",
            result["answer"],
            {
                "sources": result.get("sources", []),
                "confidence": result.get("confidence", "none"),
            },
        )
        self.store.log(
            "assistant_query",
            {
                "conversation_id": conversation_id,
                "grounded": result.get("grounded", False),
                "confidence": result.get("confidence", "none"),
            },
        )
        return result

    def record_feedback(self, conversation_id: str, rating: str, comment: str = ""):
        if rating not in {"helpful", "not_helpful"}:
            raise ValueError("Rating must be helpful or not_helpful.")
        if not conversation_id or not conversation_id.strip():
            raise ValueError("Conversation ID is required.")
        payload = {
            "conversation_id": conversation_id.strip(),
            "rating": rating,
            "comment": (comment or "").strip()[:1000],
        }
        self.store.log("answer_feedback", payload)
        return {"status": "recorded", **payload}

    def draft(self, instruction: str, context: str = ""):
        prompt = f"Drafting request: {instruction}\nApproved context:\n{context}".strip()
        result = self.rag.query(prompt, k=4)
        draft_id = self.store.approval("draft_review", {"instruction": instruction, "draft": result["answer"], "sources": result.get("sources", [])})
        return {"draft_id": draft_id, "draft": result["answer"], "sources": result.get("sources", [])}

    def plan_action(self, action_type: str, payload: dict[str, Any], reason: str):
        approval_id = self.store.approval(action_type, {"payload": payload, "reason": reason})
        return {
            "approval_id": approval_id,
            "status": "pending",
            "action_type": action_type,
            "payload": payload,
            "reason": reason,
            "message": "No action has been executed. Explicit approval is required.",
        }

    def approve_action(self, approval_id: str):
        approval = self.store.decide(approval_id, "approved")
        return {
            "approval_id": approval_id,
            "status": "approved",
            "message": "Approval recorded. An execution adapter must still perform the action explicitly.",
            "action_type": approval["action_type"],
        }

    def cancel_action(self, approval_id: str):
        approval = self.store.decide(approval_id, "cancelled")
        return {"approval_id": approval_id, "status": "cancelled", "action_type": approval["action_type"]}
