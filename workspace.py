from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Iterable

from langchain_core.documents import Document


DEFAULT_EXTENSIONS = {".md", ".txt", ".py", ".js", ".ts", ".tsx", ".jsx", ".json", ".html", ".css", ".yml", ".yaml", ".ipynb"}
DEFAULT_IGNORES = {".git", ".venv", "venv", "node_modules", "__pycache__", "storage", "uploads", "dist", "build"}


class WorkspaceManager:
    """Manage explicitly approved local folders and turn text files into RAG documents."""

    def __init__(self, registry_path: str = "./storage/workspaces.json"):
        self.registry_path = Path(registry_path)
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        self.roots: dict[str, dict] = self._load()

    def _load(self):
        if not self.registry_path.exists():
            return {}
        try:
            return json.loads(self.registry_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}

    def _save(self):
        temp = self.registry_path.with_suffix(".tmp")
        temp.write_text(json.dumps(self.roots, indent=2), encoding="utf-8")
        temp.replace(self.registry_path)

    def validate_root(self, root: str) -> Path:
        path = Path(root).expanduser().resolve()
        if not path.exists() or not path.is_dir():
            raise ValueError("The approved workspace must be an existing directory.")
        return path

    def add_root(self, root: str, label: str | None = None) -> dict:
        path = self.validate_root(root)
        key = str(path)
        self.roots[key] = {"path": key, "label": label or path.name, "approved": True}
        self._save()
        return self.roots[key]

    def remove_root(self, root: str) -> bool:
        path = str(self.validate_root(root))
        removed = self.roots.pop(path, None) is not None
        if removed:
            self._save()
        return removed

    def list_roots(self):
        return list(self.roots.values())

    def iter_files(self, root: str, extensions: Iterable[str] | None = None):
        approved = str(self.validate_root(root))
        if approved not in self.roots:
            raise PermissionError("This workspace has not been approved.")
        allowed = set(extensions or DEFAULT_EXTENSIONS)
        for path in Path(approved).rglob("*"):
            if not path.is_file() or path.suffix.lower() not in allowed:
                continue
            if any(part in DEFAULT_IGNORES for part in path.parts):
                continue
            yield path

    def to_documents(self, root: str, max_file_bytes: int = 500_000):
        documents: list[Document] = []
        for path in self.iter_files(root):
            try:
                if path.stat().st_size > max_file_bytes:
                    continue
                text = path.read_text(encoding="utf-8", errors="ignore").strip()
                if not text:
                    continue
                relative = str(path.relative_to(Path(root).resolve()))
                documents.append(
                    Document(
                        page_content=text[:1_000_000],
                        metadata={"source": f"workspace:{Path(root).name}/{relative}", "path": relative},
                    )
                )
            except (OSError, UnicodeError):
                continue
        return documents
