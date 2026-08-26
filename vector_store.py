from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Iterable

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document


class PersistentHybridVectorStore:
    """Persistent local TF-IDF vector store for a production-oriented prototype."""

    def __init__(self, persist_path: str):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.persist_path = Path(persist_path)
        self.persist_path.parent.mkdir(parents=True, exist_ok=True)
        self.tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.documents: list[Document] = []
        self._vectors = None
        self._lock = threading.RLock()
        self._load()
        self._refit()

    def _load(self) -> None:
        if not self.persist_path.exists():
            return
        try:
            payload = json.loads(self.persist_path.read_text(encoding="utf-8"))
            self.documents = [
                Document(page_content=item["text"], metadata=item.get("metadata", {}))
                for item in payload.get("documents", [])
                if item.get("text", "").strip()
            ]
        except (OSError, json.JSONDecodeError, KeyError, TypeError):
            self.documents = []

    def _persist(self) -> None:
        payload = {
            "version": 1,
            "documents": [
                {"text": doc.page_content, "metadata": doc.metadata}
                for doc in self.documents
            ],
        }
        temporary = self.persist_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(self.persist_path)

    def _refit(self) -> None:
        if not self.documents:
            self._vectors = None
            return
        self._vectors = self.tfidf.fit_transform([doc.page_content for doc in self.documents])

    def add_documents(self, documents: Iterable[Document], replace_source: str | None = None) -> int:
        incoming = list(documents)
        with self._lock:
            if replace_source:
                self.documents = [
                    doc for doc in self.documents
                    if doc.metadata.get("source") != replace_source
                ]
            self.documents.extend(incoming)
            self._refit()
            self._persist()
        return len(incoming)

    def similarity_search_with_score(
        self,
        query: str,
        k: int = 4,
        source: str | None = None,
    ) -> list[tuple[Document, float]]:
        with self._lock:
            if not self.documents or self._vectors is None or not query.strip():
                return []
            from sklearn.metrics.pairwise import cosine_similarity

            query_vector = self.tfidf.transform([query])
            scores = cosine_similarity(query_vector, self._vectors)[0]
            ranked = scores.argsort()[::-1]
            results: list[tuple[Document, float]] = []
            for index in ranked:
                document = self.documents[index]
                if source and document.metadata.get("source") != source:
                    continue
                score = float(scores[index])
                if score > 0:
                    results.append((document, score))
                if len(results) >= k:
                    break
            return results

    def count(self) -> int:
        with self._lock:
            return len(self.documents)

    def sources(self) -> list[dict[str, object]]:
        with self._lock:
            grouped: dict[str, dict[str, object]] = {}
            for doc in self.documents:
                source = str(doc.metadata.get("source", "unknown"))
                entry = grouped.setdefault(source, {"source": source, "chunks": 0, "pages": set()})
                entry["chunks"] = int(entry["chunks"]) + 1
                pages = entry["pages"]
                if isinstance(pages, set) and doc.metadata.get("page") is not None:
                    pages.add(doc.metadata["page"])
            return [
                {"source": key, "chunks": value["chunks"], "pages": sorted(value["pages"])}
                for key, value in sorted(grouped.items())
            ]

    def delete_source(self, source: str) -> int:
        with self._lock:
            before = len(self.documents)
            self.documents = [doc for doc in self.documents if doc.metadata.get("source") != source]
            deleted = before - len(self.documents)
            if deleted:
                self._refit()
                self._persist()
            return deleted


class RAGVectorStore:
    """PDF ingestion, persistence, retrieval, and optional OpenAI/Chroma support."""

    def __init__(self, persist_dir: str | None = None, settings=None):
        self.persist_dir = Path(persist_dir or os.getenv("RAG_STORE_DIR", "./storage"))
        self.use_openai = os.getenv("USE_OPENAI", "0").lower() in {"1", "true", "yes"}
        self.openai_embedding_model = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")

        if self.use_openai:
            if not os.getenv("OPENAI_API_KEY"):
                raise ValueError("OPENAI_API_KEY is missing while USE_OPENAI is enabled.")
            from langchain_community.vectorstores import Chroma
            from langchain_openai import OpenAIEmbeddings

            self._embeddings = OpenAIEmbeddings(model=self.openai_embedding_model)
            self.vectorstore = Chroma(
                collection_name="rag_collection",
                persist_directory=str(self.persist_dir / "chroma"),
                embedding_function=self._embeddings,
            )
            self._local_store = None
        else:
            self._local_store = PersistentHybridVectorStore(str(self.persist_dir / "local_store.json"))
            self.vectorstore = self

    def add_documents(self, documents: Iterable[Document]) -> int:
        if self._local_store is None:
            documents = list(documents)
            self.vectorstore.add_documents(documents)
            return len(documents)
        return self._local_store.add_documents(documents)

    def add_pdf(self, pdf_path: str, source_name: str | None = None) -> int:
        path = Path(pdf_path)
        if not path.exists() or path.suffix.lower() != ".pdf":
            raise ValueError("Please provide an existing PDF file.")

        display_name = source_name or path.name
        loader_docs = PyPDFLoader(str(path)).load()
        chunks: list[Document] = []
        chunk_size = 800
        overlap = 120
        for page_number, source_doc in enumerate(loader_docs, start=1):
            text = (source_doc.page_content or "").strip()
            if not text:
                continue
            start = 0
            chunk_index = 0
            while start < len(text):
                end = min(start + chunk_size, len(text))
                if end < len(text):
                    boundary = text.rfind(" ", start + 500, end)
                    if boundary > start:
                        end = boundary
                chunk_text = text[start:end].strip()
                if chunk_text:
                    chunks.append(
                        Document(
                            page_content=chunk_text,
                            metadata={
                                "source": display_name,
                                "page": page_number,
                                "chunk": chunk_index,
                            },
                        )
                    )
                    chunk_index += 1
                if end >= len(text):
                    break
                start = max(start + 1, end - overlap)

        if not chunks:
            raise ValueError("The PDF did not contain extractable text. OCR is required for scanned PDFs.")

        if self._local_store is not None:
            return self._local_store.add_documents(chunks, replace_source=display_name)

        self.vectorstore.add_documents(
            [doc.page_content for doc in chunks],
            metadatas=[doc.metadata for doc in chunks],
            ids=[f"{display_name}:{doc.metadata['page']}:{doc.metadata['chunk']}" for doc in chunks],
        )
        return len(chunks)

    def search(
        self,
        query: str,
        k: int = 4,
        source: str | None = None,
    ) -> list[tuple[Document, float]]:
        if self._local_store is not None:
            return self._local_store.similarity_search_with_score(query, k, source=source)
        if source:
            return self.vectorstore.similarity_search_with_relevance_scores(
                query,
                k=k,
                filter={"source": source},
            )
        return self.vectorstore.similarity_search_with_relevance_scores(query, k=k)

    def document_count(self) -> int:
        if self._local_store is not None:
            return self._local_store.count()
        return self.vectorstore._collection.count()

    def sources(self) -> list[dict[str, object]]:
        if self._local_store is not None:
            return self._local_store.sources()
        grouped: dict[str, dict[str, object]] = {}
        for item in self.vectorstore.get(include=["metadatas"])["metadatas"]:
            source = str(item.get("source", "unknown"))
            entry = grouped.setdefault(source, {"source": source, "chunks": 0, "pages": set()})
            entry["chunks"] = int(entry["chunks"]) + 1
            if item.get("page") is not None:
                entry["pages"].add(item["page"])
        return [
            {"source": key, "chunks": value["chunks"], "pages": sorted(value["pages"])}
            for key, value in sorted(grouped.items())
        ]

    def delete_source(self, source: str) -> int:
        if self._local_store is not None:
            return self._local_store.delete_source(source)
        ids = self.vectorstore.get(where={"source": source})["ids"]
        if ids:
            self.vectorstore.delete(ids)
        return len(ids)
