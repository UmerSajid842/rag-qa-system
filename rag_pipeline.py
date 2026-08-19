from __future__ import annotations

import os
import re
import time
from typing import Any

from langchain_core.prompts import PromptTemplate

from vector_store import RAGVectorStore


NO_INFORMATION = "I don't have enough information in the uploaded documents to answer that question."


class RAGQASystem:
    def __init__(self, store_dir: str | None = None, min_relevance_score: float | None = None):
        self.vector_store = RAGVectorStore(store_dir)
        self.min_relevance_score = (
            float(min_relevance_score)
            if min_relevance_score is not None
            else float(os.getenv("MIN_RELEVANCE_SCORE", "0.03"))
        )
        self.prompt_template = PromptTemplate(
            input_variables=["context", "question"],
            template=(
                "You are a document question-answering assistant.\n\n"
                "Use only the context below. If the answer is not supported by the context, "
                f"say exactly: {NO_INFORMATION}\n"
                "Keep the answer concise and factual.\n\n"
                "Context:\n{context}\n\nQuestion:\n{question}\n\nAnswer:\n"
            ),
        )
        self.llm = self._load_llm()

    def _use_openai(self) -> bool:
        return os.getenv("USE_OPENAI", "0").lower() in {"1", "true", "yes"}

    def _load_llm(self):
        if self._use_openai():
            from langchain_openai import ChatOpenAI

            return ChatOpenAI(
                model=os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini"),
                temperature=0,
            )
        return LocalChatModel()

    def add_document(self, pdf_path: str, source_name: str | None = None) -> int:
        return self.vector_store.add_pdf(pdf_path, source_name=source_name)

    def document_count(self) -> int:
        return self.vector_store.document_count()

    def list_documents(self) -> list[dict[str, object]]:
        return self.vector_store.sources()

    def delete_document(self, source: str) -> int:
        return self.vector_store.delete_source(source)

    def query(self, question: str, k: int = 4) -> dict[str, Any]:
        started = time.perf_counter()
        question = (question or "").strip()
        if not question:
            raise ValueError("Question cannot be empty.")
        if self.document_count() == 0:
            return self._response(question, "Please upload and index a PDF before asking a question.", [], started, grounded=False)

        results = [
            (doc, score)
            for doc, score in self.vector_store.search(question, k=k)
            if score >= self.min_relevance_score
        ]
        if not results:
            return self._response(question, NO_INFORMATION, [], started, grounded=False)

        context = "\n\n".join(doc.page_content for doc, _ in results)
        prompt = self.prompt_template.format(context=context, question=question)
        result = self.llm.invoke(prompt)
        answer = str(getattr(result, "content", result)).strip()
        sources = [
            {
                "source": doc.metadata.get("source", "unknown"),
                "page": doc.metadata.get("page"),
                "chunk": doc.metadata.get("chunk"),
                "score": round(float(score), 4),
                "text": doc.page_content[:500],
            }
            for doc, score in results
        ]
        return self._response(question, answer, sources, started, grounded=True)

    def _response(self, question, answer, sources, started, grounded):
        return {
            "question": question,
            "answer": answer,
            "sources": sources,
            "grounded": grounded,
            "document_count": self.document_count(),
            "latency_ms": round((time.perf_counter() - started) * 1000, 2),
        }


class LocalChatModel:
    """Deterministic extractive answerer for local demonstrations without API keys."""

    def invoke(self, prompt: str):
        context, question = self._parse_prompt(prompt)
        if not context or not question:
            return NO_INFORMATION

        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity

        sentences = [
            sentence.strip()
            for sentence in re.split(r"(?<=[.!?])\s+|\n+", context)
            if len(sentence.strip()) > 15
        ]
        if not sentences:
            return NO_INFORMATION

        try:
            vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
            sentence_vectors = vectorizer.fit_transform(sentences)
            question_vector = vectorizer.transform([question])
            scores = cosine_similarity(question_vector, sentence_vectors)[0]
            ranked = scores.argsort()[::-1]
            selected = [sentences[index] for index in ranked[:3] if scores[index] > 0]
            return " ".join(selected) if selected else NO_INFORMATION
        except ValueError:
            return NO_INFORMATION

    @staticmethod
    def _parse_prompt(prompt: str) -> tuple[str, str]:
        context_marker = "Context:\n"
        question_marker = "\n\nQuestion:\n"
        if context_marker not in prompt or question_marker not in prompt:
            return "", ""
        context_part = prompt.split(context_marker, 1)[1]
        context, question_part = context_part.split(question_marker, 1)
        question = question_part.split("\n\nAnswer:", 1)[0].strip()
        return context.strip(), question
