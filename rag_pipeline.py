from __future__ import annotations

import os
import re
import time
from typing import Any

from langchain_core.prompts import PromptTemplate

from vector_store import RAGVectorStore

NO_INFORMATION = "I don't have enough information in the uploaded documents to answer that question."
MAX_ANSWER_SENTENCES = 2
MAX_ANSWER_WORDS = 40
MAX_CONTEXT_RESULTS = 2
MAX_SOURCE_CHARS = 280


def _normalize_whitespace(value: object) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def _normalized_for_match(value: object) -> str:
    return re.sub(r"[^a-z0-9 ]+", " ", _normalize_whitespace(value).lower()).strip()


def _compact_source(text: str, max_chars: int = MAX_SOURCE_CHARS) -> str:
    normalized = _normalize_whitespace(text)
    if len(normalized) <= max_chars:
        return normalized
    boundary = normalized.rfind(" ", 0, max_chars)
    return normalized[: boundary if boundary > 0 else max_chars].rstrip(" ,;:") + "…"


def _compact_answer(answer: str, max_sentences: int = MAX_ANSWER_SENTENCES, max_words: int = MAX_ANSWER_WORDS) -> str:
    normalized = _normalize_whitespace(answer)
    if not normalized or normalized == NO_INFORMATION:
        return normalized

    normalized = re.sub(r"^(?:answer|response):\s*", "", normalized, flags=re.IGNORECASE)
    sentence_parts = [
        part.strip()
        for part in re.findall(r"[^.!?]+(?:[.!?]|$)", normalized)
        if part.strip()
    ]
    selected: list[str] = []
    word_count = 0
    for sentence in sentence_parts:
        sentence_words = len(sentence.split())
        if selected and word_count + sentence_words > max_words:
            break
        selected.append(sentence)
        word_count += sentence_words
        if len(selected) >= max_sentences:
            break

    compact = _normalize_whitespace(" ".join(selected) or normalized)
    words = compact.split()
    if len(words) > max_words:
        compact = " ".join(words[:max_words]).rstrip(" ,;:") + "…"
    return compact


def _remove_question_echo(answer: str, question: str) -> str:
    question_key = _normalized_for_match(question)
    if not question_key:
        return _normalize_whitespace(answer)

    kept: list[str] = []
    for part in re.findall(r"[^.!?]+(?:[.!?]|$)", str(answer or "")):
        sentence = _normalize_whitespace(part)
        sentence_key = _normalized_for_match(sentence)
        if not sentence_key or sentence_key == question_key or question_key in sentence_key:
            continue
        kept.append(sentence)
    return _normalize_whitespace(" ".join(kept))


class RAGQASystem:
    """Source-grounded PDF question answering with concise answers and traceable citations."""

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
                "Return only the direct answer in one or two concise sentences, maximum 40 words. "
                "Do not repeat the question, add headings, or paste the context.\n\n"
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

    def query(
        self,
        question: str,
        k: int = 4,
        source: str | None = None,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        question = _normalize_whitespace(question)
        if not question:
            raise ValueError("Question cannot be empty.")
        if self.document_count() == 0:
            return self._response(question, "Please upload and index a PDF before asking a question.", [], started, grounded=False)

        results = [
            (document, score)
            for document, score in self.vector_store.search(question, k=k, source=source)
            if score >= self.min_relevance_score
        ]
        if not results:
            return self._response(question, NO_INFORMATION, [], started, grounded=False)

        results = results[:MAX_CONTEXT_RESULTS]
        context = "\n\n".join(document.page_content for document, _ in results)
        prompt = self.prompt_template.format(context=context, question=question)
        model_result = self.llm.invoke(prompt)
        raw_answer = str(getattr(model_result, "content", model_result)).strip()
        answer = _compact_answer(_remove_question_echo(raw_answer, question))
        answer = answer or NO_INFORMATION

        sources = [
            {
                "source": document.metadata.get("source", "unknown"),
                "page": document.metadata.get("page"),
                "chunk": document.metadata.get("chunk"),
                "score": round(float(score), 4),
                "text": _compact_source(document.page_content),
            }
            for document, score in results
        ]
        return self._response(question, answer, sources, started, grounded=True)

    @staticmethod
    def _confidence(sources: list[dict[str, object]]) -> str:
        if not sources:
            return "none"
        best = float(sources[0].get("score", 0) or 0)
        second = float(sources[1].get("score", 0) or 0) if len(sources) > 1 else 0.0
        margin = best - second
        if best >= 0.45 and margin >= 0.08:
            return "high"
        if best >= 0.20 or margin >= 0.08:
            return "medium"
        return "low"

    def _response(self, question: str, answer: str, sources: list[dict[str, object]], started: float, grounded: bool) -> dict[str, Any]:
        return {
            "question": question,
            "answer": answer,
            "sources": sources,
            "grounded": grounded,
            "confidence": self._confidence(sources) if grounded else "none",
            "evidence_count": len(sources),
            "document_count": self.document_count(),
            "latency_ms": round((time.perf_counter() - started) * 1000, 2),
        }


class LocalChatModel:
    """Deterministic extractive answerer for local demonstrations without API keys."""

    @staticmethod
    def _question_answer_pair(context: str, question: str) -> str:
        normalized_context = _normalize_whitespace(context)
        parts = [
            item.strip()
            for item in re.findall(r"[^.!?]+(?:[.!?]|$)", normalized_context)
            if item.strip()
        ]
        question_tokens = set(_normalized_for_match(question).split())
        if not question_tokens:
            return ""

        for index, part in enumerate(parts):
            if "?" not in part:
                continue
            part_tokens = set(_normalized_for_match(part).split())
            overlap = len(question_tokens & part_tokens) / len(question_tokens)
            if overlap < 0.6:
                continue
            for candidate in parts[index + 1 : index + 4]:
                candidate_key = _normalized_for_match(candidate)
                if not candidate_key or "?" in candidate:
                    continue
                if candidate_key.startswith((
                    "source grounded answer retrieved",
                    "end of sample",
                    "result ",
                    "page ",
                    "rag document intelligence assistant",
                    "short faq",
                    "question ",
                )):
                    continue
                return candidate
        return ""

    def invoke(self, prompt: str):
        context, question = self._parse_prompt(prompt)
        if not context or not question:
            return NO_INFORMATION

        direct_answer = self._question_answer_pair(context, question)
        if direct_answer:
            return _compact_answer(direct_answer)

        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity

        question_key = _normalized_for_match(question)
        sentences: list[str] = []
        normalized_context = _normalize_whitespace(context)
        for sentence in re.findall(r"[^.!?]+(?:[.!?]|$)", normalized_context):
            candidate = sentence.strip()
            candidate_key = _normalized_for_match(candidate)
            if len(candidate) <= 15 or not candidate_key:
                continue
            if candidate_key == question_key or question_key in candidate_key:
                continue
            if candidate_key.startswith((
                "source grounded answer retrieved",
                "end of sample",
                "result ",
                "page ",
                "rag document intelligence assistant",
                "short faq",
                "question ",
            )):
                continue
            sentences.append(candidate)
        if not sentences:
            return NO_INFORMATION

        try:
            vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
            sentence_vectors = vectorizer.fit_transform(sentences)
            question_vector = vectorizer.transform([question])
            scores = cosine_similarity(question_vector, sentence_vectors)[0]
            ranked = scores.argsort()[::-1]
            selected = [sentences[index] for index in ranked[:2] if scores[index] > 0]
            return _compact_answer(" ".join(selected)) if selected else NO_INFORMATION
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
