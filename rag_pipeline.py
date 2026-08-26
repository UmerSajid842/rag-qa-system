from __future__ import annotations

import os
import re
import time
from typing import Any

from langchain_core.prompts import PromptTemplate

from vector_store import RAGVectorStore


NO_INFORMATION = "I don't have enough information in the uploaded documents to answer that question."
MAX_ANSWER_WORDS = 40
MAX_SOURCE_CHARS = 280


def _compact_source(text: str, max_chars: int = MAX_SOURCE_CHARS) -> str:
    normalized = re.sub(r"\s+", " ", str(text or "")).strip()
    if len(normalized) <= max_chars:
        return normalized
    boundary = normalized.rfind(" ", 0, max_chars)
    return normalized[: boundary if boundary > 0 else max_chars].rstrip(" ,;:") + "…"


def _normalized_for_match(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", " ", str(text or "").lower()).strip()


def _remove_question_echo(answer: str, question: str) -> str:
    parts = re.findall(r"[^.!?]+(?:[.!?]|$)", str(answer or ""))
    question_key = _normalized_for_match(question)
    kept = []
    for part in parts:
        sentence = part.strip()
        sentence_key = _normalized_for_match(sentence)
        if not sentence_key or sentence_key == question_key or question_key in sentence_key:
            continue
        kept.append(sentence)
    return " ".join(kept).strip()


def _compact_answer(answer: str, max_sentences: int = 2, max_words: int = MAX_ANSWER_WORDS) -> str:
    normalized = re.sub(r"\s+", " ", str(answer or "")).strip()
    if not normalized or normalized == NO_INFORMATION:
        return normalized
    normalized = re.sub(r"^(?:answer|response):\s*", "", normalized, flags=re.IGNORECASE)
    sentence_parts = re.findall(r"[^.!?]+(?:[.!?]|$)", normalized)
    selected: list[str] = []
    word_count = 0
    for part in sentence_parts:
        sentence = part.strip()
        if not sentence:
            continue
        sentence_words = len(sentence.split())
        if selected and word_count + sentence_words > max_words:
            break
        selected.append(sentence)
        word_count += sentence_words
        if len(selected) >= max_sentences:
            break
    compact = " ".join(selected).strip() or normalized
    words = compact.split()
    if len(words) > max_words:
        compact = " ".join(words[:max_words]).rstrip(" ,;:") + "…"
    return compact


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

        results = results[:2]
        context = "\n\n".join(doc.page_content for doc, _ in results)
        prompt = self.prompt_template.format(context=context, question=question)
        result = self.llm.invoke(prompt)
        raw_answer = str(getattr(result, "content", result)).strip()
        answer = _compact_answer(_remove_question_echo(raw_answer, question))
        if not answer:
            answer = NO_INFORMATION
        sources = [
            {
                "source": doc.metadata.get("source", "unknown"),
                "page": doc.metadata.get("page"),
                "chunk": doc.metadata.get("chunk"),
                "score": round(float(score), 4),
                "text": _compact_source(doc.page_content),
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

    @staticmethod
    def _question_answer_pair(context: str, question: str) -> str:
        normalized_context = re.sub(r"\s+", " ", context).strip()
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
            for next_part in parts[index + 1: index + 4]:
                candidate = next_part.strip()
                candidate_key = _normalized_for_match(candidate)
                if not candidate_key or "?" in candidate:
                    continue
                if candidate_key.startswith(("source grounded answer retrieved", "end of sample", "result ", "page ")):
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
        sentences = []
        normalized_context = re.sub(r"\s+", " ", context).strip()
        for sentence in re.findall(r"[^.!?]+(?:[.!?]|$)", normalized_context):
            candidate = sentence.strip()
            candidate_key = _normalized_for_match(candidate)
            if len(candidate) <= 15 or not candidate_key:
                continue
            if candidate_key == question_key or question_key in candidate_key:
                continue
            if candidate_key.startswith((
                "source grounded answer retrieved from",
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
