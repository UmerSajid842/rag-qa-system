import os
import re
from vector_store import RAGVectorStore
from langchain_core.prompts import PromptTemplate


class RAGQASystem:
    def __init__(self):
        self.vector_store = RAGVectorStore()
        self.prompt_template = PromptTemplate(
            input_variables=["context", "question"],
            template="""
You are a helpful AI assistant.

Context:
{context}

Question:
{question}

Instructions:
- Answer ONLY using the given context
- If not found, say: "I don't have this information in the documents"
- Keep answer short and clear

Answer:
"""
        )
        self.llm = self._load_llm()

    def _use_openai(self):
        return os.getenv("USE_OPENAI", "0").lower() in ("1", "true", "yes")

    def _load_llm(self):
        if self._use_openai():
            from langchain_openai import ChatOpenAI
            return ChatOpenAI(model="gpt-3.5-turbo")
        
        # HYBRID LOCAL LOGIC (Reliable)
        return LocalChatModel()

    def query(self, question):
        """Unified RAG query across Hybrid sources."""
        context, docs = self.vector_store.get_context(question, k=3)
        prompt_text = self.prompt_template.format(
            context=context,
            question=question
        )
        result = self.llm.invoke(prompt_text)
        answer = str(result.content if hasattr(result, "content") else result).strip()

        sources = [
            {"text": doc.page_content[:200], "metadata": doc.metadata}
            for doc in docs
        ]
        return {"question": question, "answer": answer, "sources": sources}

    def add_document(self, pdf_path):
        return self.vector_store.add_pdf(pdf_path)


class LocalChatModel:
    """Hybrid ranker that extracts the most contextually relevant answer parts."""

    def invoke(self, prompt):
        context, question = self._parse_prompt(prompt)
        if not context or not question:
            return "I don't have this information in the documents."

        raw = re.split(r'(?<=[.!?])\s+|\n+', context)
        sentences = [s.strip() for s in raw if len(s.strip()) > 15]

        if not sentences:
            return "I don't have this information in the documents."

        # Intelligent ranking without heavy neural dependencies
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity

        vectorizer = TfidfVectorizer(stop_words='english')
        try:
            tfidf = vectorizer.fit_transform(sentences)
            q_vec = vectorizer.transform([question])
            scores = cosine_similarity(q_vec, tfidf)[0]

            top_idx = scores.argmax()
            if scores[top_idx] > 0.1: # More selective scoring
                start = max(0, top_idx - 1)
                end = min(len(sentences), top_idx + 2)
                return " ".join(sentences[start:end])
        except Exception:
            pass

        return sentences[0] if sentences else "I don't have this information in the documents."

    def _parse_prompt(self, prompt):
        context = ""
        question = ""
        if "Context:" in prompt:
            c_part = prompt.split("Context:")[1]
            if "Question:" in c_part:
                context = c_part.split("Question:")[0].strip()
                q_part = c_part.split("Question:")[1]
                question = q_part.split("Instructions:")[0].strip() if "Instructions:" in q_part else q_part.strip()
                return context, question
        return "", ""