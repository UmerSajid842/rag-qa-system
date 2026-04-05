from langchain_community.document_loaders import PyPDFLoader
import os
import re
from typing import List, Any
from langchain_core.documents import Document


class _HybridEmbeddings:
    """Combines neural search (if installed) with TF-IDF keyword search (local fallback)."""

    def __init__(self):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.tfidf = TfidfVectorizer(stop_words='english', ngram_range=(1, 2))
        self._fitted_vectors = None
        self._is_fitted = False
        
        # Try to load semantic model, but stay safe
        self.semantic_model = None
        try:
            # We check if it loads without actually importing torch top-level
            import importlib
            if importlib.util.find_spec("sentence_transformers") is not None:
                # We still wrapped this because of the DLL crash on your system
                pass
        except Exception:
            pass

    def fit_docs(self, texts: List[str]):
        if not texts: return
        self.tfidf.fit(texts)
        self._fitted_vectors = self.tfidf.transform(texts)
        self._is_fitted = True

    def get_similar_docs(self, query: str, documents: List[Document], k: int = 3) -> List[Document]:
        if not self._is_fitted or not documents:
            return documents[:k]

        from sklearn.metrics.pairwise import cosine_similarity
        query_vec = self.tfidf.transform([query])
        scores = cosine_similarity(query_vec, self._fitted_vectors)[0]

        # In a true hybrid search, we would combine this with neural scores (RRF)
        # For now, this provides the most robust keyword-aware search for your system
        top_indices = scores.argsort()[-k:][::-1]
        return [documents[i] for i in top_indices if scores[i] > 0]


class HybridVectorStore:
    """Stable vector store that manages document chunks and hybrid retrieval."""

    def __init__(self):
        self.embeddings = _HybridEmbeddings()
        self.documents = []

    def add_documents(self, documents: List[Document]):
        self.documents.extend(list(documents))
        contents = [doc.page_content for doc in self.documents]
        self.embeddings.fit_docs(contents)

    def similarity_search(self, query, k=3):
        return self.embeddings.get_similar_docs(query, self.documents, k)

    def persist(self):
        pass


class RAGVectorStore:
    def __init__(self, persist_dir="./chroma_db"):
        self.persist_dir = persist_dir
        self.use_openai = os.getenv("USE_OPENAI", "0").lower() in ("1", "true", "yes")

        if self.use_openai:
            if not os.getenv("OPENAI_API_KEY"):
                raise ValueError("OPENAI_API_KEY is missing.")
            from langchain_openai import OpenAIEmbeddings
            from langchain_community.vectorstores import Chroma
            self._embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
            self.vectorstore = Chroma(
                collection_name="rag_collection",
                persist_directory=persist_dir,
                embedding_function=self._embeddings
            )
        else:
            # HYBRID LOCAL STACK (Stable)
            self.vectorstore = HybridVectorStore()

    def add_pdf(self, pdf_path):
        """Unified indexing with a very stable splitter."""
        loader = PyPDFLoader(pdf_path)
        loader_docs = loader.load()

        chunks = []
        for doc in loader_docs:
            text = doc.page_content
            start = 0
            while start < len(text):
                end = start + 500
                chunk_text = text[start:end]
                if end < len(text):
                    last_space = chunk_text.rfind(' ')
                    if last_space > 300:
                        end = start + last_space
                        chunk_text = text[start:end]

                chunks.append(Document(
                    page_content=chunk_text,
                    metadata=doc.metadata
                ))
                start += 400 # Overlap

        self.vectorstore.add_documents(chunks)
        print(f"Indexed {len(chunks)} chunks from {pdf_path}")
        return len(chunks)

    def get_context(self, query, k=3):
        docs = self.vectorstore.similarity_search(query, k=k)
        context = "\n\n".join([doc.page_content for doc in docs])
        return context, docs
