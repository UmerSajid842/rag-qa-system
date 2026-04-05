# test_rag.py
from rag_pipeline import RAGQASystem

rag = RAGQASystem()

# Add a document (or test with existing)
# rag.add_document("sample.pdf")

# Query
result = rag.query("What is machine learning?")
print(f"Q: {result['question']}")
print(f"A: {result['answer']}")
print(f"Sources: {len(result['sources'])} documents used")
print(f"Confidence: {result['confidence']}")
