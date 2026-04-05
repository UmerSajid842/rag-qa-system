import os
import sys

# Force UTF-8 for Windows console
if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')

os.environ["USE_OPENAI"] = "0"

from dotenv import load_dotenv
load_dotenv()

from rag_pipeline import RAGQASystem
from langchain_core.documents import Document

print("Loading system...")
rag = RAGQASystem()
print("[OK] System loaded")

# Add test documents
test_docs = [
    Document(page_content="Machine learning is a subset of artificial intelligence that enables systems to learn from data.", metadata={"source": "test"}),
    Document(page_content="Deep learning uses neural networks with many layers to model complex patterns in data.", metadata={"source": "test"}),
    Document(page_content="Natural language processing allows computers to understand and generate human language.", metadata={"source": "test"}),
    Document(page_content="Python is a popular programming language used extensively in data science and machine learning.", metadata={"source": "test"}),
    Document(page_content="Reinforcement learning is a type of machine learning where agents learn by interacting with an environment.", metadata={"source": "test"}),
]

rag.vector_store.vectorstore.add_documents(test_docs)
print("[OK] Documents added")

# Test queries
queries = [
    "What is machine learning?",
    "What is deep learning?",
    "What programming language is used for data science?",
]

for q in queries:
    result = rag.query(q)
    print(f"\nQ: {q}")
    print(f"A: {result['answer']}")
    print(f"   Sources: {len(result['sources'])}")
