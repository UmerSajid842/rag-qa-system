from rag_pipeline import RAGQASystem

rag = RAGQASystem("./storage")
chunks = rag.add_document("sample_rag_document.pdf")
print("CHUNKS", chunks)
questions = [
    "When did the Aurora project begin?",
    "What language does Aurora use?",
    "Who is the project owner?",
]
for question in questions:
    result = rag.query(question)
    print("QUESTION", question)
    print("ANSWER", result["answer"])
    print("SOURCES", result["sources"])
