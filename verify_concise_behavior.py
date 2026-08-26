from pathlib import Path
from tempfile import TemporaryDirectory

from rag_pipeline import RAGQASystem

FAQ_PDF = Path('/home/ubuntu/rag-demo-sample/RAG_Assistant_Short_FAQ.pdf')
QUESTIONS = [
    'What problem does the assistant solve?',
    'What are the four stages in the system workflow?',
    'How does the system support reliable answers?',
]

with TemporaryDirectory() as temp_dir:
    rag = RAGQASystem(temp_dir)
    indexed = rag.add_document(str(FAQ_PDF), source_name=FAQ_PDF.name)
    assert indexed == 3, indexed
    for question in QUESTIONS:
        result = rag.query(question, k=4)
        answer = result['answer']
        sentences = [part.strip() for part in answer.replace('!', '.').replace('?', '.').split('.') if part.strip()]
        print(f'QUESTION: {question}')
        print(f'ANSWER: {answer}')
        print(f'WORDS: {len(answer.split())}  SENTENCES: {len(sentences)}  SOURCES: {len(result["sources"])}')
        assert result['grounded'] is True
        assert len(answer.split()) <= 40
        assert len(sentences) <= 2
        assert len(result['sources']) <= 2
        assert all(len(source.get('text', '')) <= 280 for source in result['sources'])
        print()
