from typing import List, Dict


class RAGMetrics:
    @staticmethod
    def relevance_score(question: str, answer: str) -> float:
        """Simple relevance check (0-1)"""
        # Check if answer contains question keywords
        question_words = set(question.lower().split())
        answer_words = set(answer.lower().split())

        overlap = len(question_words & answer_words)
        score = (
            min(overlap / len(question_words), 1.0)
            if question_words else 0.0
        )
        return score
    
    @staticmethod
    def source_coverage(sources: List[Dict]) -> float:
        """Check if sources are diverse (0-1)"""
        if not sources:
            return 0.0
        
        unique_metadata = len(set(str(s["metadata"]) for s in sources))
        return min(unique_metadata / len(sources), 1.0)
    
    @staticmethod
    def answer_length_check(answer: str) -> Dict:
        """Check answer quality based on length"""
        length = len(answer.split())
        status = (
            "good" if 50 < length < 500
            else "too_short" if length < 50
            else "too_long"
        )
        return {
            "word_count": length,
            "status": status
        }


def evaluate_rag_response(result: Dict) -> None:
    """Evaluate RAG response quality."""
    if not result or not isinstance(result, dict):
        print("Error: Invalid result object")
        return

    metrics = RAGMetrics()
    relevance = metrics.relevance_score(
        result["question"], result["answer"]
    )
    coverage = metrics.source_coverage(result["sources"])
    length_check = metrics.answer_length_check(result["answer"])

    print(f"Relevance: {relevance:.2f}")
    print(f"Source Coverage: {coverage:.2f}")
    print(f"Length Check: {length_check}")

