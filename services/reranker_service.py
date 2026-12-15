
from sentence_transformers import CrossEncoder


class RerankerService:
    """Rerank retrieved documents using a cross-encoder model."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    ):
        self.model = CrossEncoder(
            model_name,
            device="cpu",
        )

    def rerank(
        self,
        question: str,
        documents: list[dict],
    ) -> list[dict]:
        """Score question-document pairs and return the best matches first."""

        if not documents:
            return []

        pairs = [
            (question, document["content"])
            for document in documents
        ]

        scores = self.model.predict(
            pairs,
            batch_size=8,
            show_progress_bar=False,
        )

        reranked_documents = []

        for document, score in zip(documents, scores):
            reranked_documents.append({
                **document,
                "reranker_score": float(score),
            })

        return sorted(
            reranked_documents,
            key=lambda item: item["reranker_score"],
            reverse=True,
        )
