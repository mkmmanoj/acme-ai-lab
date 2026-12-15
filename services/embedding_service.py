from sentence_transformers import SentenceTransformer


class EmbeddingService:
    """Generate semantic embeddings for text."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    ):
        self.model = SentenceTransformer(model_name)

    def embed_text(self, text: str) -> list[float]:
        """Convert one text into a 384-dimensional vector."""
        return self.model.encode(
            text,
            normalize_embeddings=True,
        ).tolist()

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Convert multiple texts into vectors."""
        return self.model.encode(
            texts,
            normalize_embeddings=True,
        ).tolist()
