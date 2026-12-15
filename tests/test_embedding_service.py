import numpy as np

from services.embedding_service import EmbeddingService


def test_embedding_dimensions():
    service = EmbeddingService()

    vector = service.embed_text(
        "How many vacation days do employees receive?"
    )

    assert len(vector) == 384


def test_embedding_normalization():
    service = EmbeddingService()

    vector = service.embed_text(
        "What is the annual leave entitlement?"
    )

    magnitude = np.linalg.norm(vector)

    assert np.isclose(magnitude, 1.0, atol=1e-5)