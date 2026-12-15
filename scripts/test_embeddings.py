import numpy as np

from services.embedding_service import EmbeddingService

embedding_service = EmbeddingService()

texts = [
    "How many vacation days do employees receive?",
    "What is the annual leave entitlement?",
    "How do I reset my company laptop password?",
]

vectors = embedding_service.embed_texts(texts)

# Compare the first two sentences
similarity = np.dot(vectors[0], vectors[1])

print("\nSemantic Similarity")
print("-------------------")
print(f"Sentence 1: {texts[0]}")
print(f"Sentence 2: {texts[1]}")
print(f"Cosine similarity: {similarity:.4f}")

# Compare the first sentence with the unrelated third sentence
similarity_2 = np.dot(vectors[0], vectors[2])

print(f"\nUnrelated sentence similarity: {similarity_2:.4f}")
