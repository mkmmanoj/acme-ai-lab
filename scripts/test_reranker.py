
from services.retrieval_service import RetrievalService
from services.reranker_service import RerankerService


retrieval = RetrievalService()
reranker = RerankerService()

questions = [
    "How many vacation days can I take?",
    "What should I do if my company laptop is stolen?",
    "Can I work from home?",
    "Does the company pay for employee relocation?",
    "How do I claim business travel expenses?",
    "What is the company's office parking policy?",
]

for question in questions:
    print("\n" + "=" * 80)
    print(f"QUESTION: {question}")
    print("=" * 80)

    # First retrieve candidates using hybrid search.
    candidates = retrieval.hybrid_search(question, top_k=5)

    # Then rerank those candidates using the cross-encoder.
    results = reranker.rerank(question, candidates)

    for rank, result in enumerate(results, start=1):
        print(
            f"\n{rank}. {result['title']} "
            f"({result['policy_id']})"
        )
        print(f"   RRF score: {result['rrf_score']:.6f}")
        print(f"   Reranker score: {result['reranker_score']:.4f}")
