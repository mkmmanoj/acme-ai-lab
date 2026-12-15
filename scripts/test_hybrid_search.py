
from services.retrieval_service import RetrievalService


retrieval = RetrievalService()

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

    results = retrieval.hybrid_search(question, top_k=5)

    for rank, result in enumerate(results, start=1):
        print(
            f"\n{rank}. {result['title']} "
            f"({result['policy_id']})"
        )
        print(f"   RRF score: {result['rrf_score']:.6f}")
        print(f"   Semantic rank: {result['semantic_rank']}")
        print(f"   Keyword rank: {result['keyword_rank']}")
