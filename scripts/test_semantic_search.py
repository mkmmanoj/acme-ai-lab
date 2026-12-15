
from services.retrieval_service import RetrievalService


retrieval_service = RetrievalService()

questions = [
    "How many vacation days can I take?",
    "What should I do if my company laptop is stolen?",
    "Can I work from home?",
    "Does the company pay for employee relocation?",
    "How do I claim business travel expenses?",
    "What is the company's office parking policy?",
]

for question in questions:
    print("\n" + "=" * 70)
    print(f"QUESTION: {question}")
    print("=" * 70)

    results = retrieval_service.semantic_search(question, top_k=3)

    for rank, result in enumerate(results, start=1):
        print(
            f"\n{rank}. {result['title']} "
            f"(ID: {result['policy_id']})"
        )
        print(f"   Department: {result['department']}")
        print(f"   Similarity score: {result['score']:.4f}")
        print(f"   Content: {result['content'][:180]}...")
