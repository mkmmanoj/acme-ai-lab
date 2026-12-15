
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

    semantic_results = retrieval.semantic_search(question, top_k=3)
    keyword_results = retrieval.keyword_search(question, top_k=3)

    print("\nSEMANTIC SEARCH")
    for rank, result in enumerate(semantic_results, start=1):
        print(
            f"{rank}. {result['title']} "
            f"| Score: {result['score']:.4f}"
        )

    print("\nBM25 KEYWORD SEARCH")
    for rank, result in enumerate(keyword_results, start=1):
        print(
            f"{rank}. {result['title']} "
            f"| Score: {result['score']:.4f}"
        )
