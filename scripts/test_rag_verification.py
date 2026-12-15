from services.retrieval_service import RetrievalService
from services.reranker_service import RerankerService
from services.evidence_verification_service import (
    EvidenceVerificationService,
)


retrieval = RetrievalService()
reranker = RerankerService()
verifier = EvidenceVerificationService()

questions = [
    "How many annual leave days do employees receive?",
    "Will Acme reimburse my relocation expenses?",
    "Does Acme provide free office parking?",
]

for question in questions:
    print("\n" + "=" * 80)
    print(f"QUESTION: {question}")

    candidates = retrieval.hybrid_search(
        question,
        top_k=5,
    )

    ranked_documents = reranker.rerank(
        question,
        candidates,
    )

    print("\nRETRIEVED DOCUMENTS:")

    for document in ranked_documents:
        print(
            f"- {document['policy_id']}: "
            f"{document['title']}"
        )

    result = verifier.verify(
        question=question,
        documents=ranked_documents[:3],
    )

    print("\nVERIFICATION RESULT:")
    print(result.model_dump_json(indent=2))