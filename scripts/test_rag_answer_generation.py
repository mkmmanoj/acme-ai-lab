
from services.retrieval_service import RetrievalService
from services.reranker_service import RerankerService
from services.evidence_verification_service import (
    EvidenceVerificationService,
)
from services.answer_generation_service import (
    AnswerGenerationService,
)


retrieval = RetrievalService()
reranker = RerankerService()
verifier = EvidenceVerificationService()
answer_generator = AnswerGenerationService()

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

    selected_documents = ranked_documents[:3]

    print("\nRETRIEVED DOCUMENTS:")

    for document in selected_documents:
        print(
            f"- {document['policy_id']}: "
            f"{document['title']}"
        )

    verification = verifier.verify(
        question=question,
        documents=selected_documents,
    )

    print("\nVERIFICATION RESULT:")
    print(verification.model_dump_json(indent=2))

    generated_answer = answer_generator.generate(
        question=question,
        documents=selected_documents,
        verification=verification,
    )

    print("\nGENERATED ANSWER:")
    print(generated_answer.model_dump_json(indent=2))
