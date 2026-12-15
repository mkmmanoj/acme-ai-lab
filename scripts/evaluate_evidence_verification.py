import json

from services.retrieval_service import RetrievalService
from services.reranker_service import RerankerService
from services.evidence_verification_service import (
    EvidenceVerificationService,
)


retrieval = RetrievalService()
reranker = RerankerService()
verifier = EvidenceVerificationService()

with open(
    "data/evaluation_questions.json",
    "r",
    encoding="utf-8",
) as file:
    evaluation_questions = json.load(file)


correct_acceptance = 0
false_acceptance = 0
false_rejection = 0
correct_abstention = 0

print("\nEVIDENCE VERIFICATION EVALUATION")
print("=" * 80)

for index, item in enumerate(evaluation_questions, start=1):
    question = item["question"]
    is_answerable = item["is_answerable"]

    candidates = retrieval.hybrid_search(
        question,
        top_k=5,
    )

    ranked_documents = reranker.rerank(
        question,
        candidates,
    )

    result = verifier.verify(
        question=question,
        documents=ranked_documents[:3],
    )

    accepted = result.status.value == "SUPPORTED"

    if is_answerable and accepted:
        correct_acceptance += 1
        outcome = "CORRECT ACCEPTANCE"

    elif not is_answerable and accepted:
        false_acceptance += 1
        outcome = "FALSE ACCEPTANCE"

    elif is_answerable and not accepted:
        false_rejection += 1
        outcome = "FALSE REJECTION"

    else:
        correct_abstention += 1
        outcome = "CORRECT ABSTENTION"

    print("\n" + "-" * 80)
    print(f"{index}. Question: {question}")
    print(f"Expected answerable: {is_answerable}")
    print(f"Verification status: {result.status.value}")
    print(f"Outcome: {outcome}")
    print(f"Explanation: {result.explanation}")


total = len(evaluation_questions)

print("\n" + "=" * 80)
print("EVALUATION SUMMARY")
print("=" * 80)

print(f"Total questions: {total}")
print(f"Correct acceptance: {correct_acceptance}")
print(f"False acceptance: {false_acceptance}")
print(f"False rejection: {false_rejection}")
print(f"Correct abstention: {correct_abstention}")

print(
    f"\nFalse acceptance rate: "
    f"{false_acceptance / (false_acceptance + correct_abstention) * 100:.2f}%"
    if false_acceptance + correct_abstention else
    "\nFalse acceptance rate: N/A"
)

print(
    f"Answerable question acceptance rate: "
    f"{correct_acceptance / (correct_acceptance + false_rejection) * 100:.2f}%"
    if correct_acceptance + false_rejection else
    "Answerable question acceptance rate: N/A"
)