
import json
from collections import defaultdict

from services.retrieval_service import RetrievalService
from services.reranker_service import RerankerService
from services.evidence_verification_service import (
    EvidenceVerificationService,
)


STATUSES = [
    "SUPPORTED",
    "PARTIALLY_SUPPORTED",
    "UNSUPPORTED",
]


retrieval = RetrievalService()
reranker = RerankerService()
verifier = EvidenceVerificationService()

with open(
    "data/evaluation_questions.json",
    "r",
    encoding="utf-8",
) as file:
    evaluation_questions = json.load(file)


# Rows = expected status; columns = actual status.
confusion = {
    expected: {actual: 0 for actual in STATUSES}
    for expected in STATUSES
}

print("\nEVIDENCE VERIFICATION EVALUATION")
print("=" * 80)

for index, item in enumerate(evaluation_questions, start=1):
    question = item["question"]
    expected = item["expected_status"]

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

    actual = result.status.value
    confusion[expected][actual] += 1

    outcome = (
        "CORRECT"
        if expected == actual
        else "MISCLASSIFIED"
    )

    print("\n" + "-" * 80)
    print(f"{index}. Question: {question}")
    print(f"Expected status: {expected}")
    print(f"Actual status:   {actual}")
    print(f"Outcome: {outcome}")
    print(f"Explanation: {result.explanation}")


total = len(evaluation_questions)

print("\n" + "=" * 80)
print("CONFUSION MATRIX")
print("=" * 80)

print(f"{'Expected / Actual':<24}", end="")
for status in STATUSES:
    print(f"{status:<24}", end="")
print()

for expected in STATUSES:
    print(f"{expected:<24}", end="")
    for actual in STATUSES:
        print(f"{confusion[expected][actual]:<24}", end="")
    print()


print("\n" + "=" * 80)
print("PER-CLASS METRICS")
print("=" * 80)

for status in STATUSES:
    true_positive = confusion[status][status]

    false_positive = sum(
        confusion[other][status]
        for other in STATUSES
        if other != status
    )

    false_negative = sum(
        confusion[status][other]
        for other in STATUSES
        if other != status
    )

    precision = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive else 0
    )

    recall = (
        true_positive / (true_positive + false_negative)
        if true_positive + false_negative else 0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    print(f"\n{status}")
    print(f"  Precision: {precision:.2%}")
    print(f"  Recall:    {recall:.2%}")
    print(f"  F1 score:  {f1:.2%}")


correct = sum(
    confusion[status][status]
    for status in STATUSES
)

print("\n" + "=" * 80)
print("OVERALL SUMMARY")
print("=" * 80)

print(f"Total questions: {total}")
print(f"Correct classifications: {correct}")
print(f"Misclassifications: {total - correct}")
print(f"Overall accuracy: {correct / total:.2%}")
