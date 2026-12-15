
import json

from services.retrieval_service import RetrievalService
from services.reranker_service import RerankerService


retrieval = RetrievalService()
reranker = RerankerService()

with open("data/evaluation_questions.json", "r", encoding="utf-8") as file:
    evaluation_questions = json.load(file)

total_answerable = 0
correct_top_1 = 0
total_unanswerable = 0

print("\nRERANKER EVALUATION")
print("=" * 80)

for item in evaluation_questions:
    question = item["question"]
    expected_policy_id = item["expected_policy_id"]
    is_answerable = item["is_answerable"]

    candidates = retrieval.hybrid_search(question, top_k=5)
    results = reranker.rerank(question, candidates)

    top_result = results[0] if results else None
    second_result = results[1] if len(results) > 1 else None

    score_margin = (
        top_result["reranker_score"] - second_result["reranker_score"]
        if top_result and second_result
        else None
    )

    if is_answerable:
        total_answerable += 1

        if (
            top_result
            and top_result["policy_id"] == expected_policy_id
        ):
            correct_top_1 += 1
            status = "CORRECT"
        else:
            status = "INCORRECT"

    else:
        total_unanswerable += 1
        status = "UNANSWERABLE TEST"

    print("\n" + "-" * 80)
    print(f"Question: {question}")
    print(f"Expected policy: {expected_policy_id}")
    print(f"Top result: {top_result['policy_id'] if top_result else 'None'}")
    print(f"Reranker score: {top_result['reranker_score'] if top_result else 'None'}")
    print(f"Status: {status}")
    print(
    f"Second score: "
    f"{second_result['reranker_score'] if second_result else 'None'}"
    )
    print(f"Score margin: {score_margin}")

accuracy = (
    correct_top_1 / total_answerable * 100
    if total_answerable else 0
)

print("\n" + "=" * 80)
print("EVALUATION SUMMARY")
print("=" * 80)
print(f"Answerable questions: {total_answerable}")
print(f"Correct top-1 results: {correct_top_1}")
print(f"Top-1 accuracy: {accuracy:.2f}%")
print(f"Unanswerable test questions: {total_unanswerable}")
