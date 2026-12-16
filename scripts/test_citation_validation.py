
def validate_citations(
    generated_citations: list[str],
    documents: list[dict],
) -> list[str]:

    valid_policy_ids = {
        document["policy_id"]
        for document in documents
        if document.get("policy_id")
    }

    validated_citations = []

    for citation in generated_citations:
        if (
            citation in valid_policy_ids
            and citation not in validated_citations
        ):
            validated_citations.append(citation)

    return validated_citations


documents = [
    {"policy_id": "HR-001"},
    {"policy_id": "IT-001"},
]

generated_citations = [
    "HR-001",
    "FAKE-999",
    "HR-001",
]

result = validate_citations(
    generated_citations,
    documents,
)

print("Validated citations:", result)
