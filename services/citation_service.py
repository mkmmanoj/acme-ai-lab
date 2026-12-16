def validate_citations(
    generated_citations: list[str],
    documents: list[dict],
) -> list[str]:
    """Keep only valid, unique citations from retrieved documents."""

    valid_policy_ids = {
        document["policy_id"]
        for document in documents
        if document.get("policy_id")
    }

    return list(dict.fromkeys(
        citation
        for citation in generated_citations
        if citation in valid_policy_ids
    ))