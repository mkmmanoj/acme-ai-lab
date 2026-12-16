
from services.citation_service import validate_citations


def test_valid_citations_are_preserved():
    documents = [
        {"policy_id": "HR-001"},
        {"policy_id": "IT-001"},
    ]

    result = validate_citations(
        ["HR-001", "IT-001"],
        documents,
    )

    assert result == ["HR-001", "IT-001"]


def test_invalid_citations_are_removed():
    documents = [
        {"policy_id": "HR-001"},
    ]

    result = validate_citations(
        ["HR-001", "FAKE-999"],
        documents,
    )

    assert result == ["HR-001"]


def test_duplicate_citations_are_removed():
    documents = [
        {"policy_id": "HR-001"},
    ]

    result = validate_citations(
        ["HR-001", "HR-001", "HR-001"],
        documents,
    )

    assert result == ["HR-001"]


def test_empty_citations_return_empty_list():
    documents = [
        {"policy_id": "HR-001"},
    ]

    result = validate_citations(
        [],
        documents,
    )

    assert result == []


def test_empty_documents_reject_all_citations():
    documents = []

    result = validate_citations(
        ["HR-001", "IT-001"],
        documents,
    )

    assert result == []
