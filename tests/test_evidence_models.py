from services.evidence_models import (
    EvidenceStatus,
    EvidenceVerification,
)


def test_supported_evidence():
    result = EvidenceVerification(
        status=EvidenceStatus.SUPPORTED,
        explanation="The policy explicitly allows 20 annual leave days.",
        supported_facts=["20 paid annual leave days per year."],
    )

    assert result.status == EvidenceStatus.SUPPORTED
    assert len(result.supported_facts) == 1
    assert result.missing_facts == []


def test_unsupported_evidence():
    result = EvidenceVerification(
        status=EvidenceStatus.UNSUPPORTED,
        explanation="The policy does not mention parking.",
    )

    assert result.status == EvidenceStatus.UNSUPPORTED
    assert result.supported_facts == []
    assert result.missing_facts == []