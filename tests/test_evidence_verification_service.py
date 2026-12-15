import json
from types import SimpleNamespace
from unittest.mock import patch

from services.evidence_models import EvidenceStatus
from services.evidence_verification_service import (
    EvidenceVerificationService,
)


def test_empty_documents_return_unsupported():
    with patch(
        "services.evidence_verification_service.Groq"
    ) as mock_groq:

        verifier = EvidenceVerificationService()

        result = verifier.verify(
            question="Does Acme provide free parking?",
            documents=[],
        )

        assert result.status == EvidenceStatus.UNSUPPORTED
        assert result.supported_facts == []

        mock_groq.return_value.chat.completions.create.assert_not_called()


def test_valid_groq_response_is_parsed():
    mock_response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=json.dumps({
                        "status": "SUPPORTED",
                        "explanation": "The policy explicitly states 20 days.",
                        "supported_facts": [
                            "Employees receive 20 paid annual leave days."
                        ],
                        "missing_facts": [],
                    })
                )
            )
        ]
    )

    with patch(
        "services.evidence_verification_service.Groq"
    ) as mock_groq:

        mock_groq.return_value.chat.completions.create.return_value = (
            mock_response
        )

        verifier = EvidenceVerificationService()

        result = verifier.verify(
            question="How many annual leave days do employees receive?",
            documents=[
                {
                    "policy_id": "HR-001",
                    "title": "Annual Leave Policy",
                    "content": "Employees receive 20 paid annual leave days.",
                }
            ],
        )

        assert result.status == EvidenceStatus.SUPPORTED
        assert len(result.supported_facts) == 1