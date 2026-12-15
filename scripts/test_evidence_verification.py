from services.evidence_verification_service import (
    EvidenceVerificationService,
)


verifier = EvidenceVerificationService()

test_cases = [
    {
        "name": "Supported",
        "question": "How many annual leave days do employees receive?",
        "documents": [
            {
                "policy_id": "HR-001",
                "title": "Annual Leave Policy",
                "content": (
                    "Employees receive 20 paid annual leave days "
                    "per year. Leave requests must be submitted "
                    "5 business days in advance and require "
                    "manager approval."
                ),
            }
        ],
    },
    {
        "name": "Partially Supported",
        "question": "Will Acme reimburse my relocation expenses?",
        "documents": [
            {
                "policy_id": "HR-003",
                "title": "Employee Relocation Policy",
                "content": (
                    "Acme may provide relocation assistance for "
                    "approved business moves. HR approval is "
                    "required. Assistance may cover moving costs "
                    "and temporary accommodation. It is not guaranteed."
                ),
            }
        ],
    },
    {
        "name": "Unsupported",
        "question": "Does Acme provide free office parking?",
        "documents": [
            {
                "policy_id": "HR-002",
                "title": "Remote Work Policy",
                "content": (
                    "Eligible employees may work remotely up to "
                    "3 days per week with manager approval."
                ),
            }
        ],
    },
]

for test in test_cases:
    result = verifier.verify(
        question=test["question"],
        documents=test["documents"],
    )

    print("\n" + "=" * 70)
    print(f"TEST: {test['name']}")
    print(f"QUESTION: {test['question']}")
    print("-" * 70)
    print(result.model_dump_json(indent=2))