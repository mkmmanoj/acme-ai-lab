import json
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq

from services.evidence_models import EvidenceVerification


PROJECT_ROOT = Path(__file__).resolve().parents[1]

load_dotenv(PROJECT_ROOT / ".env")


class EvidenceVerificationService:
    """Verify whether retrieved documents support an answer."""

    def __init__(
        self,
        model_name: str = "openai/gpt-oss-20b",
    ):
        self.client = Groq()
        self.model_name = model_name

        prompt_path = (
            PROJECT_ROOT / "prompts" / "evidence_verification.txt"
        )

        self.system_prompt = prompt_path.read_text(
            encoding="utf-8"
        )

    def verify(
        self,
        question: str,
        documents: list[dict],
    ) -> EvidenceVerification:
        """Classify the evidence supporting an employee question."""

        if not documents:
            return EvidenceVerification(
                status="UNSUPPORTED",
                explanation="No policy documents were provided.",
                supported_facts=[],
                missing_facts=[
                    "Relevant policy evidence is unavailable."
                ],
            )

        evidence = [
            {
                "policy_id": document.get("policy_id", "Unknown"),
                "title": document.get("title", "Unknown"),
                "content": document.get("content", ""),
            }
            for document in documents
        ]

        user_message = (
            f"Employee question:\n{question}\n\n"
            f"Retrieved policy evidence:\n"
            f"{json.dumps(evidence, indent=2)}"
        )

        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[
                {
                    "role": "system",
                    "content": self.system_prompt,
                },
                {
                    "role": "user",
                    "content": user_message,
                },
            ],
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "evidence_verification",
                    "strict": True,
                    "schema": {
                        "type": "object",
                        "properties": {
                            "status": {
                                "type": "string",
                                "enum": [
                                    "SUPPORTED",
                                    "PARTIALLY_SUPPORTED",
                                    "UNSUPPORTED",
                                ],
                            },
                            "explanation": {
                                "type": "string",
                            },
                            "supported_facts": {
                                "type": "array",
                                "items": {"type": "string"},
                            },
                            "missing_facts": {
                                "type": "array",
                                "items": {"type": "string"},
                            },
                        },
                        "required": [
                            "status",
                            "explanation",
                            "supported_facts",
                            "missing_facts",
                        ],
                        "additionalProperties": False,
                    },
                },
            },
            temperature=0.1,
        )

        content = response.choices[0].message.content

        if not content:
            raise ValueError(
                "Groq returned an empty verification response."
            )

        result = json.loads(content)

        return EvidenceVerification.model_validate(result)
