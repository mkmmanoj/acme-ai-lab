
import json
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq

from services.answer_models import GeneratedAnswer
from services.evidence_models import EvidenceVerification
from services.citation_service import validate_citations

PROJECT_ROOT = Path(__file__).resolve().parents[1]

load_dotenv(PROJECT_ROOT / ".env")


class AnswerGenerationService:
    """Generate employee-facing answers grounded in verified evidence."""

    def __init__(
        self,
        model_name: str = "openai/gpt-oss-20b",
    ):
        self.client = Groq()
        self.model_name = model_name

        prompt_path = (
            PROJECT_ROOT / "prompts" / "answer_generation.txt"
        )

        self.system_prompt = prompt_path.read_text(
            encoding="utf-8"
        )

    def generate(
        self,
        question: str,
        documents: list[dict],
        verification: EvidenceVerification,
    ) -> GeneratedAnswer:
        """Generate an answer using retrieved documents and verification."""

        user_message = (
            f"Employee question:\n{question}\n\n"
            f"Evidence verification result:\n"
            f"{json.dumps(verification.model_dump(mode='json'), indent=2)}\n\n"
            f"Retrieved policy documents:\n"
            f"{json.dumps(documents, indent=2)}"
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
                    "name": "generated_answer",
                    "strict": True,
                    "schema": {
                        "type": "object",
                        "properties": {
                            "answer": {
                                "type": "string",
                            },
                            "citations": {
                                "type": "array",
                                "items": {
                                    "type": "string",
                                },
                            },
                        },
                        "required": [
                            "answer",
                            "citations",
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
                "Groq returned an empty answer-generation response."
            )

        result = json.loads(content)

        generated_answer = GeneratedAnswer.model_validate(result)

        generated_answer.citations = validate_citations(
            generated_citations=generated_answer.citations,
            documents=documents,
        )

        return generated_answer