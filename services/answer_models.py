from pydantic import BaseModel, Field


class GeneratedAnswer(BaseModel):
    answer: str = Field(
        description="The final employee-facing answer."
    )
    citations: list[str] = Field(
        default_factory=list,
        description="Policy IDs supporting the answer."
    )