from enum import Enum

from pydantic import BaseModel, Field


class EvidenceStatus(str, Enum):
    SUPPORTED = "SUPPORTED"
    PARTIALLY_SUPPORTED = "PARTIALLY_SUPPORTED"
    UNSUPPORTED = "UNSUPPORTED"


class EvidenceVerification(BaseModel):
    status: EvidenceStatus
    explanation: str = Field(
        description="Explain why the evidence supports or does not support the answer."
    )
    supported_facts: list[str] = Field(default_factory=list)
    missing_facts: list[str] = Field(default_factory=list)