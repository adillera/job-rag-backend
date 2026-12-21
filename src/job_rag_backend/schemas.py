from typing import Literal
from pydantic import BaseModel, Field


class JobExperienceRequest(BaseModel):
    company: str
    job_title: str
    description: str
    years_experience: int = Field(ge=0)


class ChunkCreateRequest(BaseModel):
    experience_id: int
    company: str
    job_title: str
    years_experience: int = Field(ge=0)
    content: str = Field(min_length=1)


class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)
    company: str | None = None
    job_title: str | None = None
    min_years_experience: int | None = Field(default=None, ge=0)


class ResumeBullet(BaseModel):
    bullet: str = Field(description="A professionally rewritten resume bullet.")

    source_chunk_ids: list[int] = Field(
        description="IDs of retrieved chunks supporting this bullet"
    )


class RequirementAssessment(BaseModel):
    requirement: str
    status: Literal["supported", "partially_supported", "not_found"]
    explanation: str
    evidence_chunk_ids: list[int]


class ResumeDraft(BaseModel):
    professional_summary: str
    relevant_experience: list[ResumeBullet]
    highlighted_skills: list[str]
    requirement_assessments: list[RequirementAssessment]


class ResumeGenerationRequest(BaseModel):
    job_description: str = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=10)
