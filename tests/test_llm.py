from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from job_rag_backend.schemas import (
    ResumeBullet,
    ResumeDraft,
    RequirementAssessment,
)

from job_rag_backend.services.llm import OpenAIResumeService


def create_sample_draft():

    return ResumeDraft(
        professional_summary="Experienced software engineer.",
        relevant_experience=[
            ResumeBullet(
                bullet="Developed a fleet management application.",
                source_chunk_ids=[1],
            )
        ],
        highlighted_skills=[
            "Ruby on Rails",
            "PostgreSQL",
        ],
        requirement_assessments=[
            RequirementAssessment(
                requirement="Fleet management",
                status="supported",
                explanation="Fleet management application development.",
                evidence_chunk_ids=[1],
            )
        ],
    )


@pytest.mark.asyncio
async def test_generate_resume_returns_structured_output():

    draft = create_sample_draft()

    # Mock OpenAI response
    response = SimpleNamespace(output_parsed=draft)

    # Mock OpenAI client
    client = MagicMock()

    client.responses.parse = AsyncMock(return_value=response)

    service = OpenAIResumeService(
        client=client,
        model="gpt-6-luna",
    )

    retrieved_chunks = [
        {
            "id": 1,
            "experience_id": 10,
            "company": "ABC Corporation",
            "job_title": "Software Engineer",
            "content": "Developed a fleet management application.",
        }
    ]

    result = await service.generate_resume(
        job_description="Looking for fleet management experience.",
        retrieved_chunks=retrieved_chunks,
    )

    assert isinstance(result, ResumeDraft)

    assert result.professional_summary == ("Experienced software engineer.")

    assert result.relevant_experience[0].source_chunk_ids == [1]

    client.responses.parse.assert_awaited_once()


@pytest.mark.asyncio
async def test_generate_resume_rejects_unknown_source_ids():

    draft = create_sample_draft()

    # Simulate an LLM referencing a nonexistent chunk
    draft.relevant_experience[0].source_chunk_ids = [999]

    response = SimpleNamespace(output_parsed=draft)

    client = MagicMock()

    client.responses.parse = AsyncMock(return_value=response)

    service = OpenAIResumeService(
        client=client,
        model="gpt-6-luna",
    )

    retrieved_chunks = [
        {
            "id": 1,
            "experience_id": 10,
            "company": "ABC Corporation",
            "job_title": "Software Engineer",
            "content": "Developed a fleet management application.",
        }
    ]

    with pytest.raises(ValueError):
        await service.generate_resume(
            job_description="Looking for fleet management experience.",
            retrieved_chunks=retrieved_chunks,
        )
