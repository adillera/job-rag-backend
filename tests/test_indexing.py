from unittest.mock import AsyncMock, MagicMock

import pytest

from job_rag_backend.schemas import JobExperienceRequest
from job_rag_backend.services.indexing import index_experience


@pytest.mark.asyncio
async def test_index_experience_saves_chunks():

    experience = JobExperienceRequest(
        company="ABC Corporation",
        job_title="Senior Software Engineer",
        description=(
            "Developed fleet management software. "
            "Implemented vehicle maintenance tracking."
        ),
        years_experience=5,
    )

    # Mock database session
    session = MagicMock()

    session.execute = AsyncMock()
    session.commit = AsyncMock()
    session.rollback = AsyncMock()

    # Mock embedding service
    embedding_service = MagicMock()

    embedding_service.embed_many.return_value = [
        [0.1] * 384,
        [0.2] * 384,
        [0.3] * 384,
    ]

    count = await index_experience(
        experience_id=1,
        experience=experience,
        session=session,
        embedding_service=embedding_service,
    )

    # Verify result
    assert count == 3

    # Verify embedding service was called
    embedding_service.embed_many.assert_called_once()

    # Verify database insertion
    session.add_all.assert_called_once()

    saved_chunks = session.add_all.call_args.args[0]

    assert len(saved_chunks) == 3

    assert saved_chunks[0].content == ("Senior Software Engineer")

    assert saved_chunks[0].embedding == [0.1] * 384

    # Verify transaction
    session.commit.assert_awaited_once()

    session.rollback.assert_not_awaited()


@pytest.mark.asyncio
async def test_index_experience_rolls_back_on_failure():

    experience = JobExperienceRequest(
        company="ABC Corporation",
        job_title="Software Engineer",
        description="Developed an application.",
        years_experience=3,
    )

    session = MagicMock()

    session.execute = AsyncMock()
    session.commit = AsyncMock(side_effect=RuntimeError("Database failure"))
    session.rollback = AsyncMock()

    embedding_service = MagicMock()

    embedding_service.embed_many.return_value = [
        [0.1] * 384,
        [0.2] * 384,
    ]

    with pytest.raises(RuntimeError):
        await index_experience(
            experience_id=1,
            experience=experience,
            session=session,
            embedding_service=embedding_service,
        )

    session.rollback.assert_awaited_once()
