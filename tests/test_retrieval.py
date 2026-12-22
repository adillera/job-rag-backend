from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from job_rag_backend.services.retrieval import search_experiences
from sqlalchemy.dialects import postgresql


@pytest.mark.asyncio
async def test_search_experiences_returns_ranked_results():

    chunk = SimpleNamespace(
        id=1,
        experience_id=10,
        company="ABC Corporation",
        job_title="Software Engineer",
        content="Developed fleet management software.",
    )

    # Mock database result
    result = MagicMock()

    result.all.return_value = [(chunk, 0.15)]

    session = MagicMock()

    session.execute = AsyncMock(return_value=result)

    # Mock embedding service
    embedding_service = MagicMock()

    embedding_service.embed.return_value = [0.1] * 384

    results = await search_experiences(
        query="Fleet management experience",
        session=session,
        embedding_service=embedding_service,
        top_k=5,
    )

    assert len(results) == 1

    assert results[0]["company"] == "ABC Corporation"

    assert results[0]["similarity"] == pytest.approx(0.85)

    embedding_service.embed.assert_called_once()

    session.execute.assert_awaited_once()


@pytest.mark.asyncio
async def test_search_allows_zero_year_filter():

    result = MagicMock()
    result.all.return_value = []

    session = MagicMock()
    session.execute = AsyncMock(return_value=result)

    embedding_service = MagicMock()
    embedding_service.embed.return_value = [0.1] * 384

    await search_experiences(
        query="Software development",
        session=session,
        embedding_service=embedding_service,
        min_years_experience=0,
    )

    statement = session.execute.await_args.args[0]

    sql = str(statement.compile(dialect=postgresql.dialect()))

    assert "years_experience >=" in sql
