from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.concurrency import run_in_threadpool

from job_rag_backend.models import JobChunk
from job_rag_backend.services.embedding import EmbeddingService


async def search_experiences(
    query: str,
    session: AsyncSession,
    embedding_service: EmbeddingService,
    top_k: int = 5,
    company: str | None = None,
    job_title: str | None = None,
    min_years_experience: int | None = None,
) -> list[dict]:

    if top_k < 1:
        raise ValueError("top_k must be at least 1")

    query_vector = await run_in_threadpool(embedding_service.embed, query)

    distance = JobChunk.embedding.cosine_distance(query_vector)

    statement = select(JobChunk, distance.label("distance"))

    if company:
        statement = statement.where(JobChunk.company.ilike(f"%{company}%"))

    if job_title:
        statement = statement.where(JobChunk.job_title.ilike(f"%{job_title}%"))

    if min_years_experience is not None:
        statement = statement.where(JobChunk.years_experience >= min_years_experience)

    statement = statement.order_by(distance).limit(top_k)

    result = await session.execute(statement)

    rows = result.all()

    return [
        {
            "id": chunk.id,
            "experience_id": chunk.experience_id,
            "company": chunk.company,
            "job_title": chunk.job_title,
            "content": chunk.content,
            "similarity": 1 - float(distance_value),
        }
        for chunk, distance_value in rows
    ]
