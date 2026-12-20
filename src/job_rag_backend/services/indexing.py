from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.concurrency import run_in_threadpool

from job_rag_backend.models import JobChunk
from job_rag_backend.schemas import JobExperienceRequest
from job_rag_backend.services.chunking import job_experience_chunker
from job_rag_backend.services.embedding import EmbeddingService


async def index_experience(
    experience_id: int,
    experience: JobExperienceRequest,
    session: AsyncSession,
    embedding_service: EmbeddingService,
) -> int:

    chunks = job_experience_chunker(experience)

    # Generate embeddings before modifying existing records.
    vectors = []

    if chunks:
        vectors = await run_in_threadpool(embedding_service.embed_many, chunks)

    job_chunks = [
        JobChunk(
            experience_id=experience_id,
            company=experience.company,
            job_title=experience.job_title,
            years_experience=experience.years_experience,
            content=chunk,
            embedding=vector,
        )
        for chunk, vector in zip(chunks, vectors, strict=True)
    ]

    try:
        await session.execute(
            delete(JobChunk).where(JobChunk.experience_id == experience_id)
        )

        session.add_all(job_chunks)

        await session.commit()

    except Exception:
        await session.rollback()
        raise

    return len(job_chunks)
