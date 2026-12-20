from contextlib import asynccontextmanager
from fastapi import FastAPI, Depends, Request
from starlette.concurrency import run_in_threadpool
from sqlalchemy import text, select
from sqlalchemy.ext.asyncio import AsyncSession
from job_rag_backend.database import engine, get_session
from job_rag_backend.models import Base, JobChunk
from job_rag_backend.services.embedding import EmbeddingService
from job_rag_backend.schemas import (
    SearchRequest,
    JobExperienceRequest,
    ChunkCreateRequest,
)
from job_rag_backend.services.chunking import job_experience_chunker
from job_rag_backend.services.indexing import index_experience as index_job_experience
from job_rag_backend.services.retrieval import search_experiences


@asynccontextmanager
async def lifespan(app: FastAPI):
    async with engine.begin() as connection:
        await connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))

        await connection.run_sync(Base.metadata.create_all)

    app.state.embedding_service = EmbeddingService()

    yield

    await engine.dispose()


def get_embedding_service(request: Request) -> EmbeddingService:
    return request.app.state.embedding_service


app = FastAPI(
    title="Job RAG Backend",
    description="Backend for semantic job experience search",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/")
def root():
    return {"message": "Welcome to Job RAG Backend"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/search")
async def search(
    payload: SearchRequest,
    session: AsyncSession = Depends(get_session),
    embedding_service: EmbeddingService = Depends(get_embedding_service),
):

    results = await search_experiences(
        query=payload.query,
        session=session,
        embedding_service=embedding_service,
        top_k=payload.top_k,
        company=payload.company,
        job_title=payload.job_title,
        min_years_experience=payload.min_years_experience,
    )

    return {
        "query": payload.query,
        "total_results": len(results),
        "results": results,
    }


@app.post("/experiences")
def create_experience(request: JobExperienceRequest):
    return request.model_dump()


@app.post("/experiences/chunks")
def create_experience_chunks(experience: JobExperienceRequest):
    chunks = job_experience_chunker(experience)

    return {"chunks": chunks}


@app.post("/chunks")
async def create_chunk(
    payload: ChunkCreateRequest,
    session: AsyncSession = Depends(get_session),
    embedding_service: EmbeddingService = Depends(get_embedding_service),
):
    vector = await run_in_threadpool(embedding_service.embed, payload.content)

    chunk = JobChunk(
        experience_id=payload.experience_id,
        company=payload.company,
        job_title=payload.job_title,
        years_experience=payload.years_experience,
        content=payload.content,
        embedding=vector,
    )

    session.add(chunk)

    await session.commit()

    await session.refresh(chunk)

    return {"id": chunk.id, "content": chunk.content, "company": chunk.company}


@app.post("/experiences/{experience_id}/index")
async def index_eperience_route(
    experience_id: int,
    payload: JobExperienceRequest,
    session: AsyncSession = Depends(get_session),
    embedding_service: EmbeddingService = Depends(get_embedding_service),
):
    count = await index_job_experience(
        experience_id=experience_id,
        experience=payload,
        session=session,
        embedding_service=embedding_service,
    )

    return {
        "experience_id": experience_id,
        "chunks_indexed": count,
        "message": "Experience indexed successfully",
    }
