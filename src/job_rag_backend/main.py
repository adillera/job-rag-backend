from contextlib import asynccontextmanager
from fastapi import FastAPI, Depends, Request, HTTPException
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
    ResumeGenerationRequest,
)
from job_rag_backend.services.chunking import job_experience_chunker
from job_rag_backend.services.indexing import index_experience as index_job_experience
from job_rag_backend.services.retrieval import search_experiences
from openai import AsyncOpenAI, OpenAIError
from job_rag_backend.config import settings
from job_rag_backend.services.llm import OpenAIResumeService


@asynccontextmanager
async def lifespan(app: FastAPI):
    async with engine.begin() as connection:
        await connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))

        await connection.run_sync(Base.metadata.create_all)

    app.state.embedding_service = EmbeddingService()
    app.state.openai_client = AsyncOpenAI(
        api_key=settings.openai_api_key.get_secret_value()
    )
    app.state.resume_service = OpenAIResumeService(
        client=app.state.openai_client, model=settings.openai_model
    )

    yield

    await engine.dispose()
    await app.state.openai_client.close()


def get_embedding_service(request: Request) -> EmbeddingService:
    return request.app.state.embedding_service


def get_openai_client(request: Request) -> AsyncOpenAI:
    return request.app.state.openai_client


def get_resume_service(request: Request) -> OpenAIResumeService:
    return request.app.state.resume_service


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


@app.post("/resume/generate")
async def generate_resume(
    payload: ResumeGenerationRequest,
    session: AsyncSession = Depends(get_session),
    embedding_service: EmbeddingService = Depends(get_embedding_service),
    resume_service: OpenAIResumeService = Depends(get_resume_service),
):

    # 1. Retrieve relevant experiences
    retrieved_chunks = await search_experiences(
        query=payload.job_description,
        session=session,
        embedding_service=embedding_service,
        top_k=payload.top_k,
    )

    if not retrieved_chunks:
        raise HTTPException(
            status_code=404, detail="No relevant job experiences were found."
        )

    # 2. Generate tailored resume using OpenAI
    try:
        resume = await resume_service.generate_resume(
            job_description=payload.job_description, retrieved_chunks=retrieved_chunks
        )

    except OpenAIError as exc:
        raise HTTPException(
            status_code=502, detail="OpenAI generation request failed."
        ) from exc

    # 3. Return the result
    return {"resume": resume.model_dump(), "sources": retrieved_chunks}
