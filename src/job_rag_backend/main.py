from fastapi import FastAPI
from job_rag_backend.schemas import SearchRequest, JobExperienceRequest
from job_rag_backend.services.chunking import job_experience_chunker

app = FastAPI(
    title="Job RAG Backend",
    description="Backend for semantic job experience search",
    version="0.1.0",
)


@app.get("/")
def root():
    return {"message": "Welcome to Job RAG Backend"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/search")
def search(request: SearchRequest):
    return {"query": request.query, "limit": request.limit}


@app.post("/experiences")
def create_experience(request: JobExperienceRequest):
    return request.model_dump()


@app.post("/experiences/chunks")
def create_experience_chunks(experience: JobExperienceRequest):
    chunks = job_experience_chunker(experience)

    return {"chunks": chunks}
