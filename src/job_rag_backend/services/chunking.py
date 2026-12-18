from job_rag_backend.schemas import JobExperienceRequest


def create_chunks(text: str) -> list[str]:
    chunks = text.split(".")

    return [chunk.strip() for chunk in chunks if chunk.strip()]


def job_experience_chunker(experience: JobExperienceRequest) -> list[str]:
    text = f"{experience.job_title}. {experience.description}"

    return create_chunks(text)
