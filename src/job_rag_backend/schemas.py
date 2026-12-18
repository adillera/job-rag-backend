from pydantic import BaseModel, Field


class SearchRequest(BaseModel):
    query: str
    limit: int = Field(default=5, ge=1, le=20)


class JobExperienceRequest(BaseModel):
    company: str
    job_title: str
    description: str
    years_experience: int = Field(ge=0)
