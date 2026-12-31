from pydantic import BaseModel, Field


class ParsedJob(BaseModel):
    title: str = Field(default="")
    company: str = Field(default="")
    required_skills: list[str] = Field(default_factory=list)
    preferred_skills: list[str] = Field(default_factory=list)
    soft_skills: list[str] = Field(default_factory=list)
    responsibilities: list[str] = Field(default_factory=list)
    experience_level: str = Field(default="")