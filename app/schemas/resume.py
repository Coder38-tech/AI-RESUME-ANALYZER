from pydantic import BaseModel, Field


class ExperienceItem(BaseModel):
    role: str = Field(default="")
    company: str = Field(default="")
    duration: str = Field(default="")
    highlights: list[str] = Field(default_factory=list)


class ProjectItem(BaseModel):
    name: str = Field(default="")
    tech_stack: list[str] = Field(default_factory=list)
    highlights: list[str] = Field(default_factory=list)


class EducationItem(BaseModel):
    degree: str = Field(default="")
    institution: str = Field(default="")
    year: str = Field(default="")


class ParsedResume(BaseModel):
    name: str = Field(default="")
    email: str = Field(default="")
    summary: str = Field(default="")
    skills: list[str] = Field(default_factory=list)
    experience: list[ExperienceItem] = Field(default_factory=list)
    projects: list[ProjectItem] = Field(default_factory=list)
    education: list[EducationItem] = Field(default_factory=list)