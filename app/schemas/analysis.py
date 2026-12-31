from pydantic import BaseModel, Field
from typing import Any
from app.schemas.job import ParsedJob
from app.schemas.resume import ParsedResume


class SkillMatchItem(BaseModel):
    skill: str
    best_resume_match: str = ""
    similarity: float = 0.0
    status: str  # "matched", "partial", or "missing"


class ScoreBreakdown(BaseModel):
    overall_score: float = Field(ge=0.0, le=100.0)
    required_skills_score: float = Field(ge=0.0, le=100.0)
    preferred_skills_score: float = Field(ge=0.0, le=100.0)
    experience_alignment_score: float = Field(ge=0.0, le=100.0)
    matched_skills: list[SkillMatchItem] = Field(default_factory=list)
    partial_skills: list[SkillMatchItem] = Field(default_factory=list)
    missing_skills: list[SkillMatchItem] = Field(default_factory=list)


class FeedbackReport(BaseModel):
    executive_summary: str = Field(default="")
    strengths: list[str] = Field(default_factory=list)
    skill_gaps_analysis: list[str] = Field(default_factory=list)
    resume_improvement_tips: list[str] = Field(default_factory=list)
    suggested_learning_path: list[str] = Field(default_factory=list)


class AnalysisResponse(BaseModel):
    parsed_resume: ParsedResume
    parsed_job: ParsedJob
    score_breakdown: ScoreBreakdown
    feedback: FeedbackReport

class AnalysisResponse(BaseModel):
    parsed_resume: ParsedResume
    parsed_job: ParsedJob
    score_breakdown: ScoreBreakdown
    feedback: FeedbackReport
    evidence: dict[str, list[dict[str, Any]]] = Field(default_factory=dict)