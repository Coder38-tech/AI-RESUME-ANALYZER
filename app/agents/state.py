from typing import Any, TypedDict

from app.schemas.analysis import FeedbackReport, ScoreBreakdown
from app.schemas.job import ParsedJob
from app.schemas.resume import ParsedResume


class AnalysisState(TypedDict, total=False):
    resume_id: str
    resume_text: str
    job_text: str
    parsed_resume: ParsedResume
    parsed_job: ParsedJob
    evidence: dict[str, list[dict[str, Any]]]
    score_breakdown: ScoreBreakdown
    feedback: FeedbackReport