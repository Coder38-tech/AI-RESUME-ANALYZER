import json
from typing import Any

from app.schemas.analysis import FeedbackReport, ScoreBreakdown
from app.schemas.job import ParsedJob
from app.schemas.resume import ParsedResume
from app.services.llm_client import GeminiClient

FEEDBACK_SYSTEM_PROMPT = (
    "You are a senior technical hiring manager and career coach. "
    "Generate honest, specific, and actionable resume feedback strictly grounded "
    "in the provided parsed resume, job description, scoring breakdown, and "
    "retrieved Qdrant evidence chunks.\n"
    "Follow these rules strictly:\n"
    "1. Never fabricate candidate skills, projects, metrics, or work history.\n"
    "2. Do not guess, infer, or calculate the candidate's current year of study "
    "(e.g., do not say 'first-year' or 'final-year'). Refer only to the degree "
    "and dates exactly as written in the resume.\n"
    "3. In `strengths`, explicitly reference the retrieved evidence chunks where "
    "available (name the project or role that proves each skill).\n"
    "4. In `resume_improvement_tips`, only suggest adding or rephrasing skills "
    "and tools that the candidate has genuinely used in their resume/projects. "
    "Never tell the candidate to list an unverified missing tool on their resume.\n"
    "5. Place genuinely missing tools and concepts into `suggested_learning_path`."
)


class FeedbackGenerator:
    def __init__(self, llm: GeminiClient) -> None:
        self.llm = llm

    def generate(
        self,
        resume: ParsedResume,
        job: ParsedJob,
        scores: ScoreBreakdown,
        evidence: dict[str, list[dict[str, Any]]] | None = None,
    ) -> FeedbackReport:
        evidence_block = json.dumps(evidence or {}, indent=2)
        prompt = (
            f"Candidate Resume (JSON):\n{resume.model_dump_json(indent=2)}\n\n"
            f"Target Job Description (JSON):\n{job.model_dump_json(indent=2)}\n\n"
            f"Deterministic Score Breakdown (JSON):\n{scores.model_dump_json(indent=2)}\n\n"
            f"Retrieved Qdrant Evidence Chunks (JSON):\n{evidence_block}\n\n"
            "Provide:\n"
            "1. A concise executive_summary of fit.\n"
            "2. Concrete strengths directly tied to the resume and retrieved evidence.\n"
            "3. skill_gaps_analysis addressing partial and missing skills (note where evidence is empty).\n"
            "4. Actionable resume_improvement_tips tailored to this exact JD.\n"
            "5. A prioritized suggested_learning_path to close the gaps."
        )
        return self.llm.generate_structured(
            prompt=prompt,
            schema=FeedbackReport,
            system_instruction=FEEDBACK_SYSTEM_PROMPT,
            temperature=0.2,
        )