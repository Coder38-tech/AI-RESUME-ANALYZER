from app.schemas.analysis import FeedbackReport, ScoreBreakdown
from app.schemas.job import ParsedJob
from app.schemas.resume import ParsedResume
from app.services.llm_client import GeminiClient

FEEDBACK_SYSTEM_PROMPT = (
    "You are a senior technical hiring manager and career coach. "
    "Generate honest, specific, and actionable resume feedback strictly grounded "
    "in the provided parsed resume, job description, and scoring breakdown. "
    "Never fabricate candidate skills, projects, or work history."
)


class FeedbackGenerator:
    def __init__(self, llm: GeminiClient) -> None:
        self.llm = llm

    def generate(
        self,
        resume: ParsedResume,
        job: ParsedJob,
        scores: ScoreBreakdown,
    ) -> FeedbackReport:
        prompt = (
            f"Candidate Resume (JSON):\n{resume.model_dump_json(indent=2)}\n\n"
            f"Target Job Description (JSON):\n{job.model_dump_json(indent=2)}\n\n"
            f"Deterministic Score Breakdown (JSON):\n{scores.model_dump_json(indent=2)}\n\n"
            "Provide:\n"
            "1. A concise executive_summary of fit.\n"
            "2. Concrete strengths directly tied to the resume.\n"
            "3. skill_gaps_analysis addressing partial and missing skills.\n"
            "4. Actionable resume_improvement_tips tailored to this exact JD.\n"
            "5. A prioritized suggested_learning_path to close the gaps."
        )
        return self.llm.generate_structured(
            prompt=prompt,
            schema=FeedbackReport,
            system_instruction=FEEDBACK_SYSTEM_PROMPT,
            temperature=0.2,
        )