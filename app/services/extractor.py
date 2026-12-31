from app.schemas.job import ParsedJob
from app.schemas.resume import ParsedResume
from app.services.llm_client import GeminiClient

RESUME_SYSTEM_PROMPT = (
    "You are an expert technical recruiter and data extractor. "
    "Extract only facts explicitly present in the resume text. "
    "Do not invent, infer, or assume skills, tools, roles, or achievements "
    "that are not written in the text. If a field is missing, leave it empty."
)

JOB_SYSTEM_PROMPT = (
    "You are an expert technical recruiter and data extractor. "
    "Extract only requirements and details explicitly stated in the job description. "
    "Follow these rules strictly:\n"
    "1. Separate mandatory technical skills into `required_skills` and nice-to-have "
    "technical skills into `preferred_skills`.\n"
    "2. Split compound skill phrases into short, atomic items of 1 to 3 words each. "
    "For example, split 'Transformers, Attention Mechanisms and Large Language Models' "
    "into ['Transformers', 'Attention Mechanisms', 'Large Language Models'].\n"
    "3. Put non-technical traits (such as communication, analytical thinking, teamwork, "
    "or problem-solving) into `soft_skills`, NOT `required_skills`.\n"
    "4. Do not invent requirements not present in the text."
)


class Extractor:
    def __init__(self, llm: GeminiClient) -> None:
        self.llm = llm

    def extract_resume(self, resume_text: str) -> ParsedResume:
        prompt = f"Extract structured data from this resume:\n\n{resume_text}"
        return self.llm.generate_structured(
            prompt=prompt,
            schema=ParsedResume,
            system_instruction=RESUME_SYSTEM_PROMPT,
            temperature=0.0,
        )

    def extract_job(self, job_text: str) -> ParsedJob:
        prompt = f"Extract structured data from this job description:\n\n{job_text}"
        return self.llm.generate_structured(
            prompt=prompt,
            schema=ParsedJob,
            system_instruction=JOB_SYSTEM_PROMPT,
            temperature=0.0,
        )