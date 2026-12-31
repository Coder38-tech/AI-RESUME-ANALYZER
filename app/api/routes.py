from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status

from app.core.exceptions import (
    EmptyPDFError,
    InvalidPDFError,
    LLMError,
    PDFSizeLimitError,
)
from app.schemas.analysis import AnalysisResponse
from app.services.embeddings import EmbeddingService
from app.services.extractor import Extractor
from app.services.feedback import FeedbackGenerator
from app.services.llm_client import GeminiClient
from app.services.pdf_parser import extract_text_from_bytes
from app.services.scorer import CompatibilityScorer

router = APIRouter()

# Lazily initialized singletons so the app boots fast and reuses loaded models
_llm_client: GeminiClient | None = None
_embedder: EmbeddingService | None = None


def get_llm() -> GeminiClient:
    global _llm_client
    if _llm_client is None:
        _llm_client = GeminiClient()
    return _llm_client


def get_embedder() -> EmbeddingService:
    global _embedder
    if _embedder is None:
        _embedder = EmbeddingService()
    return _embedder


@router.get("/health", tags=["System"])
def health_check() -> dict[str, str]:
    return {"status": "ok"}


@router.post(
    "/api/v1/analyze",
    response_model=AnalysisResponse,
    tags=["Analysis"],
)
async def analyze_resume(
    resume: UploadFile = File(..., description="Candidate resume as a PDF file"),
    job_description: str = Form(..., description="Target job description text"),
) -> AnalysisResponse:
    if not resume.filename or not resume.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only PDF files are supported.",
        )

    jd_text = job_description.strip()
    if len(jd_text) < 20:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Job description is too short. Please provide at least 20 characters.",
        )

    pdf_bytes = await resume.read()

    try:
        resume_text = extract_text_from_bytes(pdf_bytes)

        llm = get_llm()
        extractor = Extractor(llm)
        parsed_resume = extractor.extract_resume(resume_text)
        parsed_job = extractor.extract_job(jd_text)

        scorer = CompatibilityScorer(get_embedder())
        score_breakdown = scorer.score(parsed_resume, parsed_job)

        feedback_gen = FeedbackGenerator(llm)
        feedback = feedback_gen.generate(parsed_resume, parsed_job, score_breakdown)

        return AnalysisResponse(
            parsed_resume=parsed_resume,
            parsed_job=parsed_job,
            score_breakdown=score_breakdown,
            feedback=feedback,
        )
    except (InvalidPDFError, EmptyPDFError, PDFSizeLimitError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=exc.message,
        ) from exc
    except LLMError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=exc.message,
        ) from exc