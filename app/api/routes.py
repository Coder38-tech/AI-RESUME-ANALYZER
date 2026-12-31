import uuid

from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status

from app.agents.workflow import build_analysis_graph
from app.core.exceptions import (
    EmptyPDFError,
    InvalidPDFError,
    LLMError,
    PDFSizeLimitError,
)
from app.schemas.analysis import AnalysisResponse
from app.services.embeddings import EmbeddingService
from app.services.llm_client import GeminiClient
from app.services.pdf_parser import extract_text_from_bytes
from app.vectorstore.qdrant_store import QdrantStore

router = APIRouter()

_llm_client: GeminiClient | None = None
_embedder: EmbeddingService | None = None
_qdrant_store: QdrantStore | None = None
_analysis_graph = None


def get_analysis_graph():
    global _llm_client, _embedder, _qdrant_store, _analysis_graph
    if _analysis_graph is None:
        _llm_client = GeminiClient()
        _embedder = EmbeddingService()
        _qdrant_store = QdrantStore(_embedder)
        _analysis_graph = build_analysis_graph(
            llm=_llm_client,
            embedder=_embedder,
            qdrant_store=_qdrant_store,
        )
    return _analysis_graph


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
        graph = get_analysis_graph()

        result = graph.invoke(
            {
                "resume_id": str(uuid.uuid4()),
                "resume_text": resume_text,
                "job_text": jd_text,
            }
        )

        return AnalysisResponse(
            parsed_resume=result["parsed_resume"],
            parsed_job=result["parsed_job"],
            score_breakdown=result["score_breakdown"],
            feedback=result["feedback"],
            evidence=result.get("evidence", {}),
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