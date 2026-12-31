from typing import Any

from langgraph.graph import END, START, StateGraph

from app.agents.state import AnalysisState
from app.services.embeddings import EmbeddingService
from app.services.extractor import Extractor
from app.services.feedback import FeedbackGenerator
from app.services.llm_client import GeminiClient
from app.services.scorer import CompatibilityScorer
from app.vectorstore.qdrant_store import QdrantStore
from app.vectorstore.retriever import EvidenceRetriever


MIN_EVIDENCE_SCORE = 0.30


def build_analysis_graph(
    llm: GeminiClient,
    embedder: EmbeddingService,
    qdrant_store: QdrantStore,
):
    extractor = Extractor(llm)
    retriever = EvidenceRetriever(qdrant_store)
    scorer = CompatibilityScorer(embedder)
    feedback_gen = FeedbackGenerator(llm)

    def extract_node(state: AnalysisState) -> dict[str, Any]:
        parsed_resume = extractor.extract_resume(state["resume_text"])
        parsed_job = extractor.extract_job(state["job_text"])
        return {
            "parsed_resume": parsed_resume,
            "parsed_job": parsed_job,
        }

    def index_and_retrieve_node(state: AnalysisState) -> dict[str, Any]:
        resume_id = state.get("resume_id", "default")
        parsed_resume = state["parsed_resume"]
        parsed_job = state["parsed_job"]

        retriever.index_resume(parsed_resume, resume_id=resume_id)

        queries = list(dict.fromkeys(parsed_job.required_skills + parsed_job.responsibilities[:5]))
        raw_evidence = retriever.retrieve_evidence(
            queries=queries,
            resume_id=resume_id,
            top_k=2,
        )

        # Filter out low-relevance nearest neighbors (e.g., unrelated skills)
        filtered_evidence = {
            q: [hit for hit in hits if hit.get("score", 0.0) >= MIN_EVIDENCE_SCORE]
            for q, hits in raw_evidence.items()
        }
        return {"evidence": filtered_evidence}

    def score_node(state: AnalysisState) -> dict[str, Any]:
        score_breakdown = scorer.score(state["parsed_resume"], state["parsed_job"])
        return {"score_breakdown": score_breakdown}

    def feedback_node(state: AnalysisState) -> dict[str, Any]:
        feedback = feedback_gen.generate(
            resume=state["parsed_resume"],
            job=state["parsed_job"],
            scores=state["score_breakdown"],
            evidence=state.get("evidence", {}),
        )
        return {"feedback": feedback}

    graph = StateGraph(AnalysisState)
    graph.add_node("extract", extract_node)
    graph.add_node("index_and_retrieve", index_and_retrieve_node)
    graph.add_node("score", score_node)
    graph.add_node("feedback", feedback_node)

    graph.add_edge(START, "extract")
    graph.add_edge("extract", "index_and_retrieve")
    graph.add_edge("index_and_retrieve", "score")
    graph.add_edge("score", "feedback")
    graph.add_edge("feedback", END)

    return graph.compile()