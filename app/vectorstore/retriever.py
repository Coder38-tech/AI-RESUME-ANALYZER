from app.schemas.resume import ParsedResume
from app.services.embeddings import EmbeddingService
from app.vectorstore.chunker import chunk_resume
from app.vectorstore.qdrant_store import QdrantStore


class EvidenceRetriever:
    def __init__(self, store: QdrantStore) -> None:
        self.store = store

    def index_resume(self, resume: ParsedResume, resume_id: str = "default") -> int:
        chunks = chunk_resume(resume, resume_id=resume_id)
        return self.store.index_chunks(chunks, resume_id=resume_id)

    def retrieve_evidence(
        self,
        queries: list[str],
        resume_id: str = "default",
        top_k: int = 2,
    ) -> dict[str, list[dict]]:
        evidence: dict[str, list[dict]] = {}
        for query in queries:
            if query.strip():
                evidence[query] = self.store.search(
                    query=query,
                    resume_id=resume_id,
                    top_k=top_k,
                )
        return evidence