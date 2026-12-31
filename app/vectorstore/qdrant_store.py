import uuid
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
)

from app.core.config import settings
from app.services.embeddings import EmbeddingService
from app.vectorstore.chunker import ResumeChunk


class QdrantStore:
    def __init__(
        self,
        embedder: EmbeddingService,
        path: str | None = None,
        collection_name: str | None = None,
    ) -> None:
        self.embedder = embedder
        self.path = path or settings.qdrant_path
        self.collection_name = collection_name or settings.qdrant_collection
        self.client = QdrantClient(path=self.path)
        self._vector_size: int | None = None

    def _get_vector_size(self) -> int:
        if self._vector_size is None:
            sample = self.embedder.encode(["dimension probe"])
            self._vector_size = int(sample.shape[1])
        return self._vector_size

    def ensure_collection(self) -> None:
        collections = [c.name for c in self.client.get_collections().collections]
        if self.collection_name not in collections:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=self._get_vector_size(),
                    distance=Distance.COSINE,
                ),
            )

    def index_chunks(self, chunks: list[ResumeChunk], resume_id: str = "default") -> int:
        if not chunks:
            return 0
        self.ensure_collection()

        # Clear older chunks for the same resume_id so re-uploads stay clean
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=Filter(
                must=[
                    FieldCondition(
                        key="resume_id",
                        match=MatchValue(value=resume_id),
                    )
                ]
            ),
        )

        texts = [c.text for c in chunks]
        vectors = self.embedder.encode(texts)

        points: list[PointStruct] = []
        for chunk, vec in zip(chunks, vectors):
            point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk.chunk_id))
            payload = {
                "chunk_id": chunk.chunk_id,
                "section": chunk.section,
                "title": chunk.title,
                "text": chunk.text,
                **chunk.metadata,
            }
            points.append(
                PointStruct(
                    id=point_id,
                    vector=vec.tolist(),
                    payload=payload,
                )
            )

        self.client.upsert(collection_name=self.collection_name, points=points)
        return len(points)

    def search(
        self,
        query: str,
        resume_id: str = "default",
        top_k: int = 3,
    ) -> list[dict]:
        self.ensure_collection()
        query_vec = self.embedder.encode([query])[0].tolist()

        results = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vec,
            query_filter=Filter(
                must=[
                    FieldCondition(
                        key="resume_id",
                        match=MatchValue(value=resume_id),
                    )
                ]
            ),
            limit=top_k,
        )

        matches: list[dict] = []
        for point in results.points:
            payload = point.payload or {}
            matches.append(
                {
                    "score": round(float(point.score), 4),
                    "section": payload.get("section", ""),
                    "title": payload.get("title", ""),
                    "text": payload.get("text", ""),
                }
            )
        return matches

    def close(self) -> None:
        self.client.close()