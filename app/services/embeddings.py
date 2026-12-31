import numpy as np
from sentence_transformers import SentenceTransformer

from app.core.config import settings


class EmbeddingService:
    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or settings.embedding_model
        self._model: SentenceTransformer | None = None

    @property
    def model(self) -> SentenceTransformer:
        if self._model is None:
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        vectors = self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return vectors

    def cosine_similarity(self, text_a: str, text_b: str) -> float:
        if not text_a.strip() or not text_b.strip():
            return 0.0
        vecs = self.encode([text_a, text_b])
        score = float(np.dot(vecs[0], vecs[1]))
        return round(max(0.0, min(1.0, score)), 4)

    def similarity_matrix(
        self, sources: list[str], targets: list[str]
    ) -> np.ndarray:
        if not sources or not targets:
            return np.empty((len(sources), len(targets)), dtype=np.float32)
        src_vecs = self.encode(sources)
        tgt_vecs = self.encode(targets)
        return np.matmul(src_vecs, tgt_vecs.T)