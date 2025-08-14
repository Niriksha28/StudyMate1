from typing import List, Dict, Any

import numpy as np
from sentence_transformers import SentenceTransformer

try:
    import faiss
except Exception as exc:  # pragma: no cover
    raise RuntimeError(
        "FAISS is required but not installed or failed to import. Ensure 'faiss-cpu' is installed."
    ) from exc


def _normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-12
    return vectors / norms


class EmbeddingIndex:
    """In-memory FAISS index with SentenceTransformers embeddings.

    Uses cosine similarity via inner product on L2-normalized vectors.
    """

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        self.dimension = self.model.get_sentence_embedding_dimension()
        self.index = faiss.IndexFlatIP(self.dimension)
        self.text_store: List[str] = []
        self.meta_store: List[Dict[str, Any]] = []

    def _embed(self, texts: List[str]) -> np.ndarray:
        embeddings = self.model.encode(texts, batch_size=32, show_progress_bar=False, convert_to_numpy=True, normalize_embeddings=False)
        embeddings = embeddings.astype("float32")
        embeddings = _normalize(embeddings)
        return embeddings

    def add_documents(self, chunks: List[Dict[str, Any]]) -> None:
        if not chunks:
            return
        texts = [c["text"] for c in chunks]
        metas = [c.get("metadata", {}) for c in chunks]
        vectors = self._embed(texts)
        self.index.add(vectors)
        self.text_store.extend(texts)
        self.meta_store.extend(metas)

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        if not query or not query.strip():
            return []
        if self.index.ntotal == 0:
            return []
        q_vec = self._embed([query])
        scores, indices = self.index.search(q_vec, min(top_k, self.index.ntotal))
        results: List[Dict[str, Any]] = []
        for rank, (idx, score) in enumerate(zip(indices[0], scores[0])):
            if idx == -1:
                continue
            results.append(
                {
                    "text": self.text_store[idx],
                    "metadata": self.meta_store[idx],
                    "score": float(score),
                    "rank": rank + 1,
                }
            )
        return results


