from pathlib import Path
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


class VectorStore:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
        self.index = None
        self.documents = []

    def build(self, documents: list[dict]):
        texts = [d["text"] for d in documents]
        vectors = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False).astype("float32")
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)
        self.documents = documents
        return self

    def search(self, query: str, k: int = 5) -> list[dict]:
        if self.index is None:
            raise RuntimeError("Vector index has not been built.")
        q = self.model.encode([query], normalize_embeddings=True, show_progress_bar=False).astype("float32")
        scores, ids = self.index.search(q, min(k, len(self.documents)))
        results = []
        for score, idx in zip(scores[0], ids[0]):
            if idx >= 0:
                item = dict(self.documents[idx])
                item["score"] = float(score)
                results.append(item)
        return results

    def save(self, index_path: str | Path, docs_path: str | Path):
        faiss.write_index(self.index, str(index_path))
        np.save(docs_path, np.array(self.documents, dtype=object), allow_pickle=True)

    def load(self, index_path: str | Path, docs_path: str | Path):
        self.index = faiss.read_index(str(index_path))
        self.documents = np.load(docs_path, allow_pickle=True).tolist()
        return self
