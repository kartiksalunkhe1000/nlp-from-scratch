"""Day 7: Tiny Offline RAG Pipeline Demo (Pure Python + NumPy).

Simulates the full pipeline without needing API keys, FAISS, or Chroma:
Load Documents -> Split with Overlap -> Embed -> L2 Similarity Search -> Retrieve top-k!
"""

from dataclasses import dataclass
import numpy as np


@dataclass
class Document:
    """Same simple structure LangChain loaders produce."""

    page_content: str
    metadata: dict


def split_text_with_overlap(text: str, chunk_size: int = 80, overlap: int = 20) -> list[str]:
    """Slice text into overlapping chunks (like pizza slices sharing a bite!)."""
    step = max(1, chunk_size - overlap)
    chunks = []
    for start in range(0, len(text), step):
        chunk = text[start : start + chunk_size].strip()
        if chunk:
            chunks.append(chunk)
        if start + chunk_size >= len(text):
            break
    return chunks


# Tiny 3-dim semantic space: [drink/food, coding/ai, vehicles]
KEYWORDS = {
    "chai": [0.95, 0.05, 0.0],
    "coffee": [0.9, 0.05, 0.0],
    "drink": [0.9, 0.0, 0.0],
    "rag": [0.0, 0.95, 0.0],
    "faiss": [0.0, 0.9, 0.0],
    "vector": [0.0, 0.85, 0.0],
    "llm": [0.0, 0.9, 0.0],
    "truck": [0.0, 0.0, 0.95],
    "car": [0.0, 0.0, 0.9],
}


def embed_text(text: str) -> np.ndarray:
    """Toy keyword embedding so similar meanings sit close together."""
    words = text.lower().replace(".", "").replace(",", "").split()
    hits = [np.array(KEYWORDS[w]) for w in words if w in KEYWORDS]
    if not hits:
        return np.array([0.05, 0.05, 0.05])
    return np.mean(hits, axis=0)


class MiniVectorStore:
    """Mini in-memory FAISS/Chroma simulator using L2 distance (lower = better match!)."""

    def __init__(self, docs: list[Document]) -> None:
        self.docs = docs
        self.vectors = np.array([embed_text(d.page_content) for d in docs])

    def similarity_search_with_score(self, query: str, k: int = 2) -> list[tuple[Document, float]]:
        q_vec = embed_text(query)
        distances = np.linalg.norm(self.vectors - q_vec, axis=1)
        top_indices = np.argsort(distances)[:k]
        return [(self.docs[i], float(distances[i])) for i in top_indices]


if __name__ == "__main__":
    print("=== 1. Splitting with Overlap (Pizza Analogy!) ===")
    sample = "abcdefghij"
    print("  'abcdefghij' (size=4, overlap=1) ->", split_text_with_overlap(sample, chunk_size=4, overlap=1))

    print("\n=== 2. Load -> Split -> Embed -> Store ===")
    notes = [
        Document("Hot chai and coffee are my favorite morning drink.", {"source": "life.txt", "id": 1}),
        Document("RAG uses vector search in FAISS so an LLM answers from real docs.", {"source": "rag.txt", "id": 2}),
        Document("A big truck moves heavy cargo while a car is quick in traffic.", {"source": "auto.txt", "id": 3}),
        Document("Embedding turns words into vector numbers inside FAISS or Chroma.", {"source": "db.txt", "id": 4}),
    ]
    store = MiniVectorStore(notes)
    print(f"  Indexed {len(notes)} documents into MiniVectorStore (dim={store.vectors.shape[1]}).")

    print("\n=== 3. Similarity Search with L2 Distance (Lower = Closer Match!) ===")
    for query in ["How does RAG help an LLM?", "Suggest a warm drink"]:
        print(f"\n  Query: '{query}'")
        for doc, dist in store.similarity_search_with_score(query, k=2):
            print(f"    distance={dist:.3f} | {doc.metadata['source']} -> {doc.page_content}")
