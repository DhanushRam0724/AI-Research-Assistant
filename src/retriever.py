import faiss
import pickle
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer


# ======================================
# PATHS
# ======================================

VECTOR_DIR = Path("data/vector_store")

FAISS_FILE = VECTOR_DIR / "index.faiss"
METADATA_FILE = VECTOR_DIR / "metadata.pkl"


# ======================================
# LOAD FAISS INDEX
# ======================================

print("Loading FAISS index...")

index = faiss.read_index(str(FAISS_FILE))


# ======================================
# LOAD METADATA
# ======================================

with open(METADATA_FILE, "rb") as f:
    metadata = pickle.load(f)

assert index.ntotal == len(metadata), (
    "FAISS index and metadata count do not match."
)


# ======================================
# LOAD EMBEDDING MODEL
# ======================================

print("Loading embedding model...")

model = SentenceTransformer(
    "BAAI/bge-small-en-v1.5"
)


# ======================================
# RETRIEVAL FUNCTION
# ======================================

def retrieve(query, top_k=5):

    # Encode user question
    query_embedding = model.encode(
        [query],
        normalize_embeddings=True
    )

    query_embedding = np.asarray(
        query_embedding,
        dtype="float32"
    )

    # Search FAISS
    scores, indices = index.search(
        query_embedding,
        min(top_k, index.ntotal)
    )

    results = []

    for score, idx in zip(scores[0], indices[0]):

        if idx == -1:
            continue

        chunk = metadata[int(idx)]

        results.append({
            "chunk_id": chunk["chunk_id"],
            "paper_id": chunk["paper_id"],
            "title": chunk["title"],
            "source": chunk["source"],
            "page": chunk["page"],
            "score": float(score),
            "text": chunk["text"]
        })

    return results


# ======================================
# TEST RETRIEVAL
# ======================================

if __name__ == "__main__":

    while True:

        query = input(
            "\nEnter research question (or 'exit'): "
        ).strip()

        if query.lower() == "exit":
            break

        if not query:
            continue

        results = retrieve(query, top_k=5)

        for i, result in enumerate(results, 1):

            print(f"\n{'=' * 55}")
            print(f"RESULT {i}")
            print(f"{'=' * 55}")

            print("Title:", result["title"])
            print("Page:", result["page"])
            print("Similarity:", round(result["score"], 4))
            print("Chunk ID:", result["chunk_id"])

            print("\nText:")
            print(result["text"][:800])