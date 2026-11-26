import json
import pickle
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


# ============================================
# PATHS
# ============================================

CHUNKS_FILE = Path("data/chunks/chunks.jsonl")

VECTOR_DIR = Path("data/vector_store")
VECTOR_DIR.mkdir(parents=True, exist_ok=True)

FAISS_FILE = VECTOR_DIR / "index.faiss"
METADATA_FILE = VECTOR_DIR / "metadata.pkl"


# ============================================
# LOAD CHUNKS
# ============================================

print("Loading chunks...")

chunks = []

with open(CHUNKS_FILE, "r", encoding="utf-8") as f:

    for line in f:
        chunks.append(json.loads(line))


print(f"Loaded {len(chunks)} chunks")


# ============================================
# LOAD EMBEDDING MODEL
# ============================================

print("\nLoading embedding model...")

model = SentenceTransformer(
    "BAAI/bge-small-en-v1.5"
)

print("Embedding model loaded")


# ============================================
# EXTRACT TEXT
# ============================================

texts = [
    chunk["text"]
    for chunk in chunks
]


# ============================================
# CREATE EMBEDDINGS
# ============================================

print("\nCreating embeddings...")

embeddings = model.encode(
    texts,
    batch_size=32,
    show_progress_bar=True,
    normalize_embeddings=True
)

embeddings = np.asarray(
    embeddings,
    dtype="float32"
)

print(
    f"Embedding shape: {embeddings.shape}"
)


# ============================================
# CREATE FAISS INDEX
# ============================================

dimension = embeddings.shape[1]

index = faiss.IndexFlatIP(dimension)

index.add(embeddings)


# ============================================
# SAVE FAISS INDEX
# ============================================

faiss.write_index(
    index,
    str(FAISS_FILE)
)


# ============================================
# SAVE METADATA
# ============================================

metadata = []

for chunk in chunks:

    metadata.append({
        "chunk_id": chunk["chunk_id"],
        "paper_id": chunk["paper_id"],
        "title": chunk["title"],
        "year": chunk["year"],
        "source": chunk["source"],
        "page": chunk["page"],
        "chunk_index": chunk["chunk_index"],
        "text": chunk["text"]
    })


with open(
    METADATA_FILE,
    "wb"
) as f:

    pickle.dump(
        metadata,
        f
    )


# ============================================
# DONE
# ============================================

print("\n===================================")
print("Vector database created")
print("===================================")

print(f"FAISS index : {FAISS_FILE}")
print(f"Metadata    : {METADATA_FILE}")
print(f"Vectors     : {index.ntotal}")
print(f"Dimension   : {dimension}")