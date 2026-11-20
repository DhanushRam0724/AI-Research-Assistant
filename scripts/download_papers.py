import arxiv
import requests
import json
import os
import time
from tqdm import tqdm


# -----------------------------
# CONFIGURATION
# -----------------------------

QUERY = [
    '"Retrieval Augmented Generation"',
    '"Large Language Models" AND "question answering"',
    '"RAG" AND "academic papers"',
    '"LLM" AND "scientific literature"',
    '"LLM" AND "research assistant"',
    '"information retrieval" AND "large language models"',
    '"semantic search" AND "academic"',
]

MAX_PAPERS = 200

PAPER_DIR = "../data/papers"
METADATA_DIR = "../data/metadata"

os.makedirs(PAPER_DIR, exist_ok=True)
os.makedirs(METADATA_DIR, exist_ok=True)


# -----------------------------
# ARXIV SEARCH
# -----------------------------

client = arxiv.Client(
    page_size=100,
    delay_seconds=3,
    num_retries=3
)

search = arxiv.Search(
    query=QUERY,
    max_results=MAX_PAPERS,
    sort_by=arxiv.SortCriterion.Relevance
)


metadata = []

print(f"Downloading up to {MAX_PAPERS} papers...\n")


# -----------------------------
# DOWNLOAD PAPERS
# -----------------------------

for i, result in enumerate(
        tqdm(client.results(search), total=MAX_PAPERS),
        start=1
):

    paper_id = result.get_short_id()

    # Remove characters that can cause filename problems
    safe_id = paper_id.replace("/", "_")

    pdf_path = os.path.join(
        PAPER_DIR,
        f"{safe_id}.pdf"
    )

    # Skip if already downloaded
    if os.path.exists(pdf_path):

        print(f"Already exists: {safe_id}")

    else:

        try:

            response = requests.get(
                result.pdf_url,
                timeout=60
            )

            response.raise_for_status()

            with open(pdf_path, "wb") as f:
                f.write(response.content)

            print(f"Downloaded: {safe_id}")

            # Be respectful to arXiv servers
            time.sleep(1)

        except Exception as e:

            print(
                f"Failed to download {safe_id}: {e}"
            )

            continue

    # -----------------------------
    # SAVE METADATA
    # -----------------------------

    paper_data = {

        "id": paper_id,

        "title": result.title,

        "authors": [
            author.name
            for author in result.authors
        ],

        "abstract": result.summary,

        "published": (
            result.published.isoformat()
            if result.published
            else None
        ),

        "updated": (
            result.updated.isoformat()
            if result.updated
            else None
        ),

        "categories": result.categories,

        "pdf_url": result.pdf_url,

        "arxiv_url":
            f"https://arxiv.org/abs/{paper_id}",

        "pdf_path": pdf_path
    }

    metadata.append(paper_data)


# -----------------------------
# SAVE METADATA JSON
# -----------------------------

metadata_path = os.path.join(
    METADATA_DIR,
    "papers.json"
)

with open(
    metadata_path,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        metadata,
        f,
        indent=4,
        ensure_ascii=False
    )


print("\n--------------------------------")
print("DOWNLOAD COMPLETE")
print("--------------------------------")

print(f"Papers downloaded : {len(metadata)}")
print(f"Metadata saved     : {metadata_path}")