"""Evaluate the existing FAISS retriever without calling the Gemini API.

Run from the project root:
    python src/evaluate_rag.py --mode inspect
    # Manually label relevant_chunk_ids in evaluation/test_questions.json
    python src/evaluate_rag.py --mode evaluate

A query is scored only if its relevant_chunk_ids list is nonempty.
Chunk-level recall assumes all relevant chunks for that query have been labeled.
"""

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from retriever import retrieve  # noqa: E402

QUESTIONS_FILE = ROOT / "evaluation" / "test_questions.json"
RESULTS_FILE = ROOT / "evaluation" / "evaluation_results.json"
INSPECTION_FILE = ROOT / "evaluation" / "retrieval_candidates.json"


def load_questions():
    with QUESTIONS_FILE.open(encoding="utf-8") as f:
        questions = json.load(f)
    if not isinstance(questions, list):
        raise ValueError("test_questions.json must contain a JSON list")
    return questions


def reciprocal_rank(retrieved_ids, relevant_ids, k):
    for rank, chunk_id in enumerate(retrieved_ids[:k], start=1):
        if chunk_id in relevant_ids:
            return 1.0 / rank
    return 0.0


def metrics_at_k(retrieved_ids, relevant_ids, k):
    hits = len(set(retrieved_ids[:k]) & relevant_ids)
    return {
        f"precision@{k}": hits / k,
        f"recall@{k}": hits / len(relevant_ids),
        f"mrr@{k}": reciprocal_rank(retrieved_ids, relevant_ids, k),
        f"hit_rate@{k}": float(hits > 0),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["inspect", "evaluate"], default="inspect")
    parser.add_argument("--top-k", type=int, default=10)
    args = parser.parse_args()
    if args.top_k < 10:
        parser.error("--top-k must be at least 10 to compute Recall@10")

    questions = load_questions()
    rows = []
    scored = []
    skipped = []

    for item in questions:
        qid = item["id"]
        question = item["question"]
        results = retrieve(question, top_k=args.top_k)
        retrieved_ids = [r["chunk_id"] for r in results]
        candidates = [
            {
                "rank": i,
                "chunk_id": r["chunk_id"],
                "paper_id": r["paper_id"],
                "title": r["title"],
                "page": r["page"],
                "score": round(float(r["score"]), 6),
                "text": r["text"],
            }
            for i, r in enumerate(results, start=1)
        ]
        row = {"id": qid, "question": question, "candidates": candidates}
        if args.mode == "evaluate":
            relevant = set(item.get("relevant_chunk_ids") or [])
            if relevant:
                row["metrics"] = {
                    **metrics_at_k(retrieved_ids, relevant, 5),
                    **metrics_at_k(retrieved_ids, relevant, 10),
                }
                scored.append(row["metrics"])
            else:
                row["status"] = "unlabeled_skipped"
                skipped.append(qid)
        rows.append(row)
        print(f"{qid}: retrieved {len(results)} chunks" + (" (unlabeled)" if qid in skipped else ""))

    if args.mode == "inspect":
        INSPECTION_FILE.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nReview candidate texts in {INSPECTION_FILE}")
        print("Add all known relevant chunk IDs to each question's relevant_chunk_ids list.")
        print("Important: judging only top-10 candidates yields incomplete relevance labels;")
        print("Recall@K is then only recall against the labeled pool, not true corpus recall.")
        return

    averages = {}
    if scored:
        for key in scored[0]:
            averages[key] = round(sum(row[key] for row in scored) / len(scored), 4)

    output = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "top_k": args.top_k,
        "questions_total": len(questions),
        "questions_scored": len(scored),
        "questions_unlabeled_skipped": skipped,
        "macro_average": averages,
        "per_question": rows,
        "caveat": "Recall@K is valid as corpus recall only if relevant_chunk_ids exhaustively identify relevant chunks. Incomplete labels yield pooled recall.",
    }
    RESULTS_FILE.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nScored {len(scored)} / {len(questions)} questions")
    for name, value in averages.items():
        print(f"{name}: {value:.4f}")
    print(f"Saved: {RESULTS_FILE}")
    if not scored:
        print("No questions labeled yet. Fill relevant_chunk_ids before interpreting metrics.")


if __name__ == "__main__":
    main()
