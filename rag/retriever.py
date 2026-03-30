"""
retriever.py — fixed for google-genai package
"""
import logging
from datetime import datetime, timezone, timedelta
from pathlib import Path
from google import genai
from dotenv import load_dotenv
import os
import chromadb

load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY not found in .env file")

client = genai.Client(api_key=GEMINI_API_KEY)

BASE_DIR   = Path(__file__).resolve().parent.parent
CHROMA_DIR = BASE_DIR / "data" / "chromadb"

COLLECTION_NAME = "mf_facts"
EMBEDDING_MODEL = "gemini-embedding-001"
TOP_K           = 5
STALENESS_DAYS  = 90

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

_chroma_client     = None
_chroma_collection = None


def get_collection():
    global _chroma_client, _chroma_collection
    if _chroma_collection is not None:
        return _chroma_collection
    if not CHROMA_DIR.exists():
        raise FileNotFoundError(f"ChromaDB not found at {CHROMA_DIR}. Run embedder.py first.")
    _chroma_client     = chromadb.PersistentClient(path=str(CHROMA_DIR))
    _chroma_collection = _chroma_client.get_collection(name=COLLECTION_NAME)
    log.info("ChromaDB loaded — %d embeddings", _chroma_collection.count())
    return _chroma_collection


def embed_query(question: str) -> list[float]:
    result = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=question,
    )
    return result.embeddings[0].values


def is_stale(fetched_at: str) -> bool:
    try:
        fetched_date = datetime.fromisoformat(fetched_at)
        age          = datetime.now(timezone.utc) - fetched_date
        return age > timedelta(days=STALENESS_DAYS)
    except Exception:
        return False


def retrieve(question: str) -> list[dict]:
    if not question or not question.strip():
        return []

    log.info("Searching for: '%s'", question[:80])

    try:
        query_embedding = embed_query(question)
    except Exception as exc:
        log.error("Failed to embed question: %s", exc)
        return []

    try:
        collection = get_collection()
        results    = collection.query(
            query_embeddings=[query_embedding],
            n_results=TOP_K,
            include=["documents", "metadatas", "distances"],
        )
    except Exception as exc:
        log.error("ChromaDB search failed: %s", exc)
        return []

    chunks    = []
    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    for doc, meta, distance in zip(documents, metadatas, distances):
        score = 1 - (distance / 2)
        chunk = {
            "text"       : doc,
            "source_id"  : meta.get("source_id", ""),
            "amc"        : meta.get("amc", ""),
            "scheme"     : meta.get("scheme", ""),
            "scheme_type": meta.get("scheme_type", ""),
            "doc_type"   : meta.get("doc_type", ""),
            "url"        : meta.get("url", ""),
            "fetched_at" : meta.get("fetched_at", ""),
            "score"      : round(score, 4),
            "is_stale"   : is_stale(meta.get("fetched_at", "")),
        }
        chunks.append(chunk)

    for i, c in enumerate(chunks, 1):
        log.info("  #%d  score=%.3f  scheme=%-35s  doc=%s", i, c["score"], c["scheme"], c["doc_type"])

    return chunks


if __name__ == "__main__":
    test_questions = [
        "What is the exit load for Parag Parikh Flexi Cap Fund?",
        "Who is the fund manager of PPFAS ELSS?",
        "What is the minimum investment amount?",
        "Is there a lock-in period for ELSS?",
    ]
    for q in test_questions:
        print(f"\n{'─'*60}\nQ: {q}")
        results = retrieve(q)
        if results:
            top = results[0]
            print(f"Top match (score={top['score']}):")
            print(f"  Scheme  : {top['scheme']}")
            print(f"  URL     : {top['url']}")
            print(f"  Text    : {top['text'][:200]}...")
