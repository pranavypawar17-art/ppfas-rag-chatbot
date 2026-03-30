"""
embedder.py — fixed for google-genai package
"""
import json
import logging
import time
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

BASE_DIR        = Path(__file__).resolve().parent.parent
ALL_CHUNKS_FILE = BASE_DIR / "data" / "chunks" / "all_chunks.json"
CHROMA_DIR      = BASE_DIR / "data" / "chromadb"
CHROMA_DIR.mkdir(parents=True, exist_ok=True)

COLLECTION_NAME = "mf_facts"
EMBEDDING_MODEL = "gemini-embedding-001"
BATCH_SIZE      = 10
DELAY_PER_BATCH = 1.0

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


def get_embedding(text: str) -> list[float]:
    result = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=text,
    )
    return result.embeddings[0].values


def embed_batch(chunks: list[dict]) -> list:
    embeddings = []
    for chunk in chunks:
        try:
            embedding = get_embedding(chunk["text"])
            embeddings.append(embedding)
        except Exception as exc:
            log.warning("Embedding failed for chunk %s: %s. Retrying...", chunk["chunk_id"], exc)
            time.sleep(2)
            try:
                embedding = get_embedding(chunk["text"])
                embeddings.append(embedding)
            except Exception as exc2:
                log.error("Embedding failed again for chunk %s: %s. Skipping.", chunk["chunk_id"], exc2)
                embeddings.append(None)
    return embeddings


def build_chroma_metadata(chunk: dict) -> dict:
    return {
        "source_id"  : chunk["source_id"],
        "amc"        : chunk.get("amc", ""),
        "scheme"     : chunk["scheme"],
        "scheme_type": chunk["scheme_type"],
        "doc_type"   : chunk["doc_type"],
        "url"        : chunk["url"],
        "fetched_at" : chunk["fetched_at"],
        "chunk_index": chunk["chunk_index"],
        "token_count": chunk["token_count"],
    }


def main() -> None:
    if not ALL_CHUNKS_FILE.exists():
        log.error("all_chunks.json not found. Run chunker.py first.")
        return

    all_chunks = json.loads(ALL_CHUNKS_FILE.read_text(encoding="utf-8"))
    log.info("Loaded %d chunks", len(all_chunks))

    chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection    = chroma_client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    existing_ids = set(collection.get(include=[])["ids"])
    new_chunks   = [c for c in all_chunks if c["chunk_id"] not in existing_ids]
    log.info("%d new chunks to embed", len(new_chunks))

    if not new_chunks:
        log.info("Nothing new to embed.")
        return

    total         = len(new_chunks)
    stored_count  = 0
    skipped_count = 0

    for batch_start in range(0, total, BATCH_SIZE):
        batch      = new_chunks[batch_start : batch_start + BATCH_SIZE]
        batch_num  = (batch_start // BATCH_SIZE) + 1
        total_batches = (total + BATCH_SIZE - 1) // BATCH_SIZE

        log.info("Batch %d/%d — embedding %d chunks...", batch_num, total_batches, len(batch))
        embeddings = embed_batch(batch)

        ids        = []
        embed_vecs = []
        documents  = []
        metadatas  = []

        for chunk, embedding in zip(batch, embeddings):
            if embedding is None:
                skipped_count += 1
                continue
            ids.append(chunk["chunk_id"])
            embed_vecs.append(embedding)
            documents.append(chunk["text"])
            metadatas.append(build_chroma_metadata(chunk))

        if ids:
            collection.add(
                ids=ids,
                embeddings=embed_vecs,
                documents=documents,
                metadatas=metadatas,
            )
            stored_count += len(ids)
            log.info("  ✓ Stored %d embeddings", len(ids))

        if batch_start + BATCH_SIZE < total:
            time.sleep(DELAY_PER_BATCH)

    log.info("═" * 55)
    log.info("EMBED COMPLETE")
    log.info("  ✓ New chunks stored : %d", stored_count)
    log.info("  ✗ Chunks skipped    : %d", skipped_count)
    log.info("  Total in ChromaDB   : %d", collection.count())
    log.info("  DB saved to         : %s", CHROMA_DIR)
    log.info("═" * 55)


if __name__ == "__main__":
    main()
