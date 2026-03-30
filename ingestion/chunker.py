"""
chunker.py
----------
Reads parsed .json files from data/parsed/
Splits the clean text into overlapping chunks of ~400 tokens each.
Saves all chunks into a single file: data/chunks/all_chunks.json

Why chunks?
  The AI cannot search a 5000-word document efficiently.
  Smaller chunks (400 tokens) = more precise answers.
  Overlap (50 tokens) = no fact gets cut in half between chunks.

Usage:
    python ingestion/chunker.py

Requirements:
    pip install tiktoken
"""

import json
import logging
import uuid
from pathlib import Path

import tiktoken

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).resolve().parent.parent
PARSED_DIR = BASE_DIR / "data" / "parsed"
CHUNKS_DIR = BASE_DIR / "data" / "chunks"
CHUNKS_DIR.mkdir(parents=True, exist_ok=True)

ALL_CHUNKS_FILE = CHUNKS_DIR / "all_chunks.json"

# ── Config ────────────────────────────────────────────────────────────────────
CHUNK_SIZE    = 400    # max tokens per chunk
CHUNK_OVERLAP = 50     # tokens shared between consecutive chunks
MIN_CHUNK_TOKENS = 30  # throw away chunks smaller than this (likely noise)

# Tokenizer — use cl100k_base (same as GPT-4 / Gemini approximation)
TOKENIZER = tiktoken.get_encoding("cl100k_base")

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ── Core: split text into overlapping token chunks ────────────────────────────
def split_into_chunks(text: str) -> list[str]:
    """
    Splits a long text string into a list of smaller strings.
    Each string is at most CHUNK_SIZE tokens.
    Consecutive chunks share CHUNK_OVERLAP tokens.

    Example (with tiny numbers for clarity):
      CHUNK_SIZE=10, OVERLAP=3, tokens=[1,2,3,4,5,6,7,8,9,10,11,12]

      Chunk 1: tokens 0-9   → "word1 word2 ... word10"
      Chunk 2: tokens 7-16  → "word8 word9 word10 word11 word12"
                ↑ starts 3 tokens back = overlap

    Real numbers: CHUNK_SIZE=400, OVERLAP=50
    """
    # Convert entire text to a list of token IDs
    all_tokens = TOKENIZER.encode(text)
    total      = len(all_tokens)

    if total == 0:
        return []

    chunks     = []
    start      = 0

    while start < total:
        end = min(start + CHUNK_SIZE, total)

        # Decode this slice of tokens back to a string
        chunk_tokens = all_tokens[start:end]
        chunk_text   = TOKENIZER.decode(chunk_tokens).strip()

        if len(chunk_tokens) >= MIN_CHUNK_TOKENS:
            chunks.append(chunk_text)

        # Move start forward — but step back by OVERLAP to create the overlap
        start += CHUNK_SIZE - CHUNK_OVERLAP

        # Safety: if we're near the end and the remaining tokens
        # are too small to form a new chunk, stop
        if start >= total:
            break

    return chunks


# ── Build chunk object with full metadata ────────────────────────────────────
def build_chunk_objects(parsed_doc: dict) -> list[dict]:
    """
    Takes one parsed document dict and returns a list of chunk dicts.

    Each chunk dict looks like:
    {
        "chunk_id"   : "unique-uuid",
        "source_id"  : "ppfas_flexi_main",
        "amc"        : "PPFAS Mutual Fund",
        "scheme"     : "Parag Parikh Flexi Cap Fund",
        "scheme_type": "Flexi Cap",
        "doc_type"   : "scheme_overview",
        "url"        : "https://amc.ppfas.com/...",
        "fetched_at" : "2024-01-01T...",
        "chunk_index": 0,           ← position of this chunk in the document
        "total_chunks": 5,          ← how many chunks this document produced
        "text"       : "Exit load is 1% if redeemed within 1 year...",
        "token_count": 387
    }
    """
    text_chunks = split_into_chunks(parsed_doc["text"])

    if not text_chunks:
        return []

    total = len(text_chunks)
    result = []

    for idx, chunk_text in enumerate(text_chunks):
        token_count = len(TOKENIZER.encode(chunk_text))

        chunk = {
            "chunk_id"   : str(uuid.uuid4()),   # unique ID for vector DB
            "source_id"  : parsed_doc["source_id"],
            "amc"        : parsed_doc["amc"],
            "scheme"     : parsed_doc["scheme"],
            "scheme_type": parsed_doc["scheme_type"],
            "doc_type"   : parsed_doc["doc_type"],
            "url"        : parsed_doc["url"],
            "fetched_at" : parsed_doc["fetched_at"],
            "chunk_index": idx,
            "total_chunks": total,
            "text"       : chunk_text,
            "token_count": token_count,
        }
        result.append(chunk)

    return result


# ── Main ──────────────────────────────────────────────────────────────────────
def main() -> None:
    parsed_files = sorted(PARSED_DIR.glob("*.parsed.json"))

    if not parsed_files:
        log.error(
            "No .parsed.json files found in %s. "
            "Run parser.py first.", PARSED_DIR
        )
        return

    log.info("Found %d parsed files to chunk", len(parsed_files))

    all_chunks = []
    stats = {
        "files_processed": 0,
        "files_skipped"  : 0,
        "total_chunks"   : 0,
    }

    for parsed_path in parsed_files:
        parsed_doc = json.loads(parsed_path.read_text(encoding="utf-8"))

        # Skip empty documents
        if not parsed_doc.get("text", "").strip():
            log.warning("SKIP (empty text)  %s", parsed_doc.get("source_id"))
            stats["files_skipped"] += 1
            continue

        chunks = build_chunk_objects(parsed_doc)

        if not chunks:
            log.warning("SKIP (no chunks)  %s", parsed_doc.get("source_id"))
            stats["files_skipped"] += 1
            continue

        log.info(
            "CHUNKED  %-40s  → %d chunks",
            parsed_doc["source_id"],
            len(chunks),
        )

        all_chunks.extend(chunks)
        stats["files_processed"] += 1
        stats["total_chunks"]    += len(chunks)

    # Save all chunks into one file
    ALL_CHUNKS_FILE.write_text(
        json.dumps(all_chunks, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    # ── Summary ───────────────────────────────────────────────────────────────
    log.info("═" * 55)
    log.info("CHUNK COMPLETE")
    log.info("  ✓ Files processed : %d", stats["files_processed"])
    log.info("  ✗ Files skipped   : %d", stats["files_skipped"])
    log.info("  ✓ Total chunks    : %d", stats["total_chunks"])
    log.info("  Avg chunks/file   : %.1f",
             stats["total_chunks"] / max(stats["files_processed"], 1))
    log.info("Output saved to     : %s", ALL_CHUNKS_FILE)
    log.info("═" * 55)


if __name__ == "__main__":
    main()
