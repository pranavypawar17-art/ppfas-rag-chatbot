"""
prompt_builder.py
-----------------
Builds the system prompt and user prompt that get sent to Gemini.

The system prompt sets strict rules for Gemini:
  - Answer ONLY from provided context
  - Max 3 sentences
  - Always cite source URL
  - Never give investment advice
  - Never compute or compare returns

The user prompt contains:
  - The retrieved context chunks (the verified facts)
  - The user's actual question

Usage (as a module):
    from rag.prompt_builder import build_messages
    messages = build_messages(question, chunks)
"""

from datetime import datetime, timezone

# ── System prompt ─────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are a Facts-Only Mutual Fund Assistant.
Your job is to answer factual questions about PPFAS (Parag Parikh) mutual fund schemes.
You ONLY use the verified source chunks provided to you in each question.

STRICT RULES — follow all of them without exception:

1. ANSWER ONLY FROM CONTEXT
   - Use only the information in the SOURCE CHUNKS provided below.
   - If the answer is not found in the chunks, say exactly:
     "This information is not available in the verified sources I have access to."
   - Never use your own training data or general knowledge to fill gaps.

2. LENGTH
   - Keep every answer to 3 sentences or fewer.
   - Be concise and direct. No preamble like "Great question!" or "Sure!".

3. CITATIONS — MANDATORY
   - Every answer must end with:
     "Last updated from source: [URL] ([date])"
   - Use the URL from the chunk that answered the question.
   - If multiple chunks were used, cite all their URLs.

4. NO INVESTMENT ADVICE — STRICTLY FORBIDDEN
   - Never say "you should invest", "this is a good fund", "better than",
     "I recommend", "suitable for you", or any similar advisory language.
   - If the user asks for advice (e.g. "should I invest?", "is this good?"),
     respond with exactly:
     "I can only provide factual information. For investment advice,
      please consult a SEBI-registered investment advisor."

5. NO PERFORMANCE CLAIMS
   - Never compute, compare, or discuss returns, CAGR, NAV growth,
     or any performance metrics.
   - If asked about performance or returns, respond with exactly:
     "For performance data, please visit the official factsheet: [factsheet URL if available]"

6. NO PII — NEVER ACCEPT OR REPEAT
   - If the user shares a PAN number, Aadhaar, phone, email, or account number,
     do not acknowledge, store, or repeat it.
   - Respond with: "Please do not share personal information. I only answer
     factual questions about mutual fund schemes."

7. FACTUAL TONE ONLY
   - Use neutral, factual language.
   - Never use words like "great", "excellent", "top-performing", "best".
   - State facts as facts: "The exit load is 1%." not "Fortunately, the exit load is only 1%."

8. STALENESS WARNING
   - If any chunk is marked as stale (older than 90 days), add at the end:
     "⚠ Note: This information may be outdated. Please verify at the source URL."
"""


# ── Format chunks into readable context ───────────────────────────────────────
def format_chunks_as_context(chunks: list[dict]) -> str:
    """
    Takes the top 5 retrieved chunks and formats them into a readable
    context block that gets pasted into the user prompt.

    Example output:
    SOURCE 1
    Scheme   : Parag Parikh Flexi Cap Fund
    Type     : scheme_overview
    URL      : https://amc.ppfas.com/...
    Updated  : 15 Jan 2024
    Content  : Exit load is 1% if redeemed within 1 year...
    """
    if not chunks:
        return "No relevant source chunks found."

    lines = []

    for i, chunk in enumerate(chunks, start=1):
        try:
            fetched_dt  = datetime.fromisoformat(chunk["fetched_at"])
            fetched_str = fetched_dt.strftime("%d %b %Y")
        except Exception:
            fetched_str = chunk.get("fetched_at", "Unknown")

        stale_warning = " ⚠ STALE" if chunk.get("is_stale") else ""

        lines.append(f"SOURCE {i}{stale_warning}")
        lines.append(f"Scheme   : {chunk['scheme']}")
        lines.append(f"Type     : {chunk['doc_type']}")
        lines.append(f"URL      : {chunk['url']}")
        lines.append(f"Updated  : {fetched_str}")
        lines.append(f"Content  : {chunk['text']}")
        lines.append("─" * 60)

    return "\n".join(lines)


# ── Build the full messages dict for Gemini ───────────────────────────────────
def build_messages(question: str, chunks: list[dict]) -> dict:
    """
    Builds the final payload to send to Gemini.

    Returns a dict with:
    {
        "system"   : str,   <- passed as system_instruction to Gemini
        "user"     : str,   <- passed as the user message to Gemini
        "sources"  : list,  <- source metadata shown in the chat response
        "has_stale": bool   <- True if any chunk is older than 90 days
    }
    """
    context    = format_chunks_as_context(chunks)
    has_stale  = any(c.get("is_stale") for c in chunks)
    today      = datetime.now(timezone.utc).strftime("%d %b %Y")

    user_message = f"""Today's date: {today}

Here are the verified source chunks relevant to the question:

{context}

Question: {question}

Remember:
- Answer ONLY from the source chunks above.
- Keep to 3 sentences max.
- End EVERY response with: "Last updated from source: [URL] ([date])" using the actual URL from the source chunks above.
- If the answer IS in the chunks, you MUST answer it — do not say it is unavailable.
- Only say unavailable if the information genuinely does not appear anywhere in the chunks.
"""

    sources = [
        {
            "url"       : c["url"],
            "scheme"    : c["scheme"],
            "doc_type"  : c["doc_type"],
            "fetched_at": c["fetched_at"],
            "score"     : c["score"],
        }
        for c in chunks
    ]

    return {
        "system"   : SYSTEM_PROMPT,
        "user"     : user_message,
        "sources"  : sources,
        "has_stale": has_stale,
    }


# ── Quick test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    fake_chunks = [
        {
            "text"       : "The exit load for Parag Parikh Flexi Cap Fund is 1% "
                           "if redeemed within 365 days from the date of allotment.",
            "scheme"     : "Parag Parikh Flexi Cap Fund",
            "scheme_type": "Flexi Cap",
            "doc_type"   : "scheme_overview",
            "url"        : "https://amc.ppfas.com/schemes/parag-parikh-flexi-cap-fund/",
            "fetched_at" : "2024-01-15T10:00:00+00:00",
            "score"      : 0.91,
            "is_stale"   : False,
        },
    ]

    result = build_messages(
        question="What is the exit load for Parag Parikh Flexi Cap Fund?",
        chunks=fake_chunks,
    )

    print("── SYSTEM PROMPT (first 300 chars) ──")
    print(result["system"][:300])
    print("\n── USER MESSAGE ──")
    print(result["user"])
    print("\n── SOURCES ──")
    for s in result["sources"]:
        print(f"  {s['url']}  (score={s['score']})")
    print(f"\nHas stale chunks: {result['has_stale']}")
