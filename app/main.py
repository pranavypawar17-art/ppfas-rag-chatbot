"""
main.py
-------
FastAPI backend — the brain that wires everything together.

One endpoint: POST /chat
  Takes a user question, runs the full RAG pipeline,
  returns a cited factual answer.

Full flow:
  1. guardrails.check_input()       block PII / advice / performance
  2. retriever.retrieve()           find top 5 chunks from ChromaDB
  3. prompt_builder.build_messages() structure prompt for Gemini
  4. Gemini API call                get the answer
  5. guardrails.check_output()      verify response is safe
  6. Return answer + sources

Usage:
    uvicorn app.main:app --reload --port 8000

Then open: http://localhost:8000
API docs:  http://localhost:8000/docs

Requirements:
    pip install fastapi uvicorn slowapi google-generativeai python-dotenv
"""

import logging
import sys
import os
from pathlib import Path
from datetime import datetime, timezone

# Add project root to path so imports work
sys.path.append(str(Path(__file__).resolve().parent.parent))

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, HTMLResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
from dotenv import load_dotenv
from google import genai

from app.guardrails import check_input, check_output
from rag.retriever import retrieve
from rag.prompt_builder import build_messages

# ── Load environment variables ────────────────────────────────────────────────
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise ValueError(
        "GEMINI_API_KEY not found. "
        "Add it to your .env file as: GEMINI_API_KEY=your_key_here"
    )
client = genai.Client(api_key=GEMINI_API_KEY)

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ── Rate limiter ──────────────────────────────────────────────────────────────
# Limits each IP to 10 requests per minute
# Prevents abuse and API cost overruns
limiter = Limiter(key_func=get_remote_address)

# ── FastAPI app ───────────────────────────────────────────────────────────────
app = FastAPI(
    title       = "Facts-Only MF Assistant",
    description = "Answers factual questions about PPFAS mutual fund schemes "
                  "using verified sources. No investment advice.",
    version     = "1.0.0",
)

# Attach rate limiter to app
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# Allow frontend (index.html) to call the API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],      # in production, replace with your domain
    allow_methods=["POST", "GET"],
    allow_headers=["*"],
)

# ── Gemini model ──────────────────────────────────────────────────────────────
GEMINI_MODEL = "gemini-2.0-flash"     # fast + cost-effective


# ── Request / Response models ─────────────────────────────────────────────────
class ChatRequest(BaseModel):
    """What the frontend sends to /chat"""
    question: str


class SourceItem(BaseModel):
    """One source citation in the response"""
    url      : str
    scheme   : str
    doc_type : str
    score    : float


class ChatResponse(BaseModel):
    """What /chat sends back to the frontend"""
    answer    : str                  # the factual answer
    sources   : list[SourceItem]     # cited source URLs
    blocked   : bool                 # True if guardrails blocked the question
    block_reason: str | None         # why it was blocked (if blocked)
    has_stale : bool                 # True if any source is > 90 days old
    timestamp : str                  # when the response was generated


# ── Core: call Gemini with system + user prompt ───────────────────────────────
def call_gemini(system_prompt: str, user_message: str) -> str:
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=user_message,
        config=genai.types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=0.0,
            max_output_tokens=512,
        ),
    )
    return response.text


# ── Health check endpoint ─────────────────────────────────────────────────────
@app.get("/health")
def health_check():
    """Simple endpoint to verify the server is running."""
    return {
        "status"   : "ok",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model"    : GEMINI_MODEL,
    }


# ── Main chat endpoint ────────────────────────────────────────────────────────
@app.post("/chat", response_model=ChatResponse)
@limiter.limit("10/minute")
async def chat(request: Request, body: ChatRequest):
    """
    Main endpoint — takes a question, returns a cited factual answer.

    Rate limited to 10 requests per minute per IP.
    """
    question  = body.question.strip()
    timestamp = datetime.now(timezone.utc).isoformat()

    log.info("─── NEW QUESTION: '%s'", question[:80])

    # ── Step 1: Input guardrail ───────────────────────────────────────────
    input_check = check_input(question)

    if not input_check["allowed"]:
        log.info("BLOCKED at input — reason: %s", input_check["reason"])
        return ChatResponse(
            answer       = input_check["response"],
            sources      = [],
            blocked      = True,
            block_reason = input_check["reason"],
            has_stale    = False,
            timestamp    = timestamp,
        )

    # ── Step 2: Retrieve relevant chunks from ChromaDB ────────────────────
    try:
        chunks = retrieve(question)
    except Exception as exc:
        log.error("Retrieval failed: %s", exc)
        return ChatResponse(
            answer       = "Unable to search the knowledge base. Please try again.",
            sources      = [],
            blocked      = False,
            block_reason = None,
            has_stale    = False,
            timestamp    = timestamp,
        )

    if not chunks:
        return ChatResponse(
            answer       = "This information is not available in the verified "
                           "sources I have access to.",
            sources      = [],
            blocked      = False,
            block_reason = None,
            has_stale    = False,
            timestamp    = timestamp,
        )

    # ── Step 3: Build prompt ──────────────────────────────────────────────
    prompt_data = build_messages(question, chunks)

    # ── Step 4: Call Gemini ───────────────────────────────────────────────
    try:
        raw_answer = call_gemini(
            system_prompt = prompt_data["system"],
            user_message  = prompt_data["user"],
        )
        
    except Exception as exc:
        log.error("Gemini API call failed: %s", exc)
        return ChatResponse(
            answer       = "Unable to generate a response right now. Please try again.",
            sources      = [],
            blocked      = False,
            block_reason = None,
            has_stale    = False,
            timestamp    = timestamp,
        )

    # ── Step 5: Output guardrail ──────────────────────────────────────────
    output_check = check_output(raw_answer)

    if not output_check["allowed"]:
        log.warning("BLOCKED at output — reason: %s", output_check["reason"])
        return ChatResponse(
            answer       = output_check["response"],
            sources      = [],
            blocked      = True,
            block_reason = output_check["reason"],
            has_stale    = False,
            timestamp    = timestamp,
        )

    # ── Step 6: Build final answer ────────────────────────────────────────
    final_answer = output_check["response"]

    # Append any soft warnings (e.g. stale data warning)
    if output_check.get("warnings"):
        final_answer += "\n\n" + "\n".join(output_check["warnings"])

    # Build source list for the response
    sources = [
        SourceItem(
            url      = s["url"],
            scheme   = s["scheme"],
            doc_type = s["doc_type"],
            score    = s["score"],
        )
        for s in prompt_data["sources"]
    ]

    log.info("RESPONSE SENT — %d chars, %d sources", len(final_answer), len(sources))

    return ChatResponse(
        answer       = final_answer,
        sources      = sources,
        blocked      = False,
        block_reason = None,
        has_stale    = prompt_data["has_stale"],
        timestamp    = timestamp,
    )


# ── Serve frontend ────────────────────────────────────────────────────────────
# Serves index.html at http://localhost:8000
FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"

@app.get("/", response_class=HTMLResponse)
async def serve_frontend():
    """Serves the chat UI at the root URL."""
    index_file = FRONTEND_DIR / "index.html"
    if index_file.exists():
        return HTMLResponse(content=index_file.read_text(encoding="utf-8"))
    return HTMLResponse(content="<h2>Frontend not found. Place index.html in /frontend/</h2>")


# ── Run directly ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host    = "0.0.0.0",
        port    = 8000,
        reload  = True,       # auto-restart when you change code
    )
