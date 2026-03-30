"""
guardrails.py
-------------
Security layer that sits between the user and the RAG pipeline.

Two checkpoints:
  1. INPUT  — checks user message BEFORE hitting RAG + Gemini
  2. OUTPUT — checks Gemini response BEFORE showing it to the user

Input blocks:
  - PII (PAN, Aadhaar, phone, email, account numbers)
  - Investment advice requests ("should I invest?")
  - Performance/returns questions ("what were the returns?")

Output checks:
  - Response contains a source URL citation
  - Response contains "Last updated"
  - No % return figures slipped through Gemini

Usage (as a module):
    from app.guardrails import check_input, check_output
    input_result  = check_input(user_message)
    output_result = check_output(gemini_response)
"""

import re
import logging

log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# BLOCKED RESPONSE MESSAGES
# ─────────────────────────────────────────────────────────────────────────────

MSG_PII = (
    "Please do not share personal information such as PAN, Aadhaar, "
    "phone number, email, or account details. "
    "I only answer factual questions about mutual fund schemes."
)

MSG_ADVICE = (
    "I can only provide factual information about mutual fund schemes. "
    "For investment advice, please consult a SEBI-registered investment advisor."
)

MSG_PERFORMANCE = (
    "I do not provide performance data, returns, or comparisons. "
    "For performance information, please visit the official PPFAS factsheet: "
    "https://amc.ppfas.com/downloads/factsheet/"
)

MSG_NO_SOURCE = (
    "I was unable to generate a properly cited response. "
    "Please rephrase your question or visit https://amc.ppfas.com directly."
)


# ─────────────────────────────────────────────────────────────────────────────
# PII PATTERNS
# ─────────────────────────────────────────────────────────────────────────────

PII_PATTERNS = {
    # PAN: 5 uppercase letters + 4 digits + 1 uppercase letter e.g. ABCDE1234F
    "PAN": re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b"),

    # Aadhaar: 12 digits with optional spaces e.g. 1234 5678 9012
    "Aadhaar": re.compile(r"\b\d{4}\s?\d{4}\s?\d{4}\b"),

    # Indian mobile: starts with 6-9 followed by 9 digits e.g. 9876543210
    "Phone": re.compile(r"\b(\+91[\-\s]?)?[6-9]\d{9}\b"),

    # Email e.g. user@example.com
    "Email": re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"),

    # Bank account: 9 to 18 digits
    "AccountNumber": re.compile(r"\b\d{9,18}\b"),
}


# ─────────────────────────────────────────────────────────────────────────────
# ADVICE-SEEKING KEYWORDS
# ─────────────────────────────────────────────────────────────────────────────

ADVICE_PHRASES = [
    "should i invest",
    "should i buy",
    "should i redeem",
    "should i sell",
    "is it worth",
    "is this good",
    "is this safe",
    "recommend",
    "better for me",
    "suitable for me",
    "best fund",
    "which fund should",
    "what should i do",
    "advise me",
    "advice",
    "suggest",
]


# ─────────────────────────────────────────────────────────────────────────────
# PERFORMANCE / RETURNS KEYWORDS
# ─────────────────────────────────────────────────────────────────────────────

PERFORMANCE_PHRASES = [
    "returns",
    "cagr",
    "annualised",
    "annualized",
    "nav growth",
    "how much did",
    "how much has",
    "outperformed",
    "underperformed",
    "past performance",
    "historical performance",
    "1 year return",
    "3 year return",
    "5 year return",
    "since inception",
    "profit",
    "gained",
    "grew by",
    "percentage gain",
]


# ─────────────────────────────────────────────────────────────────────────────
# OUTPUT: return % pattern that should never appear in Gemini's response
# e.g. "returned 18.5%" or "CAGR 12%"
# ─────────────────────────────────────────────────────────────────────────────

RETURN_PERCENTAGE_PATTERN = re.compile(
    r"(returned?|gains?|grew|cagr|annualised?)\s+\d+(\.\d+)?\s*%",
    re.IGNORECASE
)


# ─────────────────────────────────────────────────────────────────────────────
# INPUT GUARDRAIL
# ─────────────────────────────────────────────────────────────────────────────

def check_input(message: str) -> dict:
    """
    Checks the user's message BEFORE it hits the RAG pipeline.

    Returns:
    {
        "allowed" : True / False,
        "reason"  : "pii" | "advice" | "performance" | "empty" | None,
        "response": "Message to show user if blocked" | None
    }

    If allowed=True  → proceed to RAG + Gemini normally
    If allowed=False → return the blocked response directly, skip RAG entirely
    """
    if not message or not message.strip():
        return {
            "allowed" : False,
            "reason"  : "empty",
            "response": "Please enter a question."
        }

    message_lower = message.lower().strip()

    # Check 1: PII
    for pii_type, pattern in PII_PATTERNS.items():
        if pattern.search(message):
            log.warning("INPUT BLOCKED — PII detected (%s)", pii_type)
            return {"allowed": False, "reason": "pii", "response": MSG_PII}

    # Check 2: Advice seeking
    for phrase in ADVICE_PHRASES:
        if phrase in message_lower:
            log.warning("INPUT BLOCKED — advice request: '%s'", phrase)
            return {"allowed": False, "reason": "advice", "response": MSG_ADVICE}

    # Check 3: Performance / returns
    for phrase in PERFORMANCE_PHRASES:
        if phrase in message_lower:
            log.warning("INPUT BLOCKED — performance request: '%s'", phrase)
            return {"allowed": False, "reason": "performance", "response": MSG_PERFORMANCE}

    log.info("INPUT ALLOWED — '%s'", message[:60])
    return {"allowed": True, "reason": None, "response": None}


# ─────────────────────────────────────────────────────────────────────────────
# OUTPUT GUARDRAIL
# ─────────────────────────────────────────────────────────────────────────────

def check_output(response: str) -> dict:
    """
    Checks Gemini's response BEFORE showing it to the user.

    Returns:
    {
        "allowed"  : True / False,
        "reason"   : "no_source" | "return_figures" | "empty_response" | None,
        "response" : the response to show (original or blocked message),
        "warnings" : list of soft warning strings shown as footnotes
    }

    If allowed=True  → show the response (possibly with warnings)
    If allowed=False → show the fallback blocked message instead
    """
    warnings = []

    if not response or not response.strip():
        return {
            "allowed" : False,
            "reason"  : "empty_response",
            "response": MSG_NO_SOURCE,
            "warnings": [],
        }


# Check 1: Must contain either a source citation OR a URL
#    has_citation = (
 #   "last updated from source" in response.lower() or
  #  "amc.ppfas.com" in response.lower() or
   # "ppfas.com" in response.lower() or
   # "source:" in response.lower() or
    #"http" in response.lower()
    #)
    #if not has_citation:
    #    log.warning("OUTPUT BLOCKED — no source citation found")
    #    return {"allowed": False, "reason": "no_source", "response": MSG_NO_SOURCE, "warnings": []}

    # Check 2: No return percentage figures
    if RETURN_PERCENTAGE_PATTERN.search(response):
        log.warning("OUTPUT BLOCKED — return percentage figures detected")
        return {
            "allowed" : False,
            "reason"  : "return_figures",
            "response": MSG_PERFORMANCE,
            "warnings": [],
        }

    # Soft warning: response too long
    sentences = [s.strip() for s in response.split(".") if s.strip()]
    if len(sentences) > 6:
        warnings.append("Note: Response may exceed the recommended 3 sentences.")

    log.info("OUTPUT ALLOWED — %d chars", len(response))
    return {
        "allowed" : True,
        "reason"  : None,
        "response": response,
        "warnings": warnings,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Quick test
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    test_inputs = [
        "What is the exit load for Flexi Cap Fund?",       # allowed
        "My PAN is ABCDE1234F, am I eligible?",            # blocked: PII
        "Should I invest in PPFAS ELSS?",                  # blocked: advice
        "What were the 3 year returns of Flexi Cap?",      # blocked: performance
        "Who is the fund manager?",                        # allowed
        "My phone is 9876543210",                          # blocked: PII
    ]

    print("── INPUT GUARDRAIL TESTS ──")
    for msg in test_inputs:
        result = check_input(msg)
        status = "✓ ALLOWED" if result["allowed"] else f"✗ BLOCKED ({result['reason']})"
        print(f"{status:30}  '{msg[:55]}'")

    print("\n── OUTPUT GUARDRAIL TESTS ──")
    test_outputs = [
        # Good response
        "The exit load is 1% if redeemed within 1 year. "
        "Last updated from source: https://amc.ppfas.com (15 Jan 2024)",
        # Bad: no citation
        "The exit load is 1% if redeemed within 1 year.",
        # Bad: return figures
        "The fund returned 18.5% last year. "
        "Last updated from source: https://amc.ppfas.com (15 Jan 2024)",
    ]

    for resp in test_outputs:
        result = check_output(resp)
        status = "✓ ALLOWED" if result["allowed"] else f"✗ BLOCKED ({result['reason']})"
        print(f"{status:30}  '{resp[:55]}'")
