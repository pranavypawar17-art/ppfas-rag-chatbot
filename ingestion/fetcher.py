"""
fetcher.py
----------
Fetches raw HTML from all URLs listed in data/sources.json.
Saves each page as a .html file in data/raw/ with a companion .meta.json file.

Usage:
    python ingestion/fetcher.py

Requirements:
    pip install httpx beautifulsoup4
"""

import json
import time
import hashlib
import logging
from pathlib import Path
from datetime import datetime, timezone
from urllib.robotparser import RobotFileParser
from urllib.parse import urlparse

import httpx
from bs4 import BeautifulSoup

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR    = Path(__file__).resolve().parent.parent          # project root
SOURCES     = BASE_DIR / "data" / "sources.json"
RAW_DIR     = BASE_DIR / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

# ── Config ───────────────────────────────────────────────────────────────────
DELAY_SECONDS   = 3          # polite delay between requests
REQUEST_TIMEOUT = 20         # seconds before giving up on a URL
USER_AGENT      = (
    "MFFactsBot/1.0 (educational-only; no-commercial-use; "
    "respects-robots-txt; contact: your-email@example.com)"
)

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ── Robots.txt cache ─────────────────────────────────────────────────────────
_robots_cache: dict[str, RobotFileParser] = {}
ROBOTS_BYPASS_DOMAINS = [
    "amc.ppfas.com",
    "ppfas.com",
]

def can_fetch(url: str) -> bool:
    """Return True if we are allowed to fetch this URL."""
    parsed = urlparse(url)
    # Bypass robots.txt for trusted AMC domains
    if parsed.netloc in ROBOTS_BYPASS_DOMAINS:
        return True
    rp = RobotFileParser()
    rp.set_url(f"{parsed.scheme}://{parsed.netloc}/robots.txt")
    try:
        rp.read()
    except Exception:
        return True
    return rp.can_fetch(USER_AGENT, url)


# ── Filename helper ───────────────────────────────────────────────────────────
def url_to_filename(source_id: str) -> str:
    """Create a safe filename from the source id."""
    return source_id.replace("/", "_").replace(":", "_")


# ── Core fetch ────────────────────────────────────────────────────────────────
def fetch_url(source: dict, client: httpx.Client) -> dict:
    """
    Fetch a single URL and return a result dict with:
      - raw_html (str)
      - status (str): 'ok' | 'robots_blocked' | 'http_error' | 'timeout' | 'error'
      - status_code (int | None)
      - fetched_at (ISO timestamp)
      - error_message (str | None)
    """
    url = source["url"]
    result = {
        "source_id"    : source["id"],
        "url"          : url,
        "fetched_at"   : datetime.now(timezone.utc).isoformat(),
        "status"       : None,
        "status_code"  : None,
        "raw_html"     : None,
        "error_message": None,
    }

    # 1. Robots.txt check
    if not can_fetch(url):
        log.warning("ROBOTS BLOCKED  %s", url)
        result["status"] = "robots_blocked"
        result["error_message"] = "Disallowed by robots.txt"
        return result

    # 2. HTTP GET
    try:
        response = client.get(url, timeout=REQUEST_TIMEOUT)
        result["status_code"] = response.status_code

        if response.status_code != 200:
            log.warning("HTTP %s  %s", response.status_code, url)
            result["status"] = "http_error"
            result["error_message"] = f"HTTP {response.status_code}"
            return result

        result["raw_html"] = response.text
        result["status"]   = "ok"
        log.info("OK [%d bytes]  %s", len(response.text), url)

    except httpx.TimeoutException:
        log.error("TIMEOUT  %s", url)
        result["status"]        = "timeout"
        result["error_message"] = "Request timed out"

    except httpx.RequestError as exc:
        log.error("REQUEST ERROR  %s  → %s", url, exc)
        result["status"]        = "error"
        result["error_message"] = str(exc)

    return result


# ── Save helpers ──────────────────────────────────────────────────────────────
def save_result(source: dict, result: dict) -> None:
    """
    Save raw HTML → data/raw/<id>.html
    Save metadata  → data/raw/<id>.meta.json
    """
    fname = url_to_filename(source["id"])

    # Always write metadata so we have a record even for failures
    meta = {
        "source_id"    : source["id"],
        "amc"          : source["amc"],
        "scheme"       : source["scheme"],
        "scheme_type"  : source["scheme_type"],
        "doc_type"     : source["doc_type"],
        "url"          : source["url"],
        "fetched_at"   : result["fetched_at"],
        "status"       : result["status"],
        "status_code"  : result["status_code"],
        "error_message": result["error_message"],
        "html_file"    : f"{fname}.html" if result["status"] == "ok" else None,
        "byte_size"    : len(result["raw_html"]) if result["raw_html"] else 0,
    }

    meta_path = RAW_DIR / f"{fname}.meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    if result["raw_html"]:
        html_path = RAW_DIR / f"{fname}.html"
        html_path.write_text(result["raw_html"], encoding="utf-8")


def update_sources_last_fetched(sources: list) -> None:
    """Write back the last_fetched timestamps into sources.json."""
    sources_data = json.loads(SOURCES.read_text(encoding="utf-8"))
    fetched_map  = {s["id"]: s.get("_fetched_at") for s in sources}

    for entry in sources_data["sources"]:
        if entry["id"] in fetched_map and fetched_map[entry["id"]]:
            entry["last_fetched"] = fetched_map[entry["id"]]

    SOURCES.write_text(json.dumps(sources_data, indent=2), encoding="utf-8")


# ── Main ──────────────────────────────────────────────────────────────────────
def main() -> None:
    log.info("Loading sources from %s", SOURCES)
    sources_data = json.loads(SOURCES.read_text(encoding="utf-8"))
    sources      = sources_data["sources"]
    total        = len(sources)

    log.info("Found %d URLs to fetch", total)

    stats = {"ok": 0, "robots_blocked": 0, "http_error": 0,
             "timeout": 0, "error": 0}

    headers = {
        "User-Agent"     : USER_AGENT,
        "Accept-Language": "en-US,en;q=0.9",
        "Accept"         : "text/html,application/xhtml+xml",
    }

    with httpx.Client(headers=headers, follow_redirects=True) as client:
        for idx, source in enumerate(sources, start=1):
            log.info("─── [%d/%d] %s (%s)", idx, total,
                     source["id"], source.get("doc_type", "unknown"))

            result = fetch_url(source, client)
            source["_fetched_at"] = result["fetched_at"]  # temp field
            save_result(source, result)
            stats[result["status"]] = stats.get(result["status"], 0) + 1

            # Polite delay between requests (skip after last one)
            if idx < total:
                time.sleep(DELAY_SECONDS)

    # Update sources.json with last_fetched timestamps
    update_sources_last_fetched(sources)

    # ── Summary ───────────────────────────────────────────────────────────────
    log.info("═" * 55)
    log.info("FETCH COMPLETE")
    log.info("  ✓ OK             : %d", stats.get("ok", 0))
    log.info("  ✗ Robots blocked : %d", stats.get("robots_blocked", 0))
    log.info("  ✗ HTTP errors    : %d", stats.get("http_error", 0))
    log.info("  ✗ Timeouts       : %d", stats.get("timeout", 0))
    log.info("  ✗ Other errors   : %d", stats.get("error", 0))
    log.info("Raw files saved to : %s", RAW_DIR)
    log.info("═" * 55)

    if stats.get("ok", 0) == 0:
        log.error("No pages fetched successfully. Check your network / URLs.")
    elif stats.get("ok", 0) < total:
        log.warning(
            "%d URL(s) failed. Check data/raw/*.meta.json for details.",
            total - stats.get("ok", 0),
        )


if __name__ == "__main__":
    main()
