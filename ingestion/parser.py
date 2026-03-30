"""
parser.py
---------
Reads raw HTML files saved by fetcher.py from data/raw/
Cleans the HTML and extracts plain readable text.
Saves cleaned output as JSON files in data/parsed/

What it removes:
  - <nav>, <header>, <footer>, <script>, <style> tags
  - Cookie banners, popups, ads
  - Empty lines and extra whitespace

What it keeps:
  - Headings (h1-h6)
  - Paragraphs
  - Tables (converted to readable text)
  - Lists (ul/ol)

Usage:
    python ingestion/parser.py

Requirements:
    pip install beautifulsoup4
"""

import json
import logging
from pathlib import Path

from bs4 import BeautifulSoup, Tag

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).resolve().parent.parent
RAW_DIR    = BASE_DIR / "data" / "raw"
PARSED_DIR = BASE_DIR / "data" / "parsed"
PARSED_DIR.mkdir(parents=True, exist_ok=True)

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ── Tags to remove entirely ───────────────────────────────────────────────────
# These tags and everything inside them will be deleted before parsing
JUNK_TAGS = [
    "nav", "header", "footer",           # site layout chrome
    "script", "style", "noscript",       # code and styles
    "iframe", "svg", "canvas",           # embedded media
    "form", "button", "input",           # interactive elements
    "aside",                             # sidebars
    "figure", "figcaption",              # image captions
]

# CSS classes / IDs that are typically junk (cookie banners, popups, ads)
JUNK_CLASS_KEYWORDS = [
    "cookie", "popup", "modal", "banner", "overlay",
    "advertisement", "social", "share", "subscribe",
    "newsletter", "breadcrumb", "pagination", "sidebar",
    "menu", "navbar", "topbar", "footer", "header",
]


# ── Helper: check if a tag is junk by its class or id ────────────────────────
def is_junk_by_class(tag) -> bool:
    if not hasattr(tag, 'attrs') or tag.attrs is None:
        return False
    classes = " ".join(tag.get("class", [])).lower()
    tag_id  = tag.get("id", "").lower()
    combined = classes + " " + tag_id
    return any(keyword in combined for keyword in JUNK_CLASS_KEYWORDS)


# ── Helper: convert a <table> to readable text ────────────────────────────────
def table_to_text(table: Tag) -> str:
    """
    Converts an HTML table into plain text.

    Example input (HTML table):
        | Exit Load | 1% if redeemed within 1 year |

    Example output (plain text):
        Exit Load: 1% if redeemed within 1 year
    """
    rows = []
    for tr in table.find_all("tr"):
        cells = [td.get_text(strip=True) for td in tr.find_all(["td", "th"])]
        # Filter out empty cells
        cells = [c for c in cells if c]
        if not cells:
            continue
        # If 2 columns → treat as "key: value"
        if len(cells) == 2:
            rows.append(f"{cells[0]}: {cells[1]}")
        else:
            # More columns → join with " | "
            rows.append(" | ".join(cells))
    return "\n".join(rows)


# ── Helper: convert a <ul>/<ol> list to readable text ────────────────────────
def list_to_text(ul: Tag) -> str:
    """
    Converts an HTML list into plain text lines.

    Example input:  <ul><li>No lock-in</li><li>Min ₹500</li></ul>
    Example output: - No lock-in\n- Min ₹500
    """
    items = []
    for li in ul.find_all("li", recursive=False):
        text = li.get_text(separator=" ", strip=True)
        if text:
            items.append(f"- {text}")
    return "\n".join(items)


# ── Core: clean one HTML string and return plain text ────────────────────────
def clean_html(raw_html: str) -> str:
    """
    Takes raw HTML string, removes junk, returns clean plain text.

    Steps:
    1. Parse with BeautifulSoup
    2. Remove junk tags (nav, footer, script etc.)
    3. Remove junk by CSS class/id (cookie banners etc.)
    4. Extract content tag by tag in document order
    5. Return joined plain text
    """
    soup = BeautifulSoup(raw_html, "html.parser")

    # Step 1: Remove known junk tags outright
    for tag_name in JUNK_TAGS:
        for tag in soup.find_all(tag_name):
            tag.decompose()  # removes the tag AND everything inside it

    # Step 2: Remove elements that look like junk by CSS class / id
    for tag in soup.find_all(True):           # True = every tag
        if is_junk_by_class(tag):
            tag.decompose()

    # Step 3: Find the main content area if it exists
    # Many sites wrap real content in <main> or <article>
    main_content = (
        soup.find("main") or
        soup.find("article") or
        soup.find(id="content") or
        soup.find(class_="content") or
        soup.find("body") or
        soup                             # fallback: whole document
    )

    # Step 4: Walk through tags in document order and extract text
    lines = []
    seen  = set()          # avoid duplicate lines

    for tag in main_content.find_all(
        ["h1", "h2", "h3", "h4", "h5", "h6",
         "p", "table", "ul", "ol", "dl"],
        recursive=True
    ):
        # Skip if this tag is nested inside another tag we already processed
        # (e.g. a <p> inside a <table> cell — handled by table_to_text)
        if tag.name == "p" and tag.find_parent("table"):
            continue
        if tag.name in ["ul", "ol"] and tag.find_parent("table"):
            continue

        # Extract text based on tag type
        if tag.name in ["h1", "h2", "h3", "h4", "h5", "h6"]:
            text = tag.get_text(strip=True)
            if text:
                text = f"\n## {text}"         # prefix headings for clarity

        elif tag.name == "p":
            text = tag.get_text(separator=" ", strip=True)

        elif tag.name == "table":
            text = table_to_text(tag)

        elif tag.name in ["ul", "ol"]:
            text = list_to_text(tag)

        elif tag.name == "dl":
            # Definition list: term + definition pairs
            pairs = []
            terms = tag.find_all("dt")
            defs  = tag.find_all("dd")
            for dt, dd in zip(terms, defs):
                pairs.append(
                    f"{dt.get_text(strip=True)}: {dd.get_text(strip=True)}"
                )
            text = "\n".join(pairs)

        else:
            continue

        # Clean up whitespace
        text = " ".join(text.split()) if tag.name == "p" else text
        text = text.strip()

        # Skip empty or very short lines (likely noise)
        if not text or len(text) < 10:
            continue

        # Skip duplicates
        if text in seen:
            continue
        seen.add(text)
        lines.append(text)

    return "\n\n".join(lines)


# ── Process one file ──────────────────────────────────────────────────────────
def parse_file(meta_path: Path) -> dict | None:
    """
    Reads a .meta.json + its .html file.
    Returns a parsed document dict or None if the file failed/missing.
    """
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    # Skip files that were not fetched successfully
    if meta["status"] != "ok":
        log.warning("SKIP (status=%s)  %s", meta["status"], meta["source_id"])
        return None

    # Find the corresponding HTML file
    html_file = meta_path.parent / meta["html_file"]
    if not html_file.exists():
        log.warning("SKIP (no html file)  %s", meta["source_id"])
        return None

    raw_html = html_file.read_text(encoding="utf-8")

    # Clean the HTML
    clean_text = clean_html(raw_html)

    if not clean_text.strip():
        log.warning("SKIP (empty after cleaning)  %s", meta["source_id"])
        return None

    log.info(
        "PARSED  %-40s  %d chars → %d chars",
        meta["source_id"],
        len(raw_html),
        len(clean_text),
    )

    # Return parsed document with full metadata
    return {
        "source_id"  : meta["source_id"],
        "amc"        : meta["amc"],
        "scheme"     : meta["scheme"],
        "scheme_type": meta["scheme_type"],
        "doc_type"   : meta["doc_type"],
        "url"        : meta["url"],
        "fetched_at" : meta["fetched_at"],
        "text"       : clean_text,
        "char_count" : len(clean_text),
    }


# ── Main ──────────────────────────────────────────────────────────────────────
def main() -> None:
    # Find all .meta.json files in data/raw/
    meta_files = sorted(RAW_DIR.glob("*.meta.json"))

    if not meta_files:
        log.error(
            "No .meta.json files found in %s. "
            "Run fetcher.py first.", RAW_DIR
        )
        return

    log.info("Found %d meta files to process", len(meta_files))

    stats = {"parsed": 0, "skipped": 0}

    for meta_path in meta_files:
        result = parse_file(meta_path)

        if result is None:
            stats["skipped"] += 1
            continue

        # Save parsed output as JSON
        out_path = PARSED_DIR / f"{result['source_id']}.parsed.json"
        out_path.write_text(
            json.dumps(result, indent=2, ensure_ascii=False),
            encoding="utf-8"
        )
        stats["parsed"] += 1

    # ── Summary ───────────────────────────────────────────────────────────────
    log.info("═" * 55)
    log.info("PARSE COMPLETE")
    log.info("  ✓ Parsed  : %d", stats["parsed"])
    log.info("  ✗ Skipped : %d", stats["skipped"])
    log.info("Output saved to : %s", PARSED_DIR)
    log.info("═" * 55)


if __name__ == "__main__":
    main()
