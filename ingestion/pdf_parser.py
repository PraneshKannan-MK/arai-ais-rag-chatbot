"""
PDF Parser for ARAI AIS Documents.

AIS docs are technical PDFs with:
 - Numbered clauses (4.5.1, 5.0, etc.)
 - Dense tables (emission limits, test values)
 - Cross-references ("see clause 4.2", "as per AIS-007")
 - Mixed text + scanned pages (older standards)
 - Headers/footers with AIS codes

Strategy:
 1. pdfplumber for text + table extraction (fast, accurate for digital PDFs)
 2. PyMuPDF (fitz) as fallback for page rendering
 3. pytesseract OCR if page has <50 chars (scanned page)
 4. Tables serialised as markdown for LLM consumption
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import pdfplumber
import fitz  # PyMuPDF
from PIL import Image
import io

from utils.logger import logger
from utils.config_loader import CONFIG


@dataclass
class ParsedPage:
    page_num: int
    text: str
    tables: list[str] = field(default_factory=list)  # tables as markdown strings
    source: str = ""       # filepath
    ais_code: str = ""     # extracted AIS-XXX code
    clause_refs: list[str] = field(default_factory=list)

    @property
    def full_content(self) -> str:
        parts = [self.text]
        if self.tables:
            parts.append("\n\n[TABLES]\n" + "\n\n".join(self.tables))
        return "\n".join(parts).strip()


@dataclass
class ParsedDocument:
    file_path: str
    ais_code: str
    title: str
    pages: list[ParsedPage] = field(default_factory=list)

    @property
    def full_text(self) -> str:
        return "\n\n".join(p.full_content for p in self.pages if p.full_content)


_AIS_CODE_RE = re.compile(r"AIS[-\s]?\d{3}", re.IGNORECASE)
_CLAUSE_RE = re.compile(r"\b\d{1,2}\.\d{1,2}(?:\.\d{1,2})?(?:\.\d{1,2})?\b")


def _extract_ais_code(text: str) -> str:
    m = _AIS_CODE_RE.search(text)
    return m.group(0).upper().replace(" ", "-") if m else ""


def _table_to_markdown(table: list[list]) -> str:
    """Convert pdfplumber table (list of rows) to markdown table string."""
    if not table or not table[0]:
        return ""
    # Clean cells
    cleaned = [[str(c).replace("\n", " ").strip() if c else "" for c in row] for row in table]
    header = cleaned[0]
    rows = cleaned[1:]
    md = "| " + " | ".join(header) + " |\n"
    md += "| " + " | ".join(["---"] * len(header)) + " |\n"
    for row in rows:
        # Pad row to header width
        while len(row) < len(header):
            row.append("")
        md += "| " + " | ".join(row[: len(header)]) + " |\n"
    return md


def _ocr_page(pdf_path: str, page_num: int) -> str:
    """Rasterise page and OCR with pytesseract."""
    try:
        import pytesseract

        doc = fitz.open(pdf_path)
        page = doc[page_num]
        pix = page.get_pixmap(dpi=200)
        img = Image.open(io.BytesIO(pix.tobytes("png")))
        text = pytesseract.image_to_string(img, lang="eng")
        doc.close()
        return text
    except Exception as e:
        logger.warning(f"OCR failed for page {page_num}: {e}")
        return ""


def parse_pdf(
    file_path: str,
    ocr_threshold: int = 50,
    extract_tables: bool = True,
) -> ParsedDocument:
    """
    Parse a single AIS PDF into a ParsedDocument.

    Args:
        file_path: Absolute path to the PDF.
        ocr_threshold: Min chars per page before triggering OCR.
        extract_tables: Whether to extract tables as markdown.

    Returns:
        ParsedDocument with all pages and metadata.
    """
    path = Path(file_path)
    logger.info(f"Parsing: {path.name}")

    ais_code = _extract_ais_code(path.stem) or ""
    title = path.stem.replace("_", " ").replace("-", " ")
    pages: list[ParsedPage] = []

    with pdfplumber.open(file_path) as pdf:
        for page_num, page in enumerate(pdf.pages):
            # ── Text extraction ─────────────────────────────────────────────
            raw_text = page.extract_text(x_tolerance=2, y_tolerance=2) or ""

            # OCR fallback for scanned/image-only pages
            if len(raw_text.strip()) < ocr_threshold:
                logger.debug(f"  Page {page_num+1}: sparse text, trying OCR")
                raw_text = _ocr_page(file_path, page_num)

            # Clean noise (headers/footers/page numbers)
            text = _clean_text(raw_text)

            # Extract AIS code from first page
            if page_num == 0 and not ais_code:
                ais_code = _extract_ais_code(text)

            # ── Table extraction ────────────────────────────────────────────
            table_mds: list[str] = []
            if extract_tables:
                try:
                    tables = page.extract_tables()
                    for t in (tables or []):
                        md = _table_to_markdown(t)
                        if md:
                            table_mds.append(md)
                except Exception as e:
                    logger.debug(f"  Table extraction error page {page_num+1}: {e}")

            # ── Clause references ───────────────────────────────────────────
            clause_refs = list(set(_CLAUSE_RE.findall(text)))

            if not text and not table_mds:
                continue

            pages.append(
                ParsedPage(
                    page_num=page_num + 1,
                    text=text,
                    tables=table_mds,
                    source=file_path,
                    ais_code=ais_code,
                    clause_refs=clause_refs,
                )
            )

    logger.info(f"  → {len(pages)} pages, AIS code: {ais_code or 'unknown'}")
    return ParsedDocument(
        file_path=file_path,
        ais_code=ais_code or path.stem,
        title=title,
        pages=pages,
    )


def _clean_text(text: str) -> str:
    """Remove PDF noise: repeated whitespace, page markers, form feeds."""
    text = re.sub(r"\f", "\n", text)          # form feed → newline
    text = re.sub(r"\r\n", "\n", text)
    text = re.sub(r" {3,}", "  ", text)        # collapse excessive spaces
    text = re.sub(r"\n{4,}", "\n\n\n", text)  # collapse excessive blank lines
    # Remove standalone page number lines (e.g., "Page 5 of 23")
    text = re.sub(r"(?im)^page\s+\d+\s+(of\s+\d+)?\s*$", "", text)
    return text.strip()


def parse_all_pdfs(pdf_dir: str, **kwargs) -> list[ParsedDocument]:
    """Parse all PDFs in a directory."""
    pdf_dir = Path(pdf_dir)
    pdfs = list(pdf_dir.glob("*.pdf")) + list(pdf_dir.glob("*.PDF"))
    if not pdfs:
        logger.warning(f"No PDFs found in {pdf_dir}")
        return []
    logger.info(f"Found {len(pdfs)} PDFs in {pdf_dir}")
    docs = []
    for p in pdfs:
        try:
            doc = parse_pdf(str(p), **kwargs)
            docs.append(doc)
        except Exception as e:
            logger.error(f"Failed to parse {p.name}: {e}")
    return docs
