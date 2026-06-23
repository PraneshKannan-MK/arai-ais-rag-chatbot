"""
AIS-aware chunker.

AIS documents have natural semantic boundaries at clause numbers (4.5.1, 5.0, etc.).
We prefer to split AT those boundaries rather than mid-sentence.
If a clause block is larger than chunk_size, we fall back to recursive splitting.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document

from ingestion.pdf_parser import ParsedDocument, ParsedPage
from utils.config_loader import CONFIG
from utils.logger import logger

_CLAUSE_HEADER_RE = re.compile(
    r"(?m)^(\d{1,2}\.\d{0,2}(?:\.\d{1,2}){0,2})\s+([A-Z][^\n]{0,120})",
)


@dataclass
class Chunk:
    text: str
    metadata: dict = field(default_factory=dict)

    def to_langchain_doc(self) -> Document:
        return Document(page_content=self.text, metadata=self.metadata)


def _split_by_clause(text: str) -> list[tuple[str, str]]:
    """
    Split text at AIS clause boundaries.
    Returns list of (clause_header, clause_body) tuples.
    """
    parts: list[tuple[str, str]] = []
    matches = list(_CLAUSE_HEADER_RE.finditer(text))
    if not matches:
        return [("", text)]

    for i, m in enumerate(matches):
        header = m.group(0)
        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        parts.append((header, body))

    # Prepend any text before the first clause
    preamble = text[: matches[0].start()].strip()
    if preamble:
        parts.insert(0, ("PREAMBLE", preamble))

    return parts


def chunk_document(doc: ParsedDocument) -> list[Chunk]:
    """
    Chunk a ParsedDocument into RAG-ready chunks with rich metadata.
    """
    cfg = CONFIG["ingestion"]
    chunk_size = cfg["chunk_size"]
    chunk_overlap = cfg["chunk_overlap"]
    min_chunk_size = cfg["min_chunk_size"]

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n\n", "\n\n", "\n", ". ", " "],
        length_function=len,
    )

    chunks: list[Chunk] = []

    for page in doc.pages:
        base_meta = {
            "source": doc.file_path,
            "ais_code": doc.ais_code,
            "title": doc.title,
            "page_num": page.page_num,
            "has_tables": bool(page.tables),
        }

        # ── Process main text via clause-aware splitting ──────────────────
        if page.text:
            clause_parts = _split_by_clause(page.text)
            for clause_header, clause_body in clause_parts:
                if len(clause_body.strip()) < min_chunk_size:
                    continue
                # If clause fits in one chunk, keep it whole (better context)
                if len(clause_body) <= chunk_size:
                    chunks.append(
                        Chunk(
                            text=clause_body,
                            metadata={
                                **base_meta,
                                "clause": clause_header,
                                "chunk_type": "clause",
                            },
                        )
                    )
                else:
                    # Recursively split oversized clauses
                    sub_chunks = splitter.split_text(clause_body)
                    for j, sc in enumerate(sub_chunks):
                        if len(sc.strip()) < min_chunk_size:
                            continue
                        chunks.append(
                            Chunk(
                                text=sc,
                                metadata={
                                    **base_meta,
                                    "clause": clause_header,
                                    "chunk_type": "clause_split",
                                    "sub_chunk_index": j,
                                },
                            )
                        )

        # ── Tables as separate chunks (important for technical values) ─────
        for t_idx, table_md in enumerate(page.tables):
            if len(table_md.strip()) < min_chunk_size:
                continue
            chunks.append(
                Chunk(
                    text=f"[TABLE from {doc.ais_code}, page {page.page_num}]\n\n{table_md}",
                    metadata={
                        **base_meta,
                        "chunk_type": "table",
                        "table_index": t_idx,
                    },
                )
            )

    logger.info(f"  {doc.ais_code}: {len(doc.pages)} pages → {len(chunks)} chunks")
    return chunks


def chunk_all_documents(docs: list[ParsedDocument]) -> list[Chunk]:
    """Chunk all parsed documents."""
    all_chunks: list[Chunk] = []
    for doc in docs:
        all_chunks.extend(chunk_document(doc))
    logger.info(f"Total chunks across all documents: {len(all_chunks)}")
    return all_chunks
