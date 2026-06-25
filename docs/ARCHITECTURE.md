# System Architecture

## Overview

The ARAI AIS Multi-Agent RAG Chatbot is built on a LangGraph StateGraph that coordinates
5 specialized agents to answer questions from ARAI Automotive Industry Standards documents.

## LangGraph Workflow

```
Entry Point
    │
    ▼
[Node 1] QueryDecomposerAgent
    │  • Detects if query is simple or multi-hop
    │  • Resolves coreferences from conversation history
    │  • Decomposes complex queries into atomic sub-queries
    │  • Extracts AIS code hints and clause number hints
    ▼
[Node 2] RetrieverAgent
    │  • Calls vector_search tool for each sub-query
    │  • Calls ais_document_lookup if AIS code detected
    │  • Deduplicates chunks by content hash
    │  • Calls cross_encoder_rerank for precision
    │  • Calls clause_extractor if clause number detected
    │  • Assembles context string with source labels
    ▼
[Node 3] GeneratorAgent
    │  • Builds Mistral instruct prompt with context + query
    │  • Enforces strict grounding (no hallucination)
    │  • Requires source citations in every factual claim
    │  • Uses chain-of-thought for complex reasoning
    ▼
[Node 4] ValidatorAgent
    │  • Scores faithfulness (0-1): claims vs context
    │  • Scores answer relevance (0-1): answer vs question
    │  • Returns PASS if both >= 0.6
    │  • Returns FAIL if either < 0.6
    ▼
[Conditional Edge]
    ├── PASS ──► [Node 5] Finalize
    │               • Save to short-term memory
    │               • Cache in long-term memory
    │               • Log interaction
    │               • Return response
    │
    └── FAIL (retry_count < 1) ──► [Node 2] RetrieverAgent
                                        (retry with same sub-queries)
```

## State Schema (TypedDict)

```python
class WorkflowState(TypedDict):
    session_id: str
    original_query: str
    resolved_query: str
    sub_queries: list[str]
    is_complex: bool
    ais_code_hint: Optional[str]
    clause_hint: Optional[str]
    chunks: list[dict]
    context: str
    sources: list[str]
    answer: str
    faithfulness: float
    answer_relevance: float
    verdict: str
    retry_count: int
    final_answer: str
    latency_ms: float
```

## Document Ingestion Pipeline

```
AIS PDFs (data/pdfs/)
    │
    ▼ pdfplumber — text + table extraction
    │ PyMuPDF   — page rendering fallback
    │ pytesseract — OCR for scanned pages (optional)
    ▼
ParsedDocument objects
    │  • text per page
    │  • tables as markdown strings
    │  • AIS code, clause references
    ▼
Clause-aware chunker
    │  • Split at clause boundaries (4.5.1, 5.0, etc.)
    │  • Tables as separate chunks (chunk_type=table)
    │  • chunk_size=800, chunk_overlap=150
    │  • Metadata: ais_code, page_num, clause, chunk_type
    ▼
3,019 chunks
    │
    ▼ BAAI/bge-small-en-v1.5 embeddings (local)
    │  • 384-dimensional vectors
    │  • normalize_embeddings=True
    │  • Batched (500/batch)
    ▼
ChromaDB (data/vectorstore/)
    • Persistent SQLite + HNSWLIB index
    • Collection: arai_ais_standards
```

## Retrieval Pipeline (Two-Stage)

```
Query
  │
  ▼ Stage 1: Bi-encoder (BGE) — High Recall
    • MMR search (diversity + relevance)
    • Fetch top_k × 2 = 12 candidates
  │
  ▼ Stage 2: Cross-encoder (ms-marco-MiniLM) — High Precision
    • Evaluate query+document jointly
    • Re-rank 12 candidates
    • Return top 6
```

## Memory Architecture

```
Short-term Memory (per session)
├── Type: Custom Python rolling buffer
├── Window: 10 pairs (20 messages)
└── Used by: QueryDecomposer (coreference), Generator (context)

Long-term Memory (persistent)
├── Backend: DiskCache (file-based KV)
├── qa_cache:     hash(query) → {answer, sources}  [TTL: 30 days]
├── doc_summary:  ais_code → summary               [no expiry]
└── interaction_log: session:ts → full record      [TTL: 30 days]
```
