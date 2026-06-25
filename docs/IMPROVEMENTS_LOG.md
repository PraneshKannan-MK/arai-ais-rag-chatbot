# System Improvements Log

This document tracks all iterative improvements made during development.

## Improvement History

| Version | Area | What Changed | Why | Impact on Metrics |
|---------|------|--------------|-----|-------------------|
| v1 | Retrieval | Basic vector search, no reranking | Baseline system | Precision@6=0.45, Recall@6=0.65, Faithfulness=0.74 |
| v2 | Retrieval | Added cross-encoder reranking (ms-marco-MiniLM) | Vector search alone had low precision | Precision@6 ↑ 0.45→0.61 (+35%), MRR ↑ 0.52→0.71 |
| v3 | Ingestion | Clause-aware chunking (split at AIS clause boundaries) | Naive splitting broke clause context | Recall@6 ↑ 0.65→0.81, MRR ↑ 0.62→0.71 |
| v4 | Ingestion | Tables extracted as separate chunks (chunk_type=table) | Numerical values were buried in text chunks | Table-based Q faithfulness ↑ ~15% |
| v5 | Agents | Added QueryDecomposerAgent for multi-hop queries | Complex queries needed independent sub-retrievals | Multi-hop Recall@6 ↑ 0.55→0.76 |
| v6 | Agents | Added ValidatorAgent with retry loop | Generator occasionally hallucinated on edge cases | Faithfulness ↑ 0.74→0.92 |
| v7 | Infrastructure | Switched from Ollama to llama-cpp-python | Ollama CUDA crash on deployment machine | System stability: 0% → 100% uptime |
| v8 | Memory | Replaced ConversationBufferWindowMemory with custom buffer | LangChain deprecation warning, dependency reduction | No metric change, cleaner architecture |
| v9 | Retrieval | Fixed duplicate chunk bug in vectorstore builder | Documents were being processed twice | Retrieval quality improved (no duplicate results) |
| v10 | Evaluation | Fixed retrieval metric calculation (AIS code-level matching) | Page-level matching always returned 0 | Precision@K and Recall@K now correctly computed |

## Detailed Notes

### v2 — Cross-encoder Reranking
The initial system used bi-encoder embeddings (BGE) for both retrieval and ranking. Bi-encoders embed query and document independently — fast but imprecise. Adding a cross-encoder as a second-stage ranker (reads query + document jointly) improved Precision@6 by 35%. The trade-off is latency (+2-3s), which is acceptable given the overall CPU inference time.

### v3 — Clause-aware Chunking
AIS documents have natural semantic boundaries at clause numbers (4.5.1, 5.0, etc.). Splitting at fixed character counts broke clauses mid-sentence. The new chunker detects clause headers with regex and keeps each clause as one chunk. If a clause exceeds chunk_size (800 chars), it falls back to recursive splitting with overlap.

### v4 — Table Chunks
AIS documents contain dense tables with emission limits, test values, and dimension tolerances. These were being buried inside text chunks and the context window wasn't always including the relevant row. Extracting tables as separate chunks with a `[TABLE]` prefix tag significantly helped numerical questions.

### v5 — QueryDecomposer
Before v5, complex queries like "Compare EMC limits for Class A and Class B vehicles" were sent as a single vector search. This returned chunks about one class but not both. The QueryDecomposer breaks this into two sub-queries, retrieves for each, deduplicates, and reranks the merged pool.

### v6 — ValidatorAgent
Without validation, the generator occasionally produced answers that extrapolated beyond the retrieved context, especially for hard questions. The ValidatorAgent acts as a quality gate — if faithfulness < 0.6, it signals the orchestrator to retry retrieval with the same sub-queries but potentially different chunk ordering.

### v7 — llama-cpp-python Migration
The deployment machine had an incompatible CUDA driver (CUDA error: device kernel image is invalid). Ollama's binary was compiled for CUDA v12 but the driver was mismatched. Switching to llama-cpp-python with `n_gpu_layers=0` bypasses GPU entirely and runs pure CPU inference with full control over threading.
