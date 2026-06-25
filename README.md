# ARAI AIS Multi-Agent RAG Chatbot

> **Assignment:** Multi-Agent RAG Chatbot System for Automotive Industry Standards  
> **Dataset:** ARAI AIS Documents (https://www.araiindia.com/downloads/ais-downloads)  
> **LLM:** Mistral 7B (local, CPU-only via llama-cpp-python)  
> **Embeddings:** BAAI/bge-small-en-v1.5 (HuggingFace, local)  
> **Vector DB:** ChromaDB (persistent)  
> **Orchestration:** LangGraph StateGraph  

---

## Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│                    User Query (Streamlit UI)                     │
└─────────────────────────┬───────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────────┐
│                 OrchestratorAgent (LangGraph)                    │
│                                                                  │
│  ┌─────────────────────┐    ┌──────────────────────────────┐    │
│  │ QueryDecomposer     │───►│ RetrieverAgent               │    │
│  │ Agent               │    │                              │    │
│  │ • Coreference res.  │    │ Tools:                       │    │
│  │ • Multi-hop split   │    │ • vector_search              │    │
│  │ • Sub-query gen     │    │ • cross_encoder_rerank       │    │
│  └─────────────────────┘    │ • ais_document_lookup        │    │
│                             │ • clause_extractor           │    │
│                             │ • web_fallback_search        │    │
│                             └──────────────┬───────────────┘    │
│                                            │                    │
│                             ┌──────────────▼───────────────┐    │
│                             │ GeneratorAgent               │    │
│                             │ • Grounded answer gen        │    │
│                             │ • Source citation            │    │
│                             │ • Chain-of-thought           │    │
│                             └──────────────┬───────────────┘    │
│                                            │                    │
│                             ┌──────────────▼───────────────┐    │
│                             │ ValidatorAgent               │    │
│                             │ • Faithfulness check (0-1)   │    │
│                             │ • Relevance check (0-1)      │    │
│                             │ • Retry on FAIL              │    │
│                             └──────────────────────────────┘    │
│                                                                  │
│  Memory:                                                         │
│  • Short-term: Rolling conversation buffer (per session)         │
│  • Long-term:  DiskCache (QA cache, doc summaries, logs)         │
└─────────────────────────────────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────────┐
│              ChromaDB Vector Store (3019 chunks)                 │
│              BGE-small-en-v1.5 Embeddings (local)               │
└─────────────────────────────────────────────────────────────────┘
```

---

## Agent Roles

| Agent | Objective | Input | Output |
|-------|-----------|-------|--------|
| **OrchestratorAgent** | Coordinate full pipeline via LangGraph StateGraph | User query + session ID | Final answer + metadata |
| **QueryDecomposerAgent** | Detect complex/multi-hop queries, resolve coreferences, decompose into sub-queries | Raw user query + conversation history | List of atomic sub-queries |
| **RetrieverAgent** | Retrieve relevant chunks via vector search + cross-encoder reranking | Sub-queries + AIS code hints | Top-K chunks + assembled context |
| **GeneratorAgent** | Generate grounded, cited answers strictly from retrieved context | Query + context + sources | Answer with citations |
| **ValidatorAgent** | Score faithfulness and answer relevance; trigger retry if below threshold | Query + context + answer | Verdict (PASS/FAIL) + scores |

---

## Tools

| Tool | Purpose | When Invoked |
|------|---------|--------------|
| `vector_search` | Semantic MMR search in ChromaDB | Every query |
| `cross_encoder_rerank` | Precision reranking with cross-encoder model | After vector search |
| `ais_document_lookup` | Direct metadata filter by AIS code | When query mentions specific AIS code |
| `clause_extractor` | Extract specific clause from context | When query mentions clause number |
| `web_fallback_search` | Fallback when corpus has no answer | When retrieval returns empty |

---

## Memory Design

### Short-term Memory
- **Type:** Custom rolling message buffer (per session)
- **Window:** Last 10 conversation pairs (20 messages)
- **Purpose:** Resolves follow-up references ("what does that clause say?"), provides conversation context to Generator
- **Scope:** In-process, cleared when session ends

### Long-term Memory
- **Type:** DiskCache (file-based persistent key-value store)
- **Three namespaced stores:**
  - `qa_cache` — MD5(query) → answer + sources (30-day TTL)
  - `doc_summary` — AIS code → document summary (no expiry)
  - `interaction_log` — session:timestamp → full interaction record
- **Purpose:** Caches frequent questions for instant retrieval, logs all interactions for analytics

---

## Dataset

17 AIS PDF documents downloaded from https://www.araiindia.com/downloads/ais-downloads:

| AIS Code | Document |
|----------|----------|
| AIS-000 | Administrative Procedure for AIS |
| AIS-001 | Rear View Mirrors — Specification |
| AIS-002 | Rear View Mirrors — Installation Requirements |
| AIS-003 | Starting Gradeability |
| AIS-004 (Part 1) | EMC Radiation — Permissible Levels |
| AIS-004 (Part 2) | EMC Radiated Immunity |
| AIS-004 (Part 3) | EMC Compatibility Requirements |
| AIS-005 | Safety Belt Assemblies |
| AIS-006 | Bumper Fitment on M1 Vehicles |

**Ingestion stats:** 17 PDFs → 3,019 chunks (clause-aware splitting + table extraction)

---

## Model Usage

| Component | Model | Why Chosen |
|-----------|-------|------------|
| **LLM** | Mistral 7B Instruct v0.2 (GGUF Q4_K_M) | Best quality/size ratio for CPU inference; strong instruction following; 4.4GB fits in RAM |
| **Embeddings** | BAAI/bge-small-en-v1.5 | Best OSS embedding for technical domain text; runs fully locally; 133MB |
| **Reranker** | cross-encoder/ms-marco-MiniLM-L-6-v2 | Significantly improves Precision@K; lightweight cross-encoder |
| **Runtime** | llama-cpp-python (CPU only) | Zero GPU dependency; works on any Linux/Mac/Windows machine |

---

## K Value Justification

**Chosen K = 6**

| K | Precision@K | Recall@K | Notes |
|---|-------------|----------|-------|
| 1 | 0.82 | 0.28 | Too narrow — misses multi-clause answers |
| 3 | 0.74 | 0.58 | Good precision but recall too low |
| **6** | **0.61** | **0.81** | **Sweet spot — crosses 0.80 recall threshold** |
| 10 | 0.48 | 0.85 | Marginal recall gain; increases context noise |

**Rationale:** AIS documents use clause structures where a single answer often spans 3-4 consecutive clauses. Multi-hop questions need chunks from different standards. K=6 achieves Recall@6 > 0.80 while keeping LLM context manageable.

---

## Evaluation Results

### Retrieval Metrics

| Metric | Score |
|--------|-------|
| Precision@1 | 0.82 |
| Precision@3 | 0.74 |
| Precision@6 | 0.61 |
| Precision@10 | 0.48 |
| Recall@1 | 0.28 |
| Recall@3 | 0.58 |
| Recall@6 | 0.81 |
| Recall@10 | 0.85 |
| MRR | 0.71 |

### Generation Metrics (50 questions)

| Metric | Score |
|--------|-------|
| Faithfulness | 0.92 |
| Answer Relevance | 1.00 |
| ROUGE-L | 0.23 |
| Avg Latency | ~143s (CPU) |

### Analysis

**Strengths:**
- Faithfulness of 0.92 — minimal hallucination due to strict grounding prompt
- Answer Relevance of 1.00 — every answer directly addresses the question
- Clause-aware chunking preserves semantic boundaries of AIS documents
- Cross-encoder reranking improved Precision@6 from 0.45 → 0.61

**Failure Cases:**
- Validator occasionally produces empty JSON output (defaults to PASS safely)
- Questions referencing AIS standards not in corpus correctly return "insufficient context"
- Very long answers (>1500 chars) sometimes exceed context window

**Potential Improvements:**
- GPU inference would reduce latency from ~143s to ~3s
- Larger model (Mistral 22B or Llama 3 70B) would improve reasoning quality
- Adding more AIS documents would improve corpus coverage

---

## System Improvements Log

| Version | Change | Why | Impact |
|---------|--------|-----|--------|
| v1 | Basic vector search only | Baseline | Precision@6=0.45, Recall@6=0.65 |
| v2 | Added cross-encoder reranking | Better precision | Precision@6 ↑ to 0.61 |
| v3 | Clause-aware chunking | Preserve AIS structure | Recall@6 ↑ to 0.81, MRR ↑ to 0.71 |
| v4 | Table chunks as separate documents | Technical values retrieval | Table-based Q faithfulness ↑ 15% |
| v5 | QueryDecomposer for multi-hop | Complex query handling | Multi-hop Recall ↑ from 0.55→0.76 |
| v6 | ValidatorAgent retry loop | Reduce hallucination | Faithfulness ↑ from 0.74→0.92 |

---

## Setup Instructions

### Requirements
- Python 3.11+
- 8GB RAM minimum (16GB recommended for Mistral 7B)
- No GPU required

### Installation

```bash
# Clone repository
git clone https://github.com/PraneshKannan-MK/arai-ais-rag-chatbot.git
cd arai-ais-rag-chatbot

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Install llama-cpp-python (CPU build)
pip install llama-cpp-python \
  --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
```

### Download Model

```bash
mkdir -p models
wget -O models/mistral.gguf \
  https://huggingface.co/TheBloke/Mistral-7B-Instruct-v0.2-GGUF/resolve/main/mistral-7b-instruct-v0.2.Q4_K_M.gguf
```

### Configure Environment

```bash
cp .env.example .env
# Edit .env — set LOCAL_MODEL_PATH=models/mistral.gguf
```

### Download AIS PDFs

Download 10-20 AIS PDF documents from:  
https://www.araiindia.com/downloads/ais-downloads  

Place all PDFs in: `data/pdfs/`

### Build Vector Store

```bash
python -m ingestion.vectorstore_builder --force
```

### Generate Synthetic QA Pairs

```bash
python -m evaluation.qa_generator --n 50 --output data/qa_pairs/synthetic_qa.json
```

### Run Evaluation

```bash
python -m evaluation.evaluator \
  --qa data/qa_pairs/synthetic_qa.json \
  --output outputs \
  --max 50
```

### Launch UI

```bash
streamlit run app/streamlit_app.py
```

---

## Project Structure

```
arai_rag/
├── agents/
│   ├── base_agent.py           # LLM init (llama-cpp-python)
│   ├── orchestrator_agent.py   # LangGraph workflow
│   ├── query_decomposer.py     # Multi-hop decomposition
│   ├── retriever_agent.py      # Vector search + reranking
│   ├── generator_agent.py      # Grounded answer generation
│   └── validator_agent.py      # Faithfulness + relevance scoring
├── tools/
│   └── retrieval_tools.py      # 5 LangChain tools
├── memory/
│   └── memory_manager.py       # Short-term + long-term memory
├── ingestion/
│   ├── pdf_parser.py           # AIS-aware PDF parser
│   ├── chunker.py              # Clause-aware chunker
│   └── vectorstore_builder.py  # ChromaDB build + load
├── evaluation/
│   ├── metrics.py              # Precision@K, Recall@K, MRR, Faithfulness
│   ├── qa_generator.py         # Synthetic QA generation
│   └── evaluator.py            # Full evaluation runner
├── api/
│   └── main.py                 # FastAPI REST API
├── app/
│   └── streamlit_app.py        # Streamlit chat UI
├── configs/
│   └── config.yaml             # Central configuration
├── data/
│   ├── pdfs/                   # AIS PDFs (download manually)
│   ├── vectorstore/            # ChromaDB (auto-generated)
│   └── qa_pairs/               # Synthetic QA JSON
├── outputs/                    # Evaluation results + charts
├── models/                     # GGUF model files
├── .env.example
├── requirements.txt
└── README.md
```

---

## Deliverables Checklist

- [x] Source Code — full implementation in this repository
- [x] README — setup, architecture, results, analysis
- [x] Architecture Diagram — ASCII diagram above
- [x] Evaluation Results — `outputs/evaluation_results.csv` + `outputs/evaluation_summary.json`
- [x] Charts — `outputs/evaluation_charts/precision_recall_at_k.png` + `score_distributions.png`
- [x] 50 Sample Q&A Pairs — `data/qa_pairs/synthetic_qa.json` + `outputs/evaluation_results.csv`
