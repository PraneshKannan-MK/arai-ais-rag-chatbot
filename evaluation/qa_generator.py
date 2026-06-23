"""
Synthetic QA Generator — uses llama-cpp-python local inference.

Usage:
    python -m evaluation.qa_generator --n 50 --output data/qa_pairs/synthetic_qa.json
"""
from __future__ import annotations

import json
import random
import re
import argparse
from pathlib import Path

from utils.config_loader import CONFIG
from utils.logger import logger


_QA_SYSTEM_PROMPT = """You are an expert examiner for Automotive Industry Standards (AIS) documents published by ARAI (Automotive Research Association of India).

Given a passage from an AIS document, generate {n_questions} diverse questions and their answers.

Requirements:
- Mix of: factual, reasoning, multi-hop, table-based question types
- Mix of: easy, medium, hard difficulty levels
- Answers must be directly supported by the passage only
- For factual questions include exact values/numbers from the text

Respond ONLY with a valid JSON array. No explanation, no markdown fences, no extra text:
[
  {{
    "question": "...",
    "answer": "...",
    "difficulty": "easy",
    "type": "factual",
    "ais_code": "...",
    "relevant_clause": "..."
  }}
]
"""


def generate_qa_from_chunks(
    chunks: list[dict],
    n_per_chunk: int = 2,
    max_chunks: int = 30,
) -> list[dict]:
    from agents.base_agent import build_llm, _safe_invoke

    llm = build_llm(temperature=0.1)
    qa_pairs: list[dict] = []

    table_chunks = [c for c in chunks if c.get("metadata", {}).get("chunk_type") == "table"]
    text_chunks = [c for c in chunks if c.get("metadata", {}).get("chunk_type") != "table"]

    n_table = min(len(table_chunks), max_chunks // 4)
    n_text = min(len(text_chunks), max_chunks - n_table)
    sampled = random.sample(table_chunks, n_table) + random.sample(text_chunks, n_text)
    random.shuffle(sampled)

    logger.info(f"Generating QA from {len(sampled)} chunks using llama-cpp...")

    for i, chunk in enumerate(sampled):
        content = chunk.get("content", chunk.get("page_content", ""))
        if len(content.strip()) < 100:
            continue

        meta = chunk.get("metadata", {})
        ais_code = meta.get("ais_code", "Unknown")

        system = _QA_SYSTEM_PROMPT.format(n_questions=n_per_chunk)

        # Single string prompt in Mistral instruct format — no chat messages
        prompt = (
            f"<s>[INST] {system}\n\n"
            f"AIS Document: {ais_code}\n\n"
            f"Passage:\n{content[:1000]}\n\n"
            f"Generate {n_per_chunk} questions as JSON array: [/INST]"
        )

        try:
            raw = _safe_invoke(llm, prompt)

            # Strip markdown fences if model adds them
            raw = re.sub(r"```json\s*|\s*```", "", raw).strip()

            # Extract JSON array even if model adds preamble text
            match = re.search(r"\[.*\]", raw, re.DOTALL)
            if match:
                raw = match.group(0)

            pairs = json.loads(raw)
            if not isinstance(pairs, list):
                raise ValueError("Response is not a JSON array")

            for p in pairs:
                p["source_chunk"] = content[:200] + "..."
                p["ais_code"] = ais_code
                qa_pairs.append(p)

            logger.info(f"  Chunk {i+1}/{len(sampled)}: +{len(pairs)} questions")

        except (json.JSONDecodeError, ValueError) as e:
            logger.warning(f"  JSON parse failed chunk {i+1}: {e} — skipping")
        except Exception as e:
            logger.warning(f"  QA generation failed chunk {i+1}: {e} — skipping")

    logger.info(f"Total QA pairs generated: {len(qa_pairs)}")
    return qa_pairs


def save_qa_pairs(qa_pairs: list[dict], output_path: str) -> None:
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(qa_pairs, f, indent=2)
    logger.info(f"Saved {len(qa_pairs)} QA pairs to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--output", type=str, default="data/qa_pairs/synthetic_qa.json")
    args = parser.parse_args()

    from ingestion.vectorstore_builder import load_vectorstore
    vs = load_vectorstore()
    all_data = vs.get(limit=500)
    chunks = [
        {"content": doc, "metadata": meta}
        for doc, meta in zip(all_data["documents"], all_data["metadatas"])
    ]

    n_per_chunk = max(1, args.n // 25)
    qa_pairs = generate_qa_from_chunks(chunks, n_per_chunk=n_per_chunk, max_chunks=30)
    qa_pairs = qa_pairs[: args.n]
    save_qa_pairs(qa_pairs, args.output)