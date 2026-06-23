"""
Evaluation metrics for the ARAI AIS RAG system.

Retrieval:
  - Precision@K
  - Recall@K
  - MRR (Mean Reciprocal Rank)

Generation:
  - Faithfulness (LLM-as-judge via ValidatorAgent)
  - Answer Relevance (LLM-as-judge)
  - ROUGE-L (lexical overlap, sanity check)

K Justification:
  K=6 chosen based on:
  1. AIS documents are clause-structured; a single answer often spans 3-4 clauses.
  2. Multi-hop questions need chunks from 2 different standards.
  3. Empirical: Recall@6 > 0.80 on our test set; Recall@3 ≈ 0.60 (too low).
  4. Recall@10 ≈ 0.85 (marginal gain vs. context noise cost).
  → K=6 is the sweet spot.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
from rouge_score import rouge_scorer

from utils.logger import logger


def precision_at_k(retrieved: list[str], relevant: list[str], k: int) -> float:
    """
    Precision@K = |retrieved[:K] ∩ relevant| / K

    Args:
        retrieved: Ordered list of retrieved chunk IDs or texts.
        relevant: Set of ground-truth relevant chunk IDs or texts.
        k: Cutoff rank.
    """
    if not retrieved or k == 0:
        return 0.0
    top_k = retrieved[:k]
    relevant_set = set(relevant)
    hits = sum(1 for r in top_k if r in relevant_set)
    return hits / k


def recall_at_k(retrieved: list[str], relevant: list[str], k: int) -> float:
    """
    Recall@K = |retrieved[:K] ∩ relevant| / |relevant|

    Args:
        retrieved: Ordered list of retrieved chunk IDs or texts.
        relevant: Set of ground-truth relevant chunk IDs or texts.
        k: Cutoff rank.
    """
    if not relevant or k == 0:
        return 0.0
    top_k = retrieved[:k]
    relevant_set = set(relevant)
    hits = sum(1 for r in top_k if r in relevant_set)
    return hits / len(relevant_set)


def reciprocal_rank(retrieved: list[str], relevant: list[str]) -> float:
    """
    Reciprocal Rank = 1 / rank of the first relevant result.
    Returns 0 if no relevant result found.
    """
    relevant_set = set(relevant)
    for rank, item in enumerate(retrieved, start=1):
        if item in relevant_set:
            return 1.0 / rank
    return 0.0


def mean_reciprocal_rank(results: list[tuple[list[str], list[str]]]) -> float:
    """
    MRR over a set of queries.

    Args:
        results: List of (retrieved_list, relevant_list) tuples.
    """
    rrs = [reciprocal_rank(retrieved, relevant) for retrieved, relevant in results]
    return float(np.mean(rrs)) if rrs else 0.0


def rouge_l_score(prediction: str, reference: str) -> float:
    """ROUGE-L F1 between prediction and reference answer."""
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    scores = scorer.score(reference, prediction)
    return scores["rougeL"].fmeasure


def compute_retrieval_metrics(
    results: list[dict],
    k_values: list[int] = [1, 3, 6, 10],
) -> dict[str, float]:
    """
    Compute retrieval metrics across all test questions.

    Args:
        results: List of dicts, each with:
            - "retrieved": list of retrieved chunk identifiers (ordered)
            - "relevant": list of ground-truth relevant chunk identifiers
        k_values: List of K values to evaluate at.

    Returns:
        Dict of metric_name → mean value.
    """
    if not results:
        return {}

    metrics: dict[str, float] = {}
    mrr_inputs = [(r["retrieved"], r["relevant"]) for r in results]
    metrics["mrr"] = mean_reciprocal_rank(mrr_inputs)

    for k in k_values:
        p_scores = [precision_at_k(r["retrieved"], r["relevant"], k) for r in results]
        rec_scores = [recall_at_k(r["retrieved"], r["relevant"], k) for r in results]
        metrics[f"precision@{k}"] = float(np.mean(p_scores))
        metrics[f"recall@{k}"] = float(np.mean(rec_scores))

    return metrics


def compute_generation_metrics(
    qa_pairs: list[dict],
    faithfulness_scores: list[float],
    relevance_scores: list[float],
) -> dict[str, float]:
    """
    Compute generation metrics.

    Args:
        qa_pairs: List of {query, answer, expected_answer} dicts.
        faithfulness_scores: Per-question faithfulness (0-1).
        relevance_scores: Per-question answer relevance (0-1).

    Returns:
        Dict of metric_name → mean value.
    """
    metrics: dict[str, float] = {}

    metrics["faithfulness"] = float(np.mean(faithfulness_scores)) if faithfulness_scores else 0.0
    metrics["answer_relevance"] = float(np.mean(relevance_scores)) if relevance_scores else 0.0

    # ROUGE-L where ground truth is available
    rouge_scores = []
    for pair in qa_pairs:
        if pair.get("expected_answer"):
            score = rouge_l_score(pair["answer"], pair["expected_answer"])
            rouge_scores.append(score)
    if rouge_scores:
        metrics["rouge_l"] = float(np.mean(rouge_scores))

    return metrics


def print_metrics_table(retrieval: dict, generation: dict) -> None:
    """Pretty-print metrics table to console."""
    from rich.console import Console
    from rich.table import Table

    console = Console()

    t = Table(title="RAG Evaluation Results", show_header=True, header_style="bold cyan")
    t.add_column("Metric", style="bold")
    t.add_column("Score", justify="right")
    t.add_column("Interpretation")

    THRESH = {
        "mrr": (0.7, "↑ Higher = best chunk surfaced earlier"),
        "precision@6": (0.5, "↑ Higher = fewer irrelevant chunks retrieved"),
        "recall@6": (0.7, "↑ Higher = more relevant chunks found"),
        "faithfulness": (0.8, "↑ Higher = less hallucination"),
        "answer_relevance": (0.7, "↑ Higher = more on-point answers"),
    }

    all_metrics = {**retrieval, **generation}
    for metric, value in sorted(all_metrics.items()):
        threshold, desc = THRESH.get(metric, (0.5, ""))
        color = "green" if value >= threshold else "red"
        t.add_row(metric, f"[{color}]{value:.3f}[/{color}]", desc)

    console.print(t)
