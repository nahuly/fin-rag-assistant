"""실험 진입점. 4가지 검색 전략을 비교 평가한다.

- baseline_dense: Dense only (BGE-M3)
- baseline_bm25: BM25 only
- hybrid: Dense + BM25 + RRF
- hybrid_rerank: Hybrid + LLM rerank

각 전략별로 골든셋 전체에 대해 Recall@K, MRR + (선택) 답변 품질을 측정한다.
"""
from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

from tqdm import tqdm

from src.config import ROOT_DIR, TOP_K_FINAL
from src.evaluation.golden_set import load as load_golden
from src.evaluation.judge import judge
from src.evaluation.retrieval_metrics import aggregate
from src.generation.answerer import _build_context, generate
from src.logging_setup import get_logger
from src.models import RetrievedChunk
from src.retrieval.hybrid import (
    _chunks_from_chroma,
    bm25_search,
    dense_search,
    hybrid_search,
)
from src.retrieval.rerank import rerank

logger = get_logger(__name__)

EVAL_DIR = ROOT_DIR / "eval_results"
EVAL_DIR.mkdir(exist_ok=True)


def _to_retrieved(scored: list[tuple[str, float]], retriever: str) -> list[RetrievedChunk]:
    chunk_map = _chunks_from_chroma([cid for cid, _ in scored])
    return [
        RetrievedChunk(chunk=chunk_map[cid], score=score, retriever=retriever)  # type: ignore[arg-type]
        for cid, score in scored
        if cid in chunk_map
    ]


STRATEGIES = {
    "dense_only": lambda q: _to_retrieved(dense_search(q, top_k=20), "dense"),
    "bm25_only": lambda q: _to_retrieved(bm25_search(q, top_k=20), "bm25"),
    "hybrid": lambda q: hybrid_search(q, top_k=20),
    "hybrid_rerank": lambda q: rerank(q, hybrid_search(q, top_k=20), top_n=TOP_K_FINAL),
}


def evaluate_retrieval() -> dict[str, dict]:
    """전략별 Recall@K, MRR 측정."""
    questions = load_golden()
    logger.info("loaded %d golden questions", len(questions))
    if not questions:
        raise RuntimeError("골든셋이 비었습니다. generate_golden을 먼저 실행하세요.")

    results: dict[str, dict] = {}
    for strat_name, search_fn in STRATEGIES.items():
        logger.info("=== strategy: %s ===", strat_name)
        per_query: list[tuple[list[RetrievedChunk], set[str]]] = []
        t0 = time.time()
        for q in tqdm(questions, desc=strat_name):
            retrieved = search_fn(q.question)
            per_query.append((retrieved, set(q.expected_doc_ids)))
        metrics = aggregate(per_query)
        results[strat_name] = {
            **metrics.to_dict(),
            "elapsed_sec": round(time.time() - t0, 1),
        }
        logger.info("%s → %s", strat_name, results[strat_name])
    return results


def evaluate_answers(strategy: str = "hybrid_rerank", sample_n: int | None = 20) -> dict:
    """답변 품질 평가 (LLM-as-judge). 비용을 고려해 샘플링 가능."""
    questions = load_golden()
    if sample_n and len(questions) > sample_n:
        questions = questions[:sample_n]

    search_fn = STRATEGIES[strategy]
    scores = {"faithfulness": [], "relevance": [], "completeness": []}
    details: list[dict] = []

    for q in tqdm(questions, desc=f"judge[{strategy}]"):
        retrieved = search_fn(q.question)
        ans = generate(q.question, retrieved)
        context, _ = _build_context(retrieved)
        result = judge(q.question, context, q.reference_answer, ans.answer)
        for k in scores:
            scores[k].append(int(result.get(k, 0)))
        details.append(
            {
                "qid": q.qid,
                "question": q.question,
                "answer": ans.answer,
                "scores": {k: int(result.get(k, 0)) for k in scores},
                "reason": result.get("reason", ""),
                "expected_doc_ids": q.expected_doc_ids,
                "n_citations": len(ans.citations),
            }
        )

    summary = {
        "strategy": strategy,
        "n": len(questions),
        "avg_faithfulness": round(sum(scores["faithfulness"]) / len(scores["faithfulness"]), 2),
        "avg_relevance": round(sum(scores["relevance"]) / len(scores["relevance"]), 2),
        "avg_completeness": round(sum(scores["completeness"]) / len(scores["completeness"]), 2),
    }
    summary["details"] = details  # type: ignore[assignment]
    return summary


def save_results(name: str, payload: dict) -> Path:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = EVAL_DIR / f"{ts}_{name}.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("saved → %s", path)
    return path


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=["retrieval", "answers", "both"],
        default="retrieval",
    )
    parser.add_argument("--answer-strategy", default="hybrid_rerank")
    parser.add_argument("--answer-sample", type=int, default=20)
    args = parser.parse_args()

    if args.mode in ("retrieval", "both"):
        retrieval = evaluate_retrieval()
        save_results("retrieval", retrieval)
        print("\n=== Retrieval Metrics ===")
        for s, m in retrieval.items():
            print(f"  {s:18} {m}")

    if args.mode in ("answers", "both"):
        ans = evaluate_answers(args.answer_strategy, args.answer_sample)
        save_results("answers", ans)
        print("\n=== Answer Quality ===")
        print(
            f"  strategy={ans['strategy']} n={ans['n']} "
            f"faith={ans['avg_faithfulness']} rel={ans['avg_relevance']} comp={ans['avg_completeness']}"
        )


if __name__ == "__main__":
    main()
