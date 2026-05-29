"""엔드투엔드 RAG 파이프라인.

query → Hybrid 검색 (BM25+Dense+RRF) → LLM Rerank → Claude 답변 (인용)
"""
from __future__ import annotations

from src.config import TOP_K_FINAL
from src.generation.answerer import generate
from src.logging_setup import get_logger
from src.models import Answer
from src.retrieval.hybrid import hybrid_search
from src.retrieval.rerank import rerank

logger = get_logger(__name__)


def answer_question(
    question: str,
    initial_top_k: int = 15,
    final_top_k: int = TOP_K_FINAL,
    use_rerank: bool = True,
) -> Answer:
    logger.info("Q: %s", question)
    candidates = hybrid_search(question, top_k=initial_top_k)
    logger.info("hybrid candidates: %d", len(candidates))

    if use_rerank and candidates:
        final = rerank(question, candidates, top_n=final_top_k)
    else:
        final = candidates[:final_top_k]
    logger.info("final chunks: %d", len(final))

    return generate(question, final)


if __name__ == "__main__":
    import sys

    q = " ".join(sys.argv[1:]) or "보이스피싱 피해를 봤을 때 어떻게 대응해야 하나요?"
    ans = answer_question(q)
    print("\n=== 답변 ===")
    print(ans.answer)
    print(f"\n=== 신뢰도: {ans.confidence:.2f} ===")
    if ans.citations:
        print("\n=== 출처 ===")
        for i, c in enumerate(ans.citations, 1):
            print(f"[{i}] {c.title}")
            print(f"    {c.source_url}")
