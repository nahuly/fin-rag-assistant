"""검색 메트릭: Recall@K, MRR.

청크 단위 검색이지만 정답은 문서 단위이므로 청크 → doc_id 매핑 후 계산.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.models import RetrievedChunk


@dataclass
class RetrievalMetrics:
    recall_at_1: float
    recall_at_3: float
    recall_at_5: float
    recall_at_10: float
    mrr: float
    n_queries: int

    def to_dict(self) -> dict[str, float | int]:
        return {
            "recall@1": round(self.recall_at_1, 4),
            "recall@3": round(self.recall_at_3, 4),
            "recall@5": round(self.recall_at_5, 4),
            "recall@10": round(self.recall_at_10, 4),
            "mrr": round(self.mrr, 4),
            "n": self.n_queries,
        }


def _retrieved_doc_ids_in_order(retrieved: list[RetrievedChunk]) -> list[str]:
    """청크 순서 그대로, 같은 doc_id 중복 제거하면서 순서 보존."""
    seen: set[str] = set()
    out: list[str] = []
    for rc in retrieved:
        did = rc.chunk.doc_id
        if did not in seen:
            seen.add(did)
            out.append(did)
    return out


def recall_at_k(retrieved_docs: list[str], expected: set[str], k: int) -> float:
    if not expected:
        return 0.0
    top_k = set(retrieved_docs[:k])
    return len(top_k & expected) / len(expected)


def reciprocal_rank(retrieved_docs: list[str], expected: set[str]) -> float:
    for i, did in enumerate(retrieved_docs, 1):
        if did in expected:
            return 1.0 / i
    return 0.0


def aggregate(
    per_query: list[tuple[list[RetrievedChunk], set[str]]],
) -> RetrievalMetrics:
    """per_query: (검색결과 청크 리스트, 정답 doc_id 집합) 페어 리스트."""
    r1 = r3 = r5 = r10 = mrr = 0.0
    n = len(per_query)
    if n == 0:
        return RetrievalMetrics(0, 0, 0, 0, 0, 0)
    for retrieved, expected in per_query:
        docs = _retrieved_doc_ids_in_order(retrieved)
        r1 += recall_at_k(docs, expected, 1)
        r3 += recall_at_k(docs, expected, 3)
        r5 += recall_at_k(docs, expected, 5)
        r10 += recall_at_k(docs, expected, 10)
        mrr += reciprocal_rank(docs, expected)
    return RetrievalMetrics(
        recall_at_1=r1 / n,
        recall_at_3=r3 / n,
        recall_at_5=r5 / n,
        recall_at_10=r10 / n,
        mrr=mrr / n,
        n_queries=n,
    )
