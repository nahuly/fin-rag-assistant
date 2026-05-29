"""Hybrid 검색: BM25 (sparse) + Dense (BGE-M3) → Reciprocal Rank Fusion.

RRF는 두 검색기의 절대 점수 스케일이 달라도 잘 동작한다 (순위 기반).
"""
from __future__ import annotations

from collections import defaultdict
from functools import lru_cache

from src.config import TOP_K_BM25, TOP_K_DENSE
from src.indexing import bm25_store, vector_store
from src.indexing.embedder import embed
from src.logging_setup import get_logger
from src.models import Chunk, RetrievedChunk

logger = get_logger(__name__)


@lru_cache(maxsize=1)
def _get_bm25():  # type: ignore[no-untyped-def]
    return bm25_store.load()


def _chunks_from_chroma(chunk_ids: list[str]) -> dict[str, Chunk]:
    if not chunk_ids:
        return {}
    coll = vector_store.get_collection()
    res = coll.get(ids=chunk_ids)
    out: dict[str, Chunk] = {}
    for cid, doc, meta in zip(res["ids"], res["documents"], res["metadatas"]):
        out[cid] = Chunk(
            chunk_id=cid,
            doc_id=meta["doc_id"],
            text=doc,
            order=int(meta.get("order", 0)),
            title=meta["title"],
            source=meta["source"],
            source_url=meta["source_url"],
            published_at=meta.get("published_at") or None,
        )
    return out


def dense_search(query: str, top_k: int = TOP_K_DENSE) -> list[tuple[str, float]]:
    coll = vector_store.get_collection()
    qv = embed([query])[0]
    res = coll.query(query_embeddings=[qv.tolist()], n_results=top_k)
    ids = res["ids"][0]
    distances = res["distances"][0]
    # cosine distance → similarity
    return [(cid, 1.0 - dist) for cid, dist in zip(ids, distances)]


def bm25_search(query: str, top_k: int = TOP_K_BM25) -> list[tuple[str, float]]:
    return _get_bm25().search(query, top_k=top_k)


def reciprocal_rank_fusion(
    ranked_lists: list[list[tuple[str, float]]],
    k: int = 60,
) -> list[tuple[str, float]]:
    """RRF: score = sum(1 / (k + rank)) over all rankers."""
    scores: dict[str, float] = defaultdict(float)
    for ranking in ranked_lists:
        for rank, (cid, _) in enumerate(ranking):
            scores[cid] += 1.0 / (k + rank + 1)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


def hybrid_search(
    query: str,
    top_k: int = 10,
    bm25_k: int = TOP_K_BM25,
    dense_k: int = TOP_K_DENSE,
) -> list[RetrievedChunk]:
    dense = dense_search(query, top_k=dense_k)
    sparse = bm25_search(query, top_k=bm25_k)
    fused = reciprocal_rank_fusion([dense, sparse])[:top_k]
    chunk_map = _chunks_from_chroma([cid for cid, _ in fused])
    return [
        RetrievedChunk(chunk=chunk_map[cid], score=score, retriever="hybrid")
        for cid, score in fused
        if cid in chunk_map
    ]
