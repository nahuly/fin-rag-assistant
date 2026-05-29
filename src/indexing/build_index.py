"""인덱스 빌드 파이프라인: raw JSONL → 청킹 → 임베딩 + BM25 → 저장."""
from __future__ import annotations

import json
from pathlib import Path

from src.config import RAW_DIR
from src.indexing import bm25_store, vector_store
from src.indexing.chunker import chunk_document
from src.indexing.embedder import embed
from src.logging_setup import get_logger
from src.models import Chunk, RawDocument

logger = get_logger(__name__)


def load_raw(jsonl_path: Path) -> list[RawDocument]:
    with jsonl_path.open(encoding="utf-8") as f:
        return [RawDocument.model_validate_json(line) for line in f if line.strip()]


def main(raw_path: Path = RAW_DIR / "fss_press_releases.jsonl") -> None:
    docs = load_raw(raw_path)
    logger.info("loaded %d documents", len(docs))

    chunks: list[Chunk] = []
    for d in docs:
        chunks.extend(chunk_document(d))
    logger.info("chunked into %d pieces", len(chunks))

    # Dense
    logger.info("embedding...")
    vecs = embed([c.text for c in chunks])
    vector_store.upsert_chunks(chunks, vecs)
    logger.info("ChromaDB total chunks: %d", vector_store.count())

    # Sparse
    idx = bm25_store.build(chunks)
    bm25_store.save(idx)
    logger.info("done.")


if __name__ == "__main__":
    main()
