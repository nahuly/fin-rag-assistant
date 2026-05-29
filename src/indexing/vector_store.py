"""ChromaDB 영구 저장소 래퍼."""
from __future__ import annotations

import chromadb
from chromadb.config import Settings

from src.config import CHROMA_DIR
from src.models import Chunk

COLLECTION = "fss_chunks"


def get_collection() -> chromadb.Collection:
    client = chromadb.PersistentClient(
        path=str(CHROMA_DIR),
        settings=Settings(anonymized_telemetry=False),
    )
    return client.get_or_create_collection(
        name=COLLECTION,
        metadata={"hnsw:space": "cosine"},
    )


def upsert_chunks(chunks: list[Chunk], embeddings) -> None:  # type: ignore[no-untyped-def]
    coll = get_collection()
    coll.upsert(
        ids=[c.chunk_id for c in chunks],
        embeddings=embeddings.tolist(),
        documents=[c.text for c in chunks],
        metadatas=[
            {
                "doc_id": c.doc_id,
                "title": c.title,
                "source": c.source,
                "source_url": c.source_url,
                "published_at": c.published_at or "",
                "order": c.order,
            }
            for c in chunks
        ],
    )


def count() -> int:
    return get_collection().count()
