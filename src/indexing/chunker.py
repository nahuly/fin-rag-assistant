"""한국어 친화 청킹.

전략:
- 문장 경계(마침표/줄바꿈) 기준으로 분할
- 한 청크는 CHUNK_SIZE자 이내, CHUNK_OVERLAP자 오버랩
- 단락 구조([요약]/[전문] 등)를 가능한 보존
"""
from __future__ import annotations

import re

from src.config import CHUNK_OVERLAP, CHUNK_SIZE
from src.models import Chunk, RawDocument

_SENT_SPLIT = re.compile(r"(?<=[\.。!?])\s+|\n{2,}")


def _split_sentences(text: str) -> list[str]:
    parts = _SENT_SPLIT.split(text)
    return [p.strip() for p in parts if p and p.strip()]


def _pack_chunks(sentences: list[str], size: int, overlap: int) -> list[str]:
    """문장 리스트를 size자 이내 청크로 묶고, overlap만큼 다음 청크에 이월."""
    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for sent in sentences:
        if cur_len + len(sent) + 1 > size and cur:
            chunks.append(" ".join(cur).strip())
            # overlap만큼 마지막 문장을 다음 청크 시작으로
            keep: list[str] = []
            keep_len = 0
            for s in reversed(cur):
                if keep_len + len(s) + 1 > overlap:
                    break
                keep.insert(0, s)
                keep_len += len(s) + 1
            cur = keep
            cur_len = keep_len
        cur.append(sent)
        cur_len += len(sent) + 1
    if cur:
        chunks.append(" ".join(cur).strip())
    return [c for c in chunks if len(c) >= 50]


def chunk_document(
    doc: RawDocument,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[Chunk]:
    sentences = _split_sentences(doc.body)
    texts = _pack_chunks(sentences, chunk_size, chunk_overlap)
    out: list[Chunk] = []
    pub_iso = doc.published_at.isoformat() if doc.published_at else None
    for i, text in enumerate(texts):
        out.append(
            Chunk(
                chunk_id=f"{doc.doc_id}_c{i:03d}",
                doc_id=doc.doc_id,
                text=text,
                order=i,
                title=doc.title,
                source=doc.source,
                source_url=doc.source_url,
                published_at=pub_iso,
            )
        )
    return out
