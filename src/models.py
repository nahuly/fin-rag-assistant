"""도메인 데이터 모델."""
from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field

SourceType = Literal["press_release", "glossary", "guide"]


class RawDocument(BaseModel):
    """크롤링 직후 원본 문서."""

    doc_id: str
    title: str
    body: str
    source: SourceType
    source_url: str
    published_at: date | None = None
    category: str | None = None
    fetched_at: str  # ISO datetime


class Chunk(BaseModel):
    """임베딩 단위. 원문서를 청킹한 결과."""

    chunk_id: str
    doc_id: str
    text: str
    order: int
    title: str
    source: SourceType
    source_url: str
    published_at: str | None = None


class RetrievedChunk(BaseModel):
    """검색 결과. 점수 포함."""

    chunk: Chunk
    score: float
    retriever: Literal["bm25", "dense", "hybrid", "rerank"]


class Citation(BaseModel):
    """답변에 포함되는 인용."""

    chunk_id: str
    title: str
    source_url: str
    snippet: str


class Answer(BaseModel):
    """최종 응답."""

    question: str
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    confidence: float = 0.0  # 0~1
    used_chunks: list[str] = Field(default_factory=list)
    invalid_citation_count: int = 0  # 환각 출처번호 (컨텍스트에 없는 [출처N]) 개수
