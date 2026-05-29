"""BM25 인덱스. kiwipiepy로 한국어 형태소 분석 후 BM25Okapi에 적재.

ChromaDB가 dense면, 여기는 sparse 보조. Hybrid 검색에서 둘을 합친다.
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path

from kiwipiepy import Kiwi
from rank_bm25 import BM25Okapi

from src.config import PROCESSED_DIR
from src.logging_setup import get_logger
from src.models import Chunk

logger = get_logger(__name__)

BM25_PATH = PROCESSED_DIR / "bm25_index.pkl"

_KIWI = Kiwi()

_STOP_POS = {"JKS", "JKC", "JKG", "JKO", "JKB", "JKV", "JKQ", "JX", "JC", "EP", "EF", "EC", "ETN", "ETM", "SF", "SP", "SS", "SE", "SO", "SW"}


def _tokenize(text: str) -> list[str]:
    """한국어 형태소 분석 후 의미 있는 품사만 추출 (체언/용언/외국어/숫자)."""
    tokens: list[str] = []
    for tok in _KIWI.tokenize(text):
        if tok.tag in _STOP_POS:
            continue
        if len(tok.form) < 2 and tok.tag.startswith("S"):
            continue
        tokens.append(tok.form.lower())
    return tokens


@dataclass
class BM25Index:
    bm25: BM25Okapi
    chunk_ids: list[str] = field(default_factory=list)

    def search(self, query: str, top_k: int = 15) -> list[tuple[str, float]]:
        scores = self.bm25.get_scores(_tokenize(query))
        ranked = sorted(zip(self.chunk_ids, scores), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]


def build(chunks: list[Chunk]) -> BM25Index:
    logger.info("tokenizing %d chunks for BM25", len(chunks))
    tokenized = [_tokenize(c.text) for c in chunks]
    bm25 = BM25Okapi(tokenized)
    return BM25Index(bm25=bm25, chunk_ids=[c.chunk_id for c in chunks])


def save(index: BM25Index, path: Path = BM25_PATH) -> None:
    with path.open("wb") as f:
        pickle.dump(index, f)
    logger.info("saved BM25 index to %s", path)


def load(path: Path = BM25_PATH) -> BM25Index:
    with path.open("rb") as f:
        return pickle.load(f)
