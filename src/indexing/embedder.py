"""임베딩. BGE-M3 (다국어, 한국어 강함).

처음 호출시 모델 다운로드(~2GB). MPS(Apple Silicon)가 있으면 자동 사용.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer

from src.config import EMBEDDING_MODEL
from src.logging_setup import get_logger

logger = get_logger(__name__)


@lru_cache(maxsize=1)
def get_model() -> SentenceTransformer:
    logger.info("loading embedding model: %s", EMBEDDING_MODEL)
    return SentenceTransformer(EMBEDDING_MODEL)


def embed(texts: list[str], batch_size: int = 16) -> np.ndarray:
    """텍스트 리스트 → (N, D) numpy 배열, L2 정규화 포함."""
    model = get_model()
    vecs = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=len(texts) > 32,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    return vecs
