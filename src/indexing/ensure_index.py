"""앱 시작시 인덱스 존재 확인. 없으면 raw JSONL에서 자동 빌드.

HF Spaces 같이 stateless 환경에서 첫 실행에 호출. 1208 청크 임베딩 ~1-2분.
이후엔 chroma_db, bm25_index.pkl이 디스크에 있으면 건너뜀.
"""
from __future__ import annotations

from src.config import CHROMA_DIR, RAW_DIR
from src.indexing.bm25_store import BM25_PATH
from src.logging_setup import get_logger

logger = get_logger(__name__)


def is_index_ready() -> bool:
    chroma_sqlite = CHROMA_DIR / "chroma.sqlite3"
    return chroma_sqlite.exists() and BM25_PATH.exists()


def ensure_index() -> None:
    """인덱스가 없으면 raw JSONL에서 빌드. 있으면 즉시 반환."""
    if is_index_ready():
        logger.info("index ready (chroma+bm25 found)")
        return

    raw_path = RAW_DIR / "fss_press_releases.jsonl"
    if not raw_path.exists():
        raise RuntimeError(
            f"인덱스를 빌드할 raw 데이터가 없습니다: {raw_path}\n"
            f"수집 명령: uv run python -m src.ingestion.fss_press_release --pages 10"
        )

    logger.info("index missing — building from %s ...", raw_path)
    from src.indexing.build_index import main as build_main

    build_main(raw_path)
    logger.info("index build complete")
