"""중앙 설정. .env에서 환경변수 로드."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
CHROMA_DIR = ROOT_DIR / "chroma_db"
LOGS_DIR = ROOT_DIR / "logs"

for _d in (RAW_DIR, PROCESSED_DIR, CHROMA_DIR, LOGS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
DATA_GO_KR_API_KEY = os.getenv("DATA_GO_KR_API_KEY", "")

# Models
EMBEDDING_MODEL = "BAAI/bge-m3"  # 다국어, 한국어 강함
CLAUDE_MODEL = "claude-haiku-4-5-20251001"  # 비용·속도 위주
CLAUDE_MODEL_DEEP = "claude-sonnet-4-6"  # 어려운 질문용

# Retrieval
CHUNK_SIZE = 500
CHUNK_OVERLAP = 80
TOP_K_DENSE = 15
TOP_K_BM25 = 15
TOP_K_FINAL = 10  # rerank 후 최종. 6→10 변경: 답변평가에서 Completeness 부족 발견

# Crawling
REQUEST_DELAY_SEC = 1.5
REQUEST_TIMEOUT = 15
USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
