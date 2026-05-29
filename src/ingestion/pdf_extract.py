"""PDF 텍스트 추출. 금감원 보도자료 본문은 PDF에 들어있음."""
from __future__ import annotations

import io

import pymupdf

from src.logging_setup import get_logger

logger = get_logger(__name__)


def extract_text(pdf_bytes: bytes) -> str:
    """PDF bytes에서 텍스트 추출. 페이지 구분자로 줄바꿈 2개 사용."""
    try:
        doc = pymupdf.open(stream=io.BytesIO(pdf_bytes), filetype="pdf")
    except Exception as e:
        logger.warning("pymupdf open failed: %s", e)
        return ""
    parts: list[str] = []
    for page in doc:
        text = page.get_text("text")
        if text and text.strip():
            parts.append(text.strip())
    doc.close()
    return "\n\n".join(parts)
