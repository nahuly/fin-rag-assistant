"""공공기관 사이트 크롤링용 HTTP 클라이언트. Rate limit + retry."""
from __future__ import annotations

import time
from typing import Any

import requests
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from src.config import REQUEST_DELAY_SEC, REQUEST_TIMEOUT, USER_AGENT
from src.logging_setup import get_logger

logger = get_logger(__name__)


class PoliteClient:
    """공공기관 서버를 배려하는 클라이언트.

    - User-Agent 명시
    - 요청 간 최소 간격 유지
    - 실패시 지수 백오프
    """

    def __init__(self, delay_sec: float = REQUEST_DELAY_SEC) -> None:
        self.delay_sec = delay_sec
        self._last_request_ts = 0.0
        self._session = requests.Session()
        self._session.headers.update({"User-Agent": USER_AGENT})

    def _throttle(self) -> None:
        elapsed = time.time() - self._last_request_ts
        if elapsed < self.delay_sec:
            time.sleep(self.delay_sec - elapsed)
        self._last_request_ts = time.time()

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=2, min=2, max=20),
        retry=retry_if_exception_type((requests.RequestException,)),
        reraise=True,
    )
    def get(self, url: str, params: dict[str, Any] | None = None) -> requests.Response:
        self._throttle()
        logger.debug("GET %s params=%s", url, params)
        resp = self._session.get(url, params=params, timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()
        return resp
