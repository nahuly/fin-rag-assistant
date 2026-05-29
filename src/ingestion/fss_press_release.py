"""금융감독원 보도자료 수집기.

소스: https://www.fss.or.kr/fss/bbs/B0000188/list.do (보도자료)

이 모듈은 공개 게시판의 HTML을 파싱한다. 정부 사이트는 레이아웃이 종종 바뀌므로
selector는 별도 상수로 분리해서 유지보수 쉽게 했다.
"""
from __future__ import annotations

import json
import re
from datetime import datetime, date
from pathlib import Path
from typing import Iterator

from bs4 import BeautifulSoup

from src.config import RAW_DIR
from src.ingestion.http_client import PoliteClient
from src.ingestion.pdf_extract import extract_text as extract_pdf_text
from src.logging_setup import get_logger
from src.models import RawDocument

logger = get_logger(__name__)

BASE_URL = "https://www.fss.or.kr"
LIST_PATH = "/fss/bbs/B0000188/list.do"
DETAIL_PATH = "/fss/bbs/B0000188/view.do"
MENU_NO = "200218"


def _parse_date(s: str) -> date | None:
    s = s.strip()
    m = re.search(r"(\d{4})[.\-/](\d{1,2})[.\-/](\d{1,2})", s)
    if not m:
        return None
    y, mo, d = (int(x) for x in m.groups())
    try:
        return date(y, mo, d)
    except ValueError:
        return None


def _absurl(href: str) -> str:
    if href.startswith("http"):
        return href
    return BASE_URL + href


def _extract_list_items(html: str) -> list[dict[str, str]]:
    """목록 페이지에서 (제목, 상세링크, 날짜, 부서) 추출.

    HTML 구조 (2026-05 기준):
      td[0] = 번호, td[1] = 제목(상세링크), td[2] = 부서, td[3] = 등록일, ...
    """
    soup = BeautifulSoup(html, "lxml")
    items: list[dict[str, str]] = []
    for row in soup.select("table tbody tr"):
        cells = row.find_all("td")
        if len(cells) < 4:
            continue
        title_link = cells[1].find("a", href=re.compile(r"/view\.do"))
        if not title_link:
            continue
        items.append(
            {
                "title": title_link.get_text(strip=True),
                "href": title_link.get("href", ""),
                "department": cells[2].get_text(strip=True),
                "date_str": cells[3].get_text(strip=True),
            }
        )
    return items


def _extract_detail(html: str) -> tuple[str, str | None, list[str]]:
    """상세 페이지에서 (요약, 발행일, PDF 다운로드 URL 목록) 추출.

    금감원 보도자료 본문 전문은 첨부 PDF에 있다. 웹의 div.dbdata는 핵심 요약 몇 줄만.
    """
    soup = BeautifulSoup(html, "lxml")

    summary_el = soup.select_one(".bd-view .dbdata")
    summary = summary_el.get_text("\n", strip=True) if summary_el else ""

    pub_date: date | None = None
    inline = soup.select_one(".bd-view dl.inline")
    if inline:
        pub_date = _parse_date(inline.get_text(" ", strip=True))

    pdf_urls: list[str] = []
    seen: set[str] = set()
    for a in soup.select(".bd-view .file-list a"):
        href = a.get("href", "")
        label = a.get_text(strip=True).lower()
        # fileDown.do 링크 중 .pdf 파일만 (문서뷰어 링크 제외)
        if "filedown.do" in href.lower() and ".pdf" in label and href not in seen:
            pdf_urls.append(_absurl(href))
            seen.add(href)

    return summary, (pub_date.isoformat() if pub_date else None), pdf_urls


def fetch_list_page(client: PoliteClient, page: int = 1) -> list[dict[str, str]]:
    resp = client.get(BASE_URL + LIST_PATH, params={"menuNo": MENU_NO, "pageIndex": page})
    return _extract_list_items(resp.text)


def fetch_detail(
    client: PoliteClient,
    list_item: dict[str, str],
    include_pdf: bool = True,
    max_pdfs_per_doc: int = 2,
) -> RawDocument | None:
    href = list_item["href"]
    if not href:
        return None
    detail_url = _absurl(href)
    try:
        resp = client.get(detail_url)
    except Exception as e:
        logger.warning("detail fetch failed %s: %s", detail_url, e)
        return None
    summary, pub_iso, pdf_urls = _extract_detail(resp.text)

    pdf_texts: list[str] = []
    if include_pdf and pdf_urls:
        for pdf_url in pdf_urls[:max_pdfs_per_doc]:
            try:
                pdf_resp = client.get(pdf_url)
                text = extract_pdf_text(pdf_resp.content)
                if text and len(text.strip()) > 100:
                    pdf_texts.append(text)
            except Exception as e:
                logger.warning("pdf fetch/extract failed %s: %s", pdf_url, e)

    body_parts: list[str] = []
    if summary:
        body_parts.append(f"[요약]\n{summary}")
    if pdf_texts:
        body_parts.append("[전문]\n" + "\n\n".join(pdf_texts))
    body = "\n\n".join(body_parts).strip()

    if len(body) < 50:
        logger.debug("body too short, skipping: %s", list_item["title"])
        return None

    doc_id = f"fss_pr_{abs(hash(detail_url)) % (10 ** 12)}"
    pub_date = _parse_date(list_item.get("date_str", "")) or (
        date.fromisoformat(pub_iso) if pub_iso else None
    )
    dept = list_item.get("department") or "금융감독원"
    return RawDocument(
        doc_id=doc_id,
        title=list_item["title"],
        body=body,
        source="press_release",
        source_url=detail_url,
        published_at=pub_date,
        category=f"금융감독원 보도자료 / {dept}",
        fetched_at=datetime.now().isoformat(timespec="seconds"),
    )


def crawl(max_pages: int = 5) -> Iterator[RawDocument]:
    client = PoliteClient()
    for page in range(1, max_pages + 1):
        logger.info("fetching list page %d", page)
        items = fetch_list_page(client, page)
        if not items:
            logger.info("no more items at page %d", page)
            break
        for it in items:
            doc = fetch_detail(client, it)
            if doc:
                yield doc


def save_raw(docs: list[RawDocument], filename: str = "fss_press_releases.jsonl") -> Path:
    out_path = RAW_DIR / filename
    with out_path.open("w", encoding="utf-8") as f:
        for doc in docs:
            f.write(doc.model_dump_json() + "\n")
    logger.info("saved %d docs to %s", len(docs), out_path)
    return out_path


def main(max_pages: int = 5) -> None:
    docs = list(crawl(max_pages=max_pages))
    save_raw(docs)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--pages", type=int, default=5)
    args = parser.parse_args()
    main(max_pages=args.pages)
