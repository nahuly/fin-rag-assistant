"""Claude 답변 생성기.

핵심 설계:
- 컨텍스트 청크에 [출처N] 라벨 부여
- 답변에 [출처N] 마커 반드시 포함하도록 시스템 프롬프트로 강제
- 근거 부족 시 "제공된 자료에서 확인할 수 없습니다"라고 답변하도록 명시
- 답변 텍스트에서 [출처N] 마커를 파싱해 Citation 객체로 변환
"""
from __future__ import annotations

import re
from typing import Iterator

import anthropic

from src.config import ANTHROPIC_API_KEY, CLAUDE_MODEL_DEEP
from src.logging_setup import get_logger
from src.models import Answer, Citation, RetrievedChunk

logger = get_logger(__name__)

SYSTEM_PROMPT = """너는 금융감독원 보도자료를 근거로 시민/공무원의 금융 관련 질문에 답하는 도우미야.

규칙 (반드시 지킬 것):
1. 답변은 반드시 아래 [참고 자료] 안의 내용만 근거로 작성한다.
2. 외부 지식, 추측, 일반 상식은 사용하지 않는다.
3. 모든 사실 주장 뒤에는 근거가 되는 출처를 [출처N] 형식으로 명시한다.
   예: "은행은 보이스피싱 의심 거래를 지연이체할 수 있다 [출처1]."
4. **[출처N]에서 N은 반드시 [참고 자료]에 실제로 존재하는 번호여야 한다.**
   존재하지 않는 번호를 절대 만들지 말 것. 예: 참고자료에 [출처1]~[출처10]만 있으면 [출처11] 같은 번호 절대 사용 금지.
5. 자료에 **구체적 수치·날짜·금액·비율**이 있다면 답변에 반드시 그대로 포함한다.
   예: "보이스피싱 피해가 35.3% 감소했다 [출처3]" (○) / "피해가 크게 줄었다" (✗ - 수치 누락)
6. [참고 자료]에 답이 없거나 부족하면 다음 문구로 답한다:
   "제공된 금융감독원 자료에서는 해당 내용을 확인할 수 없습니다."
7. 답변은 한국어로, 시민이 이해하기 쉽게 작성한다.
8. 정책·제도명은 정확히 인용하되, 어려운 용어는 쉬운 말로 풀어준다.
9. 짧고 정확하게. 불필요한 도입부("좋은 질문이네요" 등) 금지."""


USER_TEMPLATE = """[참고 자료]
아래 참고 자료에는 [출처1]부터 [출처{n_sources}]까지 총 {n_sources}개가 있다. 답변의 출처번호는 반드시 이 범위 안에서만 써야 한다.

{context}

[질문]
{question}

위 규칙을 지켜 답변해줘."""


def _build_context(chunks: list[RetrievedChunk]) -> tuple[str, dict[int, RetrievedChunk]]:
    """청크 리스트 → 라벨링된 컨텍스트 문자열 + 라벨번호→청크 매핑."""
    parts: list[str] = []
    label_map: dict[int, RetrievedChunk] = {}
    for i, rc in enumerate(chunks, 1):
        label_map[i] = rc
        date_str = f" ({rc.chunk.published_at})" if rc.chunk.published_at else ""
        parts.append(
            f"[출처{i}] 제목: {rc.chunk.title}{date_str}\n"
            f"URL: {rc.chunk.source_url}\n"
            f"내용: {rc.chunk.text}"
        )
    return "\n\n---\n\n".join(parts), label_map


_CITATION_RE = re.compile(r"\[출처\s*(\d+)\]")


def _extract_citations(
    answer_text: str,
    label_map: dict[int, RetrievedChunk],
) -> list[Citation]:
    seen: set[int] = set()
    cites: list[Citation] = []
    for m in _CITATION_RE.finditer(answer_text):
        n = int(m.group(1))
        if n in seen or n not in label_map:
            continue
        seen.add(n)
        rc = label_map[n]
        cites.append(
            Citation(
                chunk_id=rc.chunk.chunk_id,
                title=rc.chunk.title,
                source_url=rc.chunk.source_url,
                snippet=rc.chunk.text[:200] + ("..." if len(rc.chunk.text) > 200 else ""),
            )
        )
    return cites


def _grounded(answer_text: str) -> bool:
    """답변이 근거를 갖췄는지: 출처 마커가 있거나, 명시적 '확인불가' 답변."""
    if _CITATION_RE.search(answer_text):
        return True
    return "확인할 수 없습니다" in answer_text


def _filter_invalid_citations(
    answer_text: str,
    label_map: dict[int, RetrievedChunk],
) -> tuple[str, int]:
    """답변에서 존재하지 않는 [출처N] 마커를 제거한다.

    LLM이 가끔 컨텍스트에 없는 번호를 인용하는 환각을 방어. 잘못된 마커는
    조용히 삭제하고 위반 카운트만 반환 (Answer.invalid_citation_count에 저장).
    """
    valid_ids = set(label_map.keys())
    invalid_count = 0

    def _sub(m: re.Match[str]) -> str:
        nonlocal invalid_count
        n = int(m.group(1))
        if n in valid_ids:
            return m.group(0)
        invalid_count += 1
        return ""

    cleaned = _CITATION_RE.sub(_sub, answer_text)
    # 연속 공백/문장 끝 공백 정리
    cleaned = re.sub(r"[ \t]+([\.,;:!?\)\]])", r"\1", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    return cleaned, invalid_count


def generate(
    question: str,
    retrieved: list[RetrievedChunk],
    model: str = CLAUDE_MODEL_DEEP,
    max_tokens: int = 1024,
) -> Answer:
    if not ANTHROPIC_API_KEY:
        raise RuntimeError("ANTHROPIC_API_KEY 가 .env에 없습니다.")

    context, label_map = _build_context(retrieved)
    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

    resp = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        system=SYSTEM_PROMPT,
        messages=[
            {
                "role": "user",
                "content": USER_TEMPLATE.format(
                    context=context, question=question, n_sources=len(label_map)
                ),
            }
        ],
    )
    raw_text = "".join(b.text for b in resp.content if hasattr(b, "text")).strip()
    text, invalid_n = _filter_invalid_citations(raw_text, label_map)
    if invalid_n:
        logger.warning("filtered %d invalid citation marker(s)", invalid_n)
    citations = _extract_citations(text, label_map)
    confidence = 0.9 if _grounded(text) and citations else (0.3 if "확인할 수 없습니다" in text else 0.5)

    return Answer(
        question=question,
        answer=text,
        citations=citations,
        confidence=confidence,
        used_chunks=[rc.chunk.chunk_id for rc in retrieved],
        invalid_citation_count=invalid_n,
    )


def stream(
    question: str,
    retrieved: list[RetrievedChunk],
    model: str = CLAUDE_MODEL_DEEP,
    max_tokens: int = 1024,
) -> Iterator[str]:
    """스트리밍 응답. UI용. 텍스트 chunk를 yield.

    주의: 스트리밍 중에는 invalid citation 필터링이 불가능 (전체 답변이 누적된 후 가능).
    UI에서 스트림이 끝난 후 _filter_invalid_citations를 추가로 호출해야 한다.
    """
    if not ANTHROPIC_API_KEY:
        raise RuntimeError("ANTHROPIC_API_KEY 가 .env에 없습니다.")
    context, label_map = _build_context(retrieved)
    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
    with client.messages.stream(
        model=model,
        max_tokens=max_tokens,
        system=SYSTEM_PROMPT,
        messages=[
            {
                "role": "user",
                "content": USER_TEMPLATE.format(
                    context=context, question=question, n_sources=len(label_map)
                ),
            }
        ],
    ) as s:
        for text in s.text_stream:
            yield text
