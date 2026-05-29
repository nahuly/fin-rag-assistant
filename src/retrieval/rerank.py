"""LLM 기반 Reranker.

후보 청크들을 Claude Haiku에 한꺼번에 보여주고, 질문과 가장 관련 높은 N개를
0-10 점수로 평가받아 재순위. Cross-encoder 대비 한국어 강하고, 셋업이 쉽다.
"""
from __future__ import annotations

import json
import re

import anthropic

from src.config import ANTHROPIC_API_KEY, CLAUDE_MODEL, TOP_K_FINAL
from src.logging_setup import get_logger
from src.models import RetrievedChunk

logger = get_logger(__name__)

_RERANK_PROMPT = """사용자 질문과 각 문서 조각의 관련도를 0~10 정수로 평가해줘.
- 10: 질문에 직접 답하는 핵심 근거
- 7-9: 질문과 매우 관련됨
- 4-6: 부분적으로 관련됨
- 0-3: 거의/전혀 무관

답변은 JSON 배열로만 출력. 설명·다른 텍스트 금지.
형식: [{{"id": "<chunk_id>", "score": <0-10 정수>}}, ...]

[질문]
{question}

[문서 조각들]
{passages}
"""


def _format_passages(chunks: list[RetrievedChunk]) -> str:
    parts: list[str] = []
    for i, rc in enumerate(chunks, 1):
        snippet = rc.chunk.text[:600].replace("\n", " ")
        parts.append(f"#{i} id={rc.chunk.chunk_id}\n제목: {rc.chunk.title}\n본문: {snippet}")
    return "\n\n".join(parts)


def _parse_scores(raw: str) -> dict[str, float]:
    # Claude가 가끔 ```json ... ``` 으로 감싸는 경우 처리
    m = re.search(r"\[.*\]", raw, flags=re.DOTALL)
    if not m:
        return {}
    try:
        items = json.loads(m.group(0))
        return {it["id"]: float(it["score"]) for it in items if "id" in it and "score" in it}
    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as e:
        logger.warning("rerank parse failed: %s", e)
        return {}


def rerank(
    question: str,
    candidates: list[RetrievedChunk],
    top_n: int = TOP_K_FINAL,
    model: str = CLAUDE_MODEL,
) -> list[RetrievedChunk]:
    if not candidates:
        return []
    if not ANTHROPIC_API_KEY:
        logger.warning("ANTHROPIC_API_KEY missing; skipping rerank")
        return candidates[:top_n]

    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
    prompt = _RERANK_PROMPT.format(
        question=question,
        passages=_format_passages(candidates),
    )
    resp = client.messages.create(
        model=model,
        max_tokens=1024,
        messages=[{"role": "user", "content": prompt}],
    )
    raw = "".join(b.text for b in resp.content if hasattr(b, "text"))
    scores = _parse_scores(raw)

    if not scores:
        logger.warning("no scores parsed; falling back to original order")
        return candidates[:top_n]

    reranked = sorted(
        candidates,
        key=lambda rc: scores.get(rc.chunk.chunk_id, 0.0),
        reverse=True,
    )
    out: list[RetrievedChunk] = []
    for rc in reranked[:top_n]:
        new_score = scores.get(rc.chunk.chunk_id, 0.0) / 10.0
        out.append(RetrievedChunk(chunk=rc.chunk, score=new_score, retriever="rerank"))
    return out
