"""LLM-as-judge: Claude로 답변 품질 평가.

기준 3개를 각각 1-5점으로 평가:
- faithfulness: 컨텍스트 근거에 충실한가 (hallucination 없음)
- relevance: 질문에 정확히 답했는가
- completeness: 모범답안 대비 충분히 완전한가
"""
from __future__ import annotations

import json
import re

import anthropic

from src.config import ANTHROPIC_API_KEY, CLAUDE_MODEL
from src.logging_setup import get_logger

logger = get_logger(__name__)

JUDGE_PROMPT = """너는 RAG 챗봇 답변을 평가하는 엄격한 평가자다. 아래 답변을 3개 기준으로 1~5점으로 평가하라.

[기준]
1. faithfulness (근거 충실도): 답변이 [참고 자료] 안에서만 만들어졌는가? 자료에 없는 내용을 지어내면 감점.
2. relevance (질문 관련성): 답변이 [질문]에 정확히 답했는가? 빗나가거나 일반론이면 감점.
3. completeness (완전성): [모범 답안] 대비 핵심 내용을 충분히 다뤘는가? 부족하면 감점.

[점수 정의]
- 5: 완벽
- 4: 좋음, 사소한 미흡
- 3: 보통, 일부 미흡
- 2: 부족
- 1: 매우 나쁨

[질문]
{question}

[참고 자료]
{context}

[모범 답안]
{reference}

[평가 대상 답변]
{answer}

[출력 형식 - JSON만, 다른 설명 금지]
{{"faithfulness": <1-5>, "relevance": <1-5>, "completeness": <1-5>, "reason": "한 줄 평"}}
"""


def _parse(raw: str) -> dict | None:
    m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def judge(
    question: str,
    context: str,
    reference: str,
    answer: str,
    model: str = CLAUDE_MODEL,
) -> dict:
    """평가 결과 dict: faithfulness, relevance, completeness, reason."""
    if not ANTHROPIC_API_KEY:
        raise RuntimeError("ANTHROPIC_API_KEY 가 .env에 없습니다.")
    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
    resp = client.messages.create(
        model=model,
        max_tokens=400,
        messages=[
            {
                "role": "user",
                "content": JUDGE_PROMPT.format(
                    question=question,
                    context=context[:6000],
                    reference=reference,
                    answer=answer,
                ),
            }
        ],
    )
    raw = "".join(b.text for b in resp.content if hasattr(b, "text"))
    parsed = _parse(raw)
    if not parsed:
        logger.warning("judge parse failed; defaulting to 0s")
        return {"faithfulness": 0, "relevance": 0, "completeness": 0, "reason": "parse_error"}
    return parsed
