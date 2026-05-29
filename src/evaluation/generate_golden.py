"""수집된 보도자료에서 Claude로 골든셋 질문 자동 생성.

전략:
- 100개 보도자료에서 균등 샘플링 (다양성 확보)
- 각 문서마다 질문 1개 생성 (총 50개)
- 질문 다양성: factoid / how-to / definition / impact 4가지 유형 순환
- 난이도: easy/medium/hard 자동 라벨
- 생성 후 사람 검수 필수 (notes 비워둠)
"""
from __future__ import annotations

import json
import random
import re

import anthropic

from src.config import ANTHROPIC_API_KEY, CLAUDE_MODEL
from src.config import RAW_DIR
from src.evaluation.golden_set import GOLDEN_PATH, GoldenQuestion, save
from src.indexing.build_index import load_raw
from src.logging_setup import get_logger
from src.models import RawDocument

logger = get_logger(__name__)

QUESTION_TYPES = [
    ("factoid", "구체적 사실/숫자/일정을 묻는 질문"),
    ("how_to", "절차/방법을 묻는 질문 (예: '어떻게 신청하나요?')"),
    ("definition", "용어/제도를 묻는 질문 (예: '○○이 무엇인가요?')"),
    ("impact", "영향/의의를 묻는 질문 (예: '이 정책이 시민에게 어떤 영향?')"),
]

PROMPT = """아래는 금융감독원 보도자료다. 이 자료에서 시민이나 공무원이 실제로 물어볼 만한 질문을 1개 생성해줘.

[질문 유형]
- 유형: {qtype_name}
- 설명: {qtype_desc}

[작성 규칙]
1. 질문은 자연스러운 한국어 구어체로.
2. 보도자료를 안 본 사람이 일상에서 물어볼 만한 형태로.
3. 보도자료 본문에 명확한 답이 있어야 한다.
4. 답변에 들어가야 하는 핵심 키워드 3~6개를 함께 뽑아줘.
5. 모범 답안을 2~4문장으로 작성해줘.
6. 난이도(easy/medium/hard) 평가:
   - easy: 본문에 직접 답이 있음
   - medium: 본문의 여러 부분을 종합해야 함
   - hard: 추론/요약이 필요

[보도자료]
제목: {title}
카테고리: {category}
발행일: {published_at}

본문:
{body}

[출력 형식 - JSON만, 다른 설명 금지]
{{
  "question": "질문 텍스트",
  "expected_keywords": ["키워드1", "키워드2", ...],
  "reference_answer": "모범 답안 2~4문장",
  "category": "토픽 (예: 보이스피싱, 은행감독, 자본비율 등)",
  "difficulty": "easy" | "medium" | "hard"
}}
"""


def _parse_response(raw: str) -> dict | None:
    m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        logger.warning("json parse failed: %s", raw[:200])
        return None


def _sample_docs(docs: list[RawDocument], n: int) -> list[RawDocument]:
    """본문이 너무 짧은 문서 제외 후 균등 샘플링."""
    candidates = [d for d in docs if len(d.body) >= 500]
    random.seed(42)
    if len(candidates) <= n:
        return candidates
    return random.sample(candidates, n)


def generate(
    target_n: int = 50,
    model: str = CLAUDE_MODEL,
) -> list[GoldenQuestion]:
    if not ANTHROPIC_API_KEY:
        raise RuntimeError("ANTHROPIC_API_KEY 가 .env에 없습니다.")

    docs = load_raw(RAW_DIR / "fss_press_releases.jsonl")
    logger.info("loaded %d documents", len(docs))
    sampled = _sample_docs(docs, target_n)
    logger.info("sampled %d docs for question generation", len(sampled))

    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
    out: list[GoldenQuestion] = []

    for i, doc in enumerate(sampled, 1):
        qtype_name, qtype_desc = QUESTION_TYPES[i % len(QUESTION_TYPES)]
        prompt = PROMPT.format(
            qtype_name=qtype_name,
            qtype_desc=qtype_desc,
            title=doc.title,
            category=doc.category or "",
            published_at=doc.published_at.isoformat() if doc.published_at else "",
            body=doc.body[:4000],  # 토큰 절약
        )
        try:
            resp = client.messages.create(
                model=model,
                max_tokens=1024,
                messages=[{"role": "user", "content": prompt}],
            )
            raw = "".join(b.text for b in resp.content if hasattr(b, "text"))
            parsed = _parse_response(raw)
            if not parsed:
                continue
            gq = GoldenQuestion(
                qid=f"q{i:03d}",
                question=parsed.get("question", ""),
                expected_doc_ids=[doc.doc_id],
                expected_keywords=parsed.get("expected_keywords", []),
                reference_answer=parsed.get("reference_answer", ""),
                category=parsed.get("category", ""),
                difficulty=parsed.get("difficulty", "medium"),
                notes="",
            )
            if gq.question and gq.reference_answer:
                out.append(gq)
                logger.info("[%d/%d] %s | %s", i, len(sampled), gq.difficulty, gq.question[:60])
        except Exception as e:
            logger.warning("generation failed for doc %s: %s", doc.doc_id, e)

    save(out)
    logger.info("saved %d golden questions to %s", len(out), GOLDEN_PATH)
    return out


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=50)
    args = parser.parse_args()
    generate(target_n=args.n)
