"""골든셋 데이터 모델 + I/O."""
from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from src.config import DATA_DIR

GOLDEN_PATH = DATA_DIR / "golden" / "golden_set.jsonl"

Difficulty = Literal["easy", "medium", "hard"]


class GoldenQuestion(BaseModel):
    """평가용 질문-정답 쌍."""

    qid: str
    question: str
    expected_doc_ids: list[str] = Field(default_factory=list)
    expected_keywords: list[str] = Field(default_factory=list)
    reference_answer: str = ""
    category: str = ""
    difficulty: Difficulty = "medium"
    notes: str = ""


def save(items: list[GoldenQuestion], path: Path = GOLDEN_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for q in items:
            f.write(q.model_dump_json() + "\n")


def load(path: Path = GOLDEN_PATH) -> list[GoldenQuestion]:
    if not path.exists():
        return []
    out: list[GoldenQuestion] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(GoldenQuestion.model_validate_json(line))
    return out
