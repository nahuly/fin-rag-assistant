---
title: 금감원 정책 RAG 도우미
emoji: 💬
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: 금융감독원 보도자료 기반 RAG 챗봇 — 출처 인용 + 한국어 Hybrid 검색
---

# 금감원 정책 RAG 도우미 (fin-rag-assistant)

> 금융감독원 보도자료를 근거로 시민/공무원의 금융 질문에 답하는 RAG 챗봇.
> 출처 없는 답변은 하지 않는다.

5년차 데이터 분석가의 금융공기업 이직 포트폴리오 프로젝트입니다.

## 🎯 핵심 가치

| 가치 | 구현 |
|---|---|
| **신뢰성** | 답변 모든 문장에 `[출처N]` 마커 강제, 환각 출처는 후처리 필터 |
| **투명성** | 답변마다 어떤 보도자료를 참고했는지 URL/제목 표시 |
| **시민 편익** | 어려운 정책·제도를 자연어로 묻고 답변 |

## 🏗️ 아키텍처

```
[금감원 보도자료 100건]
        │
        ▼
[수집] HTML 파싱 + PDF 본문 추출
        │
        ▼
[인덱싱]
  ├─ Dense: BGE-M3 → ChromaDB (1208 청크)
  └─ Sparse: kiwipiepy 형태소 + BM25
        │
        ▼
[검색] Hybrid (Reciprocal Rank Fusion)
        │
        ▼
[생성] Claude 4.6 + 출처 강제 인용 + 환각 필터
        │
        ▼
[UI] Streamlit (스트리밍, 출처 카드)
```

## 📊 실험 결과 (50개 골든셋)

### 검색 전략 비교

| 전략 | Recall@1 | MRR | 시간 |
|---|---|---|---|
| Dense only (BGE-M3) | 0.80 | 0.890 | 12s |
| BM25 only | 0.84 | 0.897 | 0.7s |
| **Hybrid (RRF)** ⭐ | **0.96** | **0.97** | 1.5s |
| Hybrid + LLM Rerank | 0.96 | 0.97 | 197s |

**의사결정**: Hybrid 채택. Rerank는 같은 성능에 시간 130배라 production 제외.

### 답변 품질 개선 (v1 → v2)

LLM-as-judge 평가(20개 샘플) 후 발견된 문제를 3가지 개선으로 해결:

| 메트릭 | v1 | v2 | Δ |
|---|---|---|---|
| Faithfulness | 4.10 | 4.20 | ↑ +0.10 |
| Relevance | 4.50 | 4.50 | = |
| **Completeness** | 3.70 | **4.05** | **↑ +0.35** |
| 출처 환각 발생 | 4건 | 0건 | -4 |

**개선 액션**:
1. 시스템 프롬프트에 "범위 내 출처번호만" 강제 + 구체 수치 명시 강제
2. `_filter_invalid_citations` 후처리 (존재하지 않는 `[출처N]` 자동 제거)
3. TOP_K_FINAL: 6 → 10

## 🛠️ 기술 스택

- **LLM**: Claude (Anthropic) — Haiku/Sonnet/Opus 용도별 분리
- **임베딩**: `BAAI/bge-m3` (다국어, 한국어 강함)
- **벡터 DB**: ChromaDB (Persistent)
- **희소 검색**: rank-bm25 + kiwipiepy (한국어 형태소)
- **UI**: Streamlit (스트리밍)
- **패키지 매니저**: uv

## 📁 디렉토리

```
src/
├── ingestion/    # 금감원 보도자료 크롤러 (HTML + PDF 추출)
├── indexing/     # 청킹·임베딩·BM25 인덱스 빌드
├── retrieval/    # Hybrid 검색 + Rerank
├── generation/   # Claude 답변 생성 + 인용 필터
├── evaluation/   # 골든셋·메트릭·LLM-as-judge
└── app.py        # Streamlit UI
data/
├── raw/          # 수집된 보도자료 JSONL (100건)
└── golden/       # 평가용 골든셋 (50건)
eval_results/     # 실험 결과 스냅샷
```

## 🚀 로컬 실행

```bash
git clone https://github.com/nahuly/fin-rag-assistant.git
cd fin-rag-assistant

uv sync                         # 의존성 설치
cp .env.example .env            # .env 만들고 ANTHROPIC_API_KEY 입력

uv run streamlit run src/app.py # 챗봇 실행
```

데이터를 처음부터 다시 수집하려면:

```bash
uv run python -m src.ingestion.fss_press_release --pages 10
uv run python -m src.indexing.build_index
```

평가 실행:

```bash
uv run python -m src.evaluation.run_eval --mode retrieval
uv run python -m src.evaluation.run_eval --mode answers --answer-sample 20
```

## 🔒 보안 / 윤리

- `.env`는 git ignore. API 키는 절대 커밋하지 않음
- 크롤러는 1.5초 간격 rate limit + 명시적 User-Agent
- 데이터는 공개된 금감원 보도자료만 사용 (출처 명시)

## 📝 라이선스

MIT. 데이터 출처: 금융감독원 (https://www.fss.or.kr)
