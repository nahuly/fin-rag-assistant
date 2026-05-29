FROM python:3.12-slim

# 시스템 의존성 (pymupdf, kiwipiepy 빌드용 — slim 이미지에 빌드 도구 없음)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    && rm -rf /var/lib/apt/lists/*

# HF Spaces 컨벤션: 비루트 user (UID 1000)
RUN useradd -m -u 1000 user
USER user
ENV PATH="/home/user/.local/bin:$PATH" \
    HF_HOME=/home/user/.cache/huggingface \
    PYTHONUNBUFFERED=1

WORKDIR /home/user/app

# 의존성 먼저 설치 (Docker 레이어 캐싱 최적화)
COPY --chown=user:user requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

# 앱 코드 + 데이터 + 인덱스
COPY --chown=user:user . .

# HF Spaces 기본 포트 7860 — Streamlit을 여기에 바인딩
EXPOSE 7860

CMD ["streamlit", "run", "src/app.py", \
     "--server.port=7860", \
     "--server.address=0.0.0.0", \
     "--server.headless=true", \
     "--server.enableXsrfProtection=false"]
