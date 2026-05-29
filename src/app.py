"""Streamlit 챗봇 UI.

실행: uv run streamlit run src/app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

# streamlit이 src/app.py를 직접 실행할 때 프로젝트 루트를 path에 추가
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

from src.config import TOP_K_FINAL
from src.generation.answerer import (
    _build_context,
    _extract_citations,
    _filter_invalid_citations,
    stream,
)
from src.indexing.ensure_index import ensure_index, is_index_ready
from src.retrieval.hybrid import hybrid_search
from src.retrieval.rerank import rerank


@st.cache_resource(show_spinner="🔧 인덱스 확인 중...")
def _ensure_ready() -> bool:
    ensure_index()
    return True


_ensure_ready()

st.set_page_config(
    page_title="금감원 정책 도우미",
    page_icon="💬",
    layout="centered",
)


def init_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []


def render_citations(citations) -> None:  # type: ignore[no-untyped-def]
    if not citations:
        return
    with st.expander(f"📎 출처 {len(citations)}건", expanded=False):
        for i, c in enumerate(citations, 1):
            st.markdown(
                f"**[{i}] {c.title}**\n\n"
                f"> {c.snippet}\n\n"
                f"🔗 [원문 보기]({c.source_url})"
            )
            st.divider()


def main() -> None:
    init_state()

    st.title("💬 금감원 정책 도우미")
    st.caption(
        "금융감독원 보도자료를 근거로 답변하는 RAG 챗봇입니다. "
        "출처가 없는 답변은 하지 않습니다."
    )

    with st.sidebar:
        st.header("⚙️ 설정")
        use_rerank = st.checkbox("LLM Rerank 사용", value=True)
        top_k = st.slider("최종 컨텍스트 청크 수", 3, 10, TOP_K_FINAL)
        initial_k = st.slider("Hybrid 검색 후보 수", 5, 30, 15)
        st.divider()
        st.markdown(
            "**검색 방식**\n"
            "- Dense: BGE-M3\n"
            "- Sparse: BM25 + kiwipiepy\n"
            "- Fusion: RRF\n"
            "- Rerank: Claude 4.5\n"
        )
        if st.button("🗑️ 대화 초기화"):
            st.session_state.messages = []
            st.rerun()

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("citations"):
                render_citations(msg["citations"])

    question = st.chat_input("금융 정책·제도에 대해 무엇이든 물어보세요")
    if not question:
        return

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.status("🔍 관련 보도자료 검색 중...", expanded=False) as status:
            candidates = hybrid_search(question, top_k=initial_k)
            status.update(label=f"📑 후보 {len(candidates)}개 발견. 재순위 중...")
            final = (
                rerank(question, candidates, top_n=top_k)
                if use_rerank and candidates
                else candidates[:top_k]
            )
            status.update(label=f"✅ 컨텍스트 {len(final)}개 확정", state="complete")

        placeholder = st.empty()
        full_text = ""
        try:
            for chunk in stream(question, final):
                full_text += chunk
                placeholder.markdown(full_text + "▌")
            placeholder.markdown(full_text)
        except Exception as e:
            full_text = f"오류 발생: {e}"
            placeholder.error(full_text)

        _, label_map = _build_context(final)
        full_text, invalid_n = _filter_invalid_citations(full_text, label_map)
        if invalid_n:
            placeholder.markdown(full_text)
        citations = _extract_citations(full_text, label_map)
        render_citations(citations)

    st.session_state.messages.append(
        {"role": "assistant", "content": full_text, "citations": citations}
    )


if __name__ == "__main__":
    main()
