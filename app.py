"""Streamlit UI.  uv run streamlit run app.py"""
import os

import streamlit as st

from rag import config
from rag.graph import SEARCH_MODE, RagApp
from rag.llm import LLMError

st.set_page_config(page_title="멀티 에이전트 RAG")
st.title("멀티 에이전트 RAG 챗봇")

no_key = not config.API_KEY
with st.sidebar:
    mock = st.toggle("MOCK 모드", value=no_key or os.getenv("RAG_MOCK") == "1", disabled=no_key,
                     help="API 키 없이 가짜 LLM으로 동작을 확인합니다.")
    pipeline = st.selectbox("파이프라인", list(SEARCH_MODE), index=list(SEARCH_MODE).index("improved"))
    if st.button("대화 지우기"):
        st.session_state.turns = []
if mock:
    st.warning("MOCK 모드입니다. 답변 품질은 의미가 없습니다.")


@st.cache_resource(show_spinner="검색 인덱스 준비 중")
def get_app(use_mock: bool) -> RagApp:
    return RagApp(use_mock)


def show(result: dict) -> None:
    st.markdown(result["answer"])
    for number, doc in result["sources"]:
        with st.expander(f"[{number}] {doc.source}"):
            st.text(doc.text)
    st.caption("실행 경로: " + " → ".join(result["path"]))
    st.caption(f"{result['latency_ms']:.0f} ms · 토큰 {result['tokens_in']}/{result['tokens_out']} · "
               f"추정 ${result['cost_usd']:.6f} · run_id {result['run_id']}")


turns = st.session_state.setdefault("turns", [])
for question, result in turns:
    st.chat_message("user").write(question)
    with st.chat_message("assistant"):
        show(result)

if question := st.chat_input("학습 노트에 대해 질문하세요"):
    st.chat_message("user").write(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("에이전트 실행 중"):
                result = get_app(mock).run(question, [(q, r["answer"]) for q, r in turns], pipeline)
        except LLMError as e:
            st.error(str(e))
        else:
            show(result)
            turns.append((question, result))
