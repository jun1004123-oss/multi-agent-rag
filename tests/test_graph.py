import pytest

from rag.graph import REFUSAL, RagApp
from rag.llm import LLMError, MockLLM
from rag.prompts import Answer, Grade, Verdict


class ScriptedLLM(MockLLM):
    """특정 에이전트의 응답만 고정해 분기를 강제로 태운다."""

    def __init__(self, **fixed):
        self.fixed = fixed

    def call(self, task, inputs, log):
        result = super().call(task, inputs, log)
        fixed = self.fixed.get(task, result)
        if isinstance(fixed, Exception):
            raise fixed
        return fixed


def test_answer_has_citation_and_path(app):
    out = app.run("recursion_limit을 넘으면 어떤 오류가 발생하나요?")
    assert out["path"] == ["router", "retriever", "grader", "generator", "verifier"]
    assert "GraphRecursionError" in out["answer"]
    assert out["sources"][0][1].source == "02_langgraph_persistence.md#무한 루프 방지"


def test_smalltalk_skips_retrieval(app):
    assert app.run("안녕하세요")["path"] == ["router", "smalltalk"]


def test_rewrite_is_limited_then_refuses():
    out = RagApp(True, llm=ScriptedLLM(grader=Grade(relevant=[]))).run("BM25가 뭐야?")
    assert out["path"] == ["router", "retriever", "grader", "rewriter", "retriever", "grader", "refuse"]
    assert out["refused"] and out["answer"] == REFUSAL and out["sources"] == []


def test_unanswerable_generation_uses_remaining_rewrite():
    out = RagApp(True, llm=ScriptedLLM(generator=Answer(answerable=False, answer=""))).run("BM25가 뭐야?")
    assert out["path"][3:] == ["generator", "rewriter", "retriever", "grader", "generator"]
    assert out["refused"]


def test_ungrounded_answer_is_regenerated_once_then_refused():
    out = RagApp(True, llm=ScriptedLLM(verifier=Verdict(grounded=False, issue="근거 없음"))).run("BM25가 뭐야?")
    assert out["path"][-5:] == ["generator", "verifier", "generator", "verifier", "refuse"]
    assert out["refused"]


def test_invalid_citation_is_caught_without_llm_call():
    app = RagApp(True, llm=ScriptedLLM(generator=Answer(answerable=True, answer="BM25는 키워드 검색이다 [9].")))
    assert app.run("BM25가 뭐야?")["refused"]


def test_multiturn_uses_previous_question(app):
    history = [("슈퍼바이저 패턴이 뭐야?", "중앙 에이전트가 조정합니다 [1].")]
    out = app.run("단점은?", history)
    assert "03_multi_agent.md#슈퍼바이저 패턴" in [c.source for c in out["retrieved"]]


def test_baseline_is_plain_rag(app):
    assert app.run("BM25가 뭐야?", pipeline="baseline")["path"] == ["retriever", "generator"]


def test_node_error_is_traced_and_raised():
    from rag import config
    from rag.tracing import load_runs

    with pytest.raises(LLMError):
        RagApp(True, llm=ScriptedLLM(grader=LLMError("실패"))).run("BM25가 뭐야?")
    [events] = load_runs(config.TRACE_FILE).values()
    assert events[-2]["node"] == "grader" and "실패" in events[-2]["error"]
    assert events[-1]["type"] == "run_end" and "실패" in events[-1]["error"]
