"""LangGraph 파이프라인.

baseline / hybrid : retriever -> generator                       (단순 RAG, 검색 방식만 다름)
improved          : router -> retriever -> grader -> (rewriter -> retriever) -> generator -> verifier
"""
import operator
import re
import time
from dataclasses import dataclass
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime

from rag import config
from rag.llm import ClaudeLLM, MockLLM
from rag.prompts import PROMPT_VERSION
from rag.retrieval import Chunk, HashEmbedder, LocalEmbedder, Retriever
from rag.tracing import Tracer

REFUSAL = "학습 노트에서 근거를 찾지 못해 답할 수 없습니다."
SEARCH_MODE = {"baseline": "dense", "hybrid": "hybrid", "improved": "hybrid"}


class State(TypedDict, total=False):
    question: str  # 사용자가 입력한 원문
    history: list[tuple[str, str]]  # (질문, 답변) 목록
    route: str
    standalone: str  # 대화 맥락을 푼 질문
    query: str  # 실제 검색어
    retrieved: list[Chunk]  # 마지막 검색 결과 (검색 지표 계산용)
    docs: list[Chunk]  # 답변 근거로 쓰는 문서
    rewrites: Annotated[int, operator.add]
    generations: Annotated[int, operator.add]
    answer: str
    refused: bool
    feedback: str  # 검증기가 남긴 문제점


@dataclass
class Context:
    """실행마다 달라지는 의존성. State와 분리해 그래프에 주입한다."""

    tracer: Tracer


def format_docs(docs: list[Chunk]) -> str:
    return "\n".join(f"[{i}] {d.text}" for i, d in enumerate(docs, 1))


def format_history(history: list[tuple[str, str]]) -> str:
    return "\n".join(f"사용자: {q}\n챗봇: {a}" for q, a in history[-3:])


def cited_numbers(answer: str) -> list[int]:
    groups = re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", answer)
    return sorted({int(n) for g in groups for n in g.split(",")})


class RagApp:
    def __init__(self, mock: bool, use_cache: bool = True, llm=None):
        self.llm = llm or (MockLLM() if mock else ClaudeLLM(use_cache))
        self.retriever = Retriever(HashEmbedder() if mock else LocalEmbedder())
        self.graphs = {name: self._build(name) for name in SEARCH_MODE}

    # ---- 에이전트 노드: (state, ask) -> 상태 갱신분 ----
    def router(self, state, ask):
        out = ask("router", question=state["question"], history=format_history(state["history"]))
        return {"route": out.route, "standalone": out.standalone_question, "query": out.standalone_question}

    def smalltalk(self, state, ask):
        out = ask("smalltalk", question=state["question"], history=format_history(state["history"]))
        return {"answer": out.answer}

    def grader(self, state, ask):
        docs = state["retrieved"]
        out = ask("grader", question=state["standalone"], docs=format_docs(docs))
        return {"docs": [d for i, d in enumerate(docs, 1) if i in out.relevant]}

    def rewriter(self, state, ask):
        out = ask("rewriter", question=state["standalone"], query=state["query"])
        return {"query": out.query, "rewrites": 1}

    def generator(self, state, ask):
        out = ask("generator", question=state["standalone"], docs=format_docs(state["docs"]),
                  feedback=state.get("feedback", ""))
        if not out.answerable:
            return {"answer": REFUSAL, "refused": True}
        return {"answer": out.answer, "refused": False, "generations": 1}

    def verifier(self, state, ask):
        numbers = cited_numbers(state["answer"])
        if not numbers or max(numbers) > len(state["docs"]) or min(numbers) < 1:
            return {"feedback": "인용 번호가 없거나 존재하지 않는 문서를 인용했다."}  # 규칙으로 먼저 거른다
        out = ask("verifier", question=state["standalone"], answer=state["answer"], docs=format_docs(state["docs"]))
        return {"feedback": "" if out.grounded else out.issue or "근거가 부족한 주장이 있다."}

    def refuse(self, state, ask):
        return {"answer": REFUSAL, "refused": True}

    # ---- 분기 ----
    @staticmethod
    def after_grader(state) -> str:
        if state["docs"]:
            return "generator"
        return "rewriter" if state["rewrites"] < config.MAX_REWRITES else "refuse"

    @staticmethod
    def after_generator(state) -> str:
        if not state["refused"]:
            return "verifier"
        return "rewriter" if state["rewrites"] < config.MAX_REWRITES else END

    @staticmethod
    def after_verifier(state) -> str:
        if not state["feedback"]:
            return END
        return "generator" if state["generations"] < config.MAX_GENERATIONS else "refuse"

    # ---- 그래프 구성 ----
    def _build(self, pipeline: str):
        mode, simple = SEARCH_MODE[pipeline], pipeline != "improved"

        def retriever(state, ask):
            found = self.retriever.search(state["query"], mode)
            return {"retrieved": found, "docs": found if simple else []}

        graph = StateGraph(State, context_schema=Context)
        graph.add_node("retriever", self._traced("retriever", retriever))
        graph.add_node("generator", self._traced("generator", self.generator))
        if simple:
            graph.add_edge(START, "retriever")
            graph.add_edge("retriever", "generator")
            graph.add_edge("generator", END)
            return graph.compile()

        for name in ("router", "smalltalk", "grader", "rewriter", "verifier", "refuse"):
            graph.add_node(name, self._traced(name, getattr(self, name)))
        graph.add_edge(START, "router")
        graph.add_conditional_edges("router", lambda s: "smalltalk" if s["route"] == "chat" else "retriever",
                                    ["smalltalk", "retriever"])
        graph.add_edge("retriever", "grader")
        graph.add_conditional_edges("grader", self.after_grader, ["generator", "rewriter", "refuse"])
        graph.add_edge("rewriter", "retriever")
        graph.add_conditional_edges("generator", self.after_generator, ["verifier", "rewriter", END])
        graph.add_conditional_edges("verifier", self.after_verifier, ["generator", "refuse", END])
        graph.add_edge("smalltalk", END)
        graph.add_edge("refuse", END)
        return graph.compile()

    def _traced(self, name: str, node):
        """노드를 감싸 입출력, 지연시간, LLM 호출, 오류를 트레이스에 남긴다."""

        def run(state: State, runtime: Runtime[Context]) -> dict:
            calls: list[dict] = []
            output, error, start = {}, None, time.perf_counter()
            try:
                output = node(state, lambda task, **inputs: self.llm.call(task, inputs, calls))
                return output
            except Exception as e:
                error = f"{type(e).__name__}: {e}"
                raise
            finally:
                keys = ("question", "query", "answer") if name == "verifier" else ("question", "query")
                runtime.context.tracer.span(
                    name, {k: state[k] for k in keys if state.get(k)}, brief(output), calls,
                    (time.perf_counter() - start) * 1000, error,
                )

        return run

    def run(self, question: str, history: list[tuple[str, str]] = (), pipeline: str = "improved") -> dict:
        tracer = Tracer(question, pipeline, f"{self.llm.name}/{PROMPT_VERSION}")
        initial = {"question": question, "history": list(history), "standalone": question, "query": question,
                   "rewrites": 0, "generations": 0}
        try:
            state = self.graphs[pipeline].invoke(initial, {"recursion_limit": 20}, context=Context(tracer))
        except Exception as e:
            tracer.finish({}, error=f"{type(e).__name__}: {e}")
            raise
        refused = state.get("refused", False)
        docs = [] if refused else state.get("docs", [])
        cited = set(cited_numbers(state["answer"]))
        result = {
            "run_id": tracer.run_id,
            "answer": state["answer"],
            "route": state.get("route", "docs"),
            "refused": refused,
            "docs": docs,
            "retrieved": state.get("retrieved", []),
            "sources": [(i, d) for i, d in enumerate(docs, 1) if i in cited],
        }
        summary = tracer.finish({"answer": result["answer"], "refused": refused,
                                 "sources": [d.source for _, d in result["sources"]]})
        return {**result, **summary}


def brief(output: dict) -> dict:
    """트레이스용: 청크는 본문 대신 출처만 남긴다."""
    return {k: [d.source for d in v] if k in ("retrieved", "docs") else v for k, v in output.items()}
