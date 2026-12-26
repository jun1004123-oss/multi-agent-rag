"""CLI 챗.  uv run python -m rag.chat [--mock] [-q "질문"] [--pipeline baseline|hybrid|improved]"""
import argparse

from rag import config
from rag.graph import SEARCH_MODE, RagApp
from rag.llm import LLMError


def show(result: dict) -> None:
    print(f"\n{result['answer']}\n")
    for number, doc in result["sources"]:
        print(f"  [{number}] {doc.source}")
    print(f"  경로: {' -> '.join(result['path'])}")
    print(f"  {result['latency_ms']:.0f} ms | 토큰 {result['tokens_in']}/{result['tokens_out']} | "
          f"${result['cost_usd']:.6f} | run_id {result['run_id']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="멀티 에이전트 RAG 챗봇")
    parser.add_argument("-q", "--question", help="질문 1건만 답하고 종료")
    parser.add_argument("--mock", action="store_true", help="API 키 없이 가짜 LLM으로 실행")
    parser.add_argument("--pipeline", choices=SEARCH_MODE, default="improved")
    parser.add_argument("--no-cache", action="store_true", help="LLM 응답 캐시 끄기")
    args = parser.parse_args()

    mock = args.mock or not config.API_KEY
    if mock:
        print("[MOCK] 가짜 LLM으로 실행합니다. 답변 품질은 의미가 없습니다.")
    app = RagApp(mock, use_cache=not args.no_cache)

    if args.question:
        try:
            show(app.run(args.question, pipeline=args.pipeline))
        except LLMError as e:
            raise SystemExit(f"오류: {e}")
        return

    print("질문을 입력하세요. (종료: exit)")
    history: list[tuple[str, str]] = []
    while True:
        try:
            question = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question in ("exit", "quit"):
            break
        if not question:
            continue
        try:
            result = app.run(question, history, args.pipeline)
        except LLMError as e:
            print(f"오류: {e}")
            continue
        show(result)
        history.append((question, result["answer"]))


if __name__ == "__main__":
    main()
