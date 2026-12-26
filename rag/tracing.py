"""로컬 JSONL 트레이싱.  보기: uv run python -m rag.tracing [--list | --run RUN_ID] [--file 경로]"""
import argparse
import json
import re
import time
import uuid
from datetime import datetime
from pathlib import Path

from rag import config

SECRET = re.compile(r"sk-ant-[\w-]+|(?i:(?:api[_-]?key|authorization|bearer)\s*[=:]\s*)\S+")
MAX_TEXT = 300


def summarize(value):
    """긴 문자열은 줄이고 키처럼 보이는 값은 가린다."""
    if isinstance(value, dict):
        return {k: summarize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [summarize(v) for v in value]
    if isinstance(value, str):
        if config.API_KEY:
            value = value.replace(config.API_KEY, "[REDACTED]")
        value = SECRET.sub("[REDACTED]", value)
        return value if len(value) <= MAX_TEXT else value[:MAX_TEXT] + "..."
    return value


class Tracer:
    """요청 하나(run)의 노드 실행을 스팬으로 남긴다."""

    def __init__(self, question: str, pipeline: str, llm: str, path: Path | None = None):
        self.run_id = uuid.uuid4().hex[:12]
        self.path = path or config.TRACE_FILE
        self.spans: list[dict] = []
        self.started = time.perf_counter()
        self._write({"type": "run_start", "pipeline": pipeline, "llm": llm, "question": question})

    def _write(self, event: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        record = {"run_id": self.run_id, "ts": datetime.now().astimezone().isoformat(timespec="milliseconds"), **event}
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(summarize(record), ensure_ascii=False) + "\n")

    def span(self, node: str, inputs: dict, output: dict, calls: list[dict], elapsed_ms: float, error: str | None):
        # 캐시된 호출은 실제로는 0초이므로, 원래 걸린 시간을 더해 지연 지표가 왜곡되지 않게 한다
        replayed = sum(c["latency_ms"] for c in calls if c["cached"])
        span = {
            "type": "node", "seq": len(self.spans) + 1, "node": node, "input": inputs, "output": output,
            "latency_ms": round(elapsed_ms + replayed, 1), "error": error, "llm_calls": calls,
            **totals(calls),
        }
        self.spans.append(span)
        self._write(span)

    def finish(self, output: dict, error: str | None = None) -> dict:
        calls = [c for s in self.spans for c in s["llm_calls"]]
        replayed = sum(c["latency_ms"] for c in calls if c["cached"])
        summary = {
            "latency_ms": round((time.perf_counter() - self.started) * 1000 + replayed, 1),
            "path": [s["node"] for s in self.spans],
            **totals(calls),
        }
        self._write({"type": "run_end", "output": output, "error": error, **summary})
        return summary


def totals(calls: list[dict]) -> dict:
    """billed_usd는 캐시를 뺀, 이번에 실제로 청구되는 추정액."""
    return {
        "tokens_in": sum(c["tokens_in"] for c in calls),
        "tokens_out": sum(c["tokens_out"] for c in calls),
        "cost_usd": round(sum(c["cost_usd"] for c in calls), 8),
        "billed_usd": round(sum(c["cost_usd"] for c in calls if not c["cached"]), 8),
    }


def load_runs(path: Path) -> dict[str, list[dict]]:
    runs: dict[str, list[dict]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        event = json.loads(line)
        runs.setdefault(event["run_id"], []).append(event)
    return runs


def render(events: list[dict]) -> str:
    start, end = events[0], events[-1]
    lines = [f"run {start['run_id']}  {start['ts']}  pipeline={start['pipeline']}  llm={start['llm']}",
             f"질문: {start['question']}", ""]
    for e in events:
        if e["type"] != "node":
            continue
        cached = sum(c["cached"] for c in e["llm_calls"])
        note = f"  LLM {len(e['llm_calls'])}회(캐시 {cached})" if e["llm_calls"] else ""
        lines.append(f"{e['seq']:>2}. {e['node']:<10} {e['latency_ms']:>8.1f} ms  "
                     f"토큰 {e['tokens_in']}/{e['tokens_out']}  ${e['cost_usd']:.6f}{note}")
        lines.append(f"      입력: {json.dumps(e['input'], ensure_ascii=False)}")
        lines.append(f"      출력: {json.dumps(e['output'], ensure_ascii=False)}")
        if e["error"]:
            lines.append(f"      오류: {e['error']}")
    if end["type"] == "run_end":
        lines += ["", f"합계: {end['latency_ms']:.1f} ms, 토큰 {end['tokens_in']}/{end['tokens_out']}, "
                      f"${end['cost_usd']:.6f} (실청구 추정 ${end['billed_usd']:.6f})"]
        lines.append(f"경로: {' -> '.join(end['path'])}")
        if end["error"]:
            lines.append(f"오류: {end['error']}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="트레이스 보기 (기본: 가장 최근 실행)")
    parser.add_argument("--file", type=Path, default=config.TRACE_FILE)
    parser.add_argument("--list", action="store_true", help="최근 실행 20건 목록")
    parser.add_argument("--run", help="특정 run_id")
    args = parser.parse_args()
    if not args.file.exists():
        raise SystemExit(f"트레이스가 없습니다: {args.file}")
    runs = load_runs(args.file)
    if args.list:
        for events in list(runs.values())[-20:]:
            end = events[-1]
            status = "중단" if end["type"] != "run_end" else "오류" if end["error"] else "정상"
            print(f"{events[0]['run_id']}  {status}  {events[0]['pipeline']:<8} "
                  f"{end.get('latency_ms', 0):>8.1f} ms  {events[0]['question']}")
        return
    run_id = args.run or list(runs)[-1]
    if run_id not in runs:
        raise SystemExit(f"run_id를 찾을 수 없습니다: {run_id}")
    print(render(runs[run_id]))


if __name__ == "__main__":
    main()
