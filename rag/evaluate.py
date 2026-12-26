"""골든셋 자동 평가와 파이프라인 비교.

uv run python -m rag.evaluate --mock            # 키 없이 배관 검증 (MOCK 리포트)
uv run python -m rag.evaluate                   # Claude로 baseline vs improved 실측
uv run python -m rag.evaluate --retrieval-only  # LLM 없이 실제 임베딩으로 검색 방식만 비교
"""
import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from rag import config
from rag.graph import SEARCH_MODE, RagApp, cited_numbers, format_docs
from rag.llm import LLMError
from rag.prompts import PROMPT_VERSION
from rag.retrieval import LocalEmbedder, Retriever

GOLDEN = config.ROOT / "eval" / "golden.jsonl"

# 이름: (표시 이름, 클수록 좋은가, 형식)
METRICS = {
    "hit@1": ("검색 hit@1", True, ".2f"),
    "hit@4": ("검색 hit@4", True, ".2f"),
    "mrr": ("검색 MRR@4", True, ".2f"),
    "correctness": ("정확성 (LLM 심판, 0~1)", True, ".2f"),
    "faithfulness": ("충실성 (LLM 심판, 0~1, 답한 문항만)", True, ".2f"),
    "keyword": ("키워드 포함률 (규칙)", True, ".2f"),
    "citation": ("인용 유효율 (규칙, 답한 문항만)", True, ".2f"),
    "refusal": ("거절 정확도 (답 없는 문항)", True, ".2f"),
    "over_refusal": ("과잉 거절률 (답 있는 문항)", False, ".2f"),
    "p50_ms": ("지연 p50 (ms)", False, ".0f"),
    "p95_ms": ("지연 p95 (ms)", False, ".0f"),
    "tokens": ("문항당 평균 토큰", False, ".0f"),
    "cost_usd": ("문항당 추정 비용 (USD)", False, ".6f"),
    "errors": ("오류 문항 수", False, ".0f"),
}


def load_golden(limit: int | None = None) -> list[dict]:
    items = [json.loads(line) for line in GOLDEN.read_text(encoding="utf-8").splitlines()]
    if limit is None or limit >= len(items):
        return items
    # 앞에서만 자르면 한 유형만 남으므로 유형을 번갈아 뽑는다
    by_type: dict[str, list[dict]] = {}
    for item in items:
        by_type.setdefault(item["type"], []).append(item)
    groups, picked = list(by_type.values()), []
    while len(picked) < limit:
        for group in groups:
            if group and len(picked) < limit:
                picked.append(group.pop(0))
    return picked


# ---- 문항 단위 채점 ----
def retrieval_scores(sources: list[str], gold: list[str]) -> dict:
    rank = next((i for i, s in enumerate(sources[:4], 1) if s in gold), None)
    return {"hit@1": float(rank == 1), "hit@4": float(rank is not None), "mrr": 1 / rank if rank else 0.0}


def keyword_score(answer: str, keywords: list[list[str]]) -> float:
    """keywords의 각 묶음에서 하나라도 답변에 있으면 그 묶음은 통과."""
    text = answer.lower()
    return sum(any(word in text for word in group) for group in keywords) / len(keywords)


def citation_valid(answer: str, n_docs: int) -> float:
    numbers = cited_numbers(answer)
    return float(bool(numbers) and min(numbers) >= 1 and max(numbers) <= n_docs)


def score_item(app: RagApp, item: dict, pipeline: str, judge_log: list[dict]) -> dict:
    row = {"id": item["id"], "type": item["type"], "question": item["question"]}
    answerable = bool(item["gold"])
    try:
        out = app.run(item["question"], [tuple(turn) for turn in item.get("history", [])], pipeline)
        row |= {k: out[k] for k in ("run_id", "answer", "refused", "path", "latency_ms", "cost_usd", "billed_usd")}
        row["tokens"] = out["tokens_in"] + out["tokens_out"]
        row["retrieved"] = [c.source for c in out["retrieved"]]
        if not answerable:
            return row | {"refusal": float(out["refused"])}
        row |= retrieval_scores(row["retrieved"], item["gold"])
        row["over_refusal"] = float(out["refused"])
        if out["refused"]:
            return row | {"correctness": 0.0, "keyword": 0.0}
        row["keyword"] = keyword_score(out["answer"], item["keywords"])
        row["citation"] = citation_valid(out["answer"], len(out["docs"]))
        judged = app.llm.call("judge", {
            "question": item["question"], "reference": item["reference"],
            "docs": format_docs(out["docs"]), "answer": out["answer"],
        }, judge_log)
        return row | {"correctness": judged.correctness / 2, "faithfulness": judged.faithfulness / 2,
                      "judge_reason": judged.reason}
    except LLMError as e:
        # 실패도 결과다. 품질 점수는 0으로 두고 오류 수를 따로 센다
        failed = {"correctness": 0.0, "keyword": 0.0} if answerable else {"refusal": 0.0}
        return failed | row | {"error": str(e)}


def aggregate(rows: list[dict]) -> dict:
    def mean(key):
        values = [r[key] for r in rows if key in r]
        return round(float(np.mean(values)), 6) if values else None

    latencies = [r["latency_ms"] for r in rows if "latency_ms" in r]
    result = {key: mean(key) for key in METRICS if key not in ("p50_ms", "p95_ms", "errors")}
    result["p50_ms"] = round(float(np.percentile(latencies, 50)), 1) if latencies else None
    result["p95_ms"] = round(float(np.percentile(latencies, 95)), 1) if latencies else None
    result["errors"] = sum("error" in r for r in rows)
    return result


# ---- 비용 상한 ----
def worst_case_cost(n_items: int, pipelines: list[str]) -> float:
    """문항당 최대 호출 수 x 넉넉한 토큰(입력 2,500 / 출력 800)으로 잡은 상한 추정."""
    calls = sum(9 if p == "improved" else 1 for p in pipelines) * n_items
    chat = config.cost_usd(config.CHAT_MODEL, 2500, 800) * calls
    return chat + config.cost_usd(config.JUDGE_MODEL, 2500, 800) * n_items * len(pipelines)


# ---- 리포트 ----
def fmt(value, spec: str) -> str:
    return "-" if value is None else format(value, spec)


def verdict(key: str, before, after) -> str:
    if before is None or after is None:
        return "-"
    if abs(after - before) < 1e-9:
        return "동일"
    return "개선" if (after > before) == METRICS[key][1] else "악화"


def markdown(report: dict) -> str:
    meta, names = report["meta"], list(report["summary"])
    base, last = names[0], names[-1]
    compare = len(names) > 1
    lines = [f"# 평가 리포트: {' vs '.join(names)}", ""]
    if meta["mock"]:
        lines += ["> **MOCK 결과입니다.** 가짜 LLM과 가짜 임베딩으로 배관만 검증했습니다. "
                  "아래 숫자는 실제 성능이 아니므로 인용하지 마세요.", ""]
    if meta.get("stopped"):
        lines += [f"> **중단됨:** {meta['stopped']}", ""]
    lines += [f"- 실행 시각: {meta['time']}", f"- 모드: {meta['mode']}"]
    if "chat_model" in meta:
        lines += [f"- 모델: {meta['chat_model']} / 심판: {meta['judge_model']} / effort: {meta['effort']}"
                  f" / 프롬프트 {meta['prompt_version']}"]
    lines += [f"- 임베딩: {meta['embedding']}", f"- 문항 수: {meta['n_items']}"]
    if "billed_usd" in meta:
        lines += [f"- 이번 실행 토큰(심판 포함, 캐시 제외): 입력 {meta['billed_tokens_in']:,} / "
                  f"출력 {meta['billed_tokens_out']:,}",
                  f"- 이번 실행 실청구 추정액(심판 포함, 캐시 제외): ${meta['billed_usd']:.4f}"]
    lines += ["", "## 지표 비교", ""]
    header = ["지표", *names] + (["차이", "판정"] if compare else [])
    lines += ["| " + " | ".join(header) + " |", "|---" * len(header) + "|"]
    worse = []
    for key, (label, _, spec) in METRICS.items():
        values = [report["summary"][n].get(key) for n in names]
        if all(v is None for v in values):
            continue
        cells = [label, *(fmt(v, spec) for v in values)]
        if compare:
            before, after = values[0], values[-1]
            both = before is not None and after is not None
            result = verdict(key, before, after)
            cells += [fmt(after - before, "+" + spec) if both else "-", result]
            if result in ("악화", "동일"):
                worse.append(f"{label}: {fmt(before, spec)} -> {fmt(after, spec)} ({result})")
        lines.append("| " + " | ".join(cells) + " |")
    if compare:
        lines += ["", f"## 개선되지 않은 지표 ({base} -> {last})", ""]
        lines += [f"- {w}" for w in worse] or ["- 없음"]

    lines += ["", "## 문항별 결과", "", "| ID | 유형 | 질문 | " + " | ".join(names) + " |",
              "|---" * (3 + len(names)) + "|"]
    for i, item in enumerate(report["rows"][base]):
        cells = [cell(report["rows"][n][i]) if i < len(report["rows"][n]) else "-" for n in names]
        lines.append(f"| {item['id']} | {item['type']} | {item['question']} | " + " | ".join(cells) + " |")
    lines += ["", "표본이 적으므로 작은 차이는 잡음일 수 있고, p95는 가장 느린 한두 문항이 정합니다."]
    return "\n".join(lines) + "\n"


def cell(row: dict) -> str:
    if "error" in row:
        return "오류"
    if "refusal" in row:
        return "거절 (정답)" if row["refusal"] else "답변함 (오답)"
    parts = [f"MRR {row['mrr']:.2f}"]
    if row.get("over_refusal"):
        parts.append("거절 (오답)")
    elif "correctness" in row:
        parts.append(f"정확 {row['correctness']:.1f}, 충실 {row['faithfulness']:.1f}")
    return ", ".join(parts)


def save(report: dict, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = out_dir / f"{report['meta']['mode']}_{stamp}.md"
    path.write_text(markdown(report), encoding="utf-8")
    path.with_suffix(".json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


# ---- 실행 ----
def run_retrieval_only(items: list[dict]) -> dict:
    """원문 질문으로 한 번만 검색해 검색 방식 자체를 비교한다."""
    retriever, summary, rows = Retriever(LocalEmbedder()), {}, {}
    items = [i for i in items if i["gold"]]
    for mode in ("dense", "bm25", "hybrid"):
        rows[mode] = []
        for item in items:
            sources = [c.source for c in retriever.search(item["question"], mode)]
            rows[mode].append({"id": item["id"], "type": item["type"], "question": item["question"],
                               "retrieved": sources, **retrieval_scores(sources, item["gold"])})
        summary[mode] = aggregate(rows[mode])
        for unused in ("p50_ms", "p95_ms", "errors"):
            summary[mode].pop(unused)
    meta = {"mode": "RETRIEVAL", "mock": False, "time": now(), "embedding": retriever.embedder.name,
            "n_items": len(items)}
    return {"meta": meta, "summary": summary, "rows": rows}


def run_eval(app: RagApp, items: list[dict], pipelines: list[str], max_cost: float) -> dict:
    rows, judge_log, stopped = {p: [] for p in pipelines}, [], None
    run_cost, mock = 0.0, app.llm.name == "MOCK"
    first_line = count_lines(config.TRACE_FILE)
    for pipeline in pipelines:
        for n, item in enumerate(items, 1):
            spent = run_cost + sum(c["cost_usd"] for c in judge_log if not c["cached"])
            if spent > max_cost:
                stopped = f"누적 비용 ${spent:.4f}가 상한 ${max_cost:.2f}를 넘었습니다."
                break
            row = score_item(app, item, pipeline, judge_log)
            run_cost += row.get("billed_usd", 0.0)
            rows[pipeline].append(row)
            print(f"[{pipeline}] {n}/{len(items)} {item['id']}: {cell(row)}")
    # 청구량은 오류로 끝난 실행까지 포함되도록 이번에 쓰인 트레이스에서 직접 센다
    billed = [c for c in traced_calls(first_line) + judge_log if not c["cached"]]
    meta = {
        "mode": "MOCK" if mock else "LIVE", "mock": mock, "time": now(), "stopped": stopped,
        "chat_model": "mock" if mock else config.CHAT_MODEL, "judge_model": "mock" if mock else config.JUDGE_MODEL,
        "effort": "-" if mock else config.EFFORT, "prompt_version": PROMPT_VERSION,
        "embedding": app.retriever.embedder.name, "n_items": len(items),
        "billed_tokens_in": sum(c["tokens_in"] for c in billed),
        "billed_tokens_out": sum(c["tokens_out"] for c in billed),
        "billed_usd": round(sum(c["cost_usd"] for c in billed), 6),
    }
    return {"meta": meta, "summary": {p: aggregate(r) for p, r in rows.items()}, "rows": rows}


def count_lines(path: Path) -> int:
    return len(path.read_text(encoding="utf-8").splitlines()) if path.exists() else 0


def traced_calls(first_line: int) -> list[dict]:
    events = map(json.loads, config.TRACE_FILE.read_text(encoding="utf-8").splitlines()[first_line:])
    return [c for e in events if e["type"] == "node" for c in e["llm_calls"]]


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def main() -> None:
    parser = argparse.ArgumentParser(description="골든셋 평가 (기본: baseline vs improved)")
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--retrieval-only", action="store_true", help="LLM 없이 검색 방식만 비교")
    parser.add_argument("--limit", type=int, help="평가할 문항 수 (유형별로 고르게 뽑음)")
    parser.add_argument("--pipelines", default="baseline,improved", help=f"쉼표로 구분: {','.join(SEARCH_MODE)}")
    parser.add_argument("--max-cost", type=float, default=1.0, help="예상·누적 비용 상한 (USD)")
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--out", type=Path, default=config.REPORT_DIR)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit은 1 이상이어야 합니다.")
    pipelines = args.pipelines.split(",")
    if unknown := set(pipelines) - set(SEARCH_MODE):
        parser.error(f"알 수 없는 파이프라인: {', '.join(sorted(unknown))}")
    items = load_golden(args.limit)

    if args.retrieval_only:
        report = run_retrieval_only(items)
    else:
        if not args.mock:
            estimate = worst_case_cost(len(items), pipelines)
            print(f"최대 예상 비용: ${estimate:.4f} (상한 ${args.max_cost:.2f})")
            if estimate > args.max_cost:
                raise SystemExit("예상 비용이 상한을 넘어 실행하지 않았습니다. --limit이나 --max-cost를 조정하세요.")
        try:
            app = RagApp(args.mock, use_cache=not args.no_cache)
        except LLMError as e:
            raise SystemExit(f"오류: {e}")
        report = run_eval(app, items, pipelines, args.max_cost)
    path = save(report, args.out)
    print("\n" + markdown(report).split("\n## 문항별 결과")[0])
    print(f"저장: {path} (+ .json)")


if __name__ == "__main__":
    main()
