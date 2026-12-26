import json
import sys

import pytest

from rag import config, evaluate
from rag.retrieval import load_chunks
from rag.tracing import load_runs, render, summarize


def test_golden_set_is_consistent():
    items = evaluate.load_golden()
    sources = {c.source for c in load_chunks()}
    assert 15 <= len(items) <= 25 and len({i["id"] for i in items}) == len(items)
    assert {i["type"] for i in items} == {"direct", "ambiguous", "multiturn", "unanswerable"}
    assert all(set(i["gold"]) <= sources for i in items)
    assert all(bool(i["gold"]) == (i["type"] != "unanswerable") for i in items)


def test_limit_keeps_all_types():
    assert len({i["type"] for i in evaluate.load_golden(4)}) == 4


def test_metric_formulas():
    assert evaluate.retrieval_scores(["a", "b"], ["b"]) == {"hit@1": 0.0, "hit@4": 1.0, "mrr": 0.5}
    assert evaluate.retrieval_scores(["a"], ["b"])["mrr"] == 0.0
    assert evaluate.keyword_score("상태와 Node", [["state", "상태"], ["node"], ["edge"]]) == pytest.approx(2 / 3)
    assert evaluate.citation_valid("그렇다 [1, 2].", 2) == 1.0
    assert evaluate.citation_valid("그렇다 [3].", 2) == evaluate.citation_valid("그렇다.", 2) == 0.0
    assert evaluate.verdict("p50_ms", 100, 200) == "악화"
    assert evaluate.verdict("mrr", 0.5, 0.6) == "개선"


def test_mock_comparison_writes_marked_report(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["evaluate", "--mock", "--limit", "8", "--out", str(tmp_path / "out")])
    evaluate.main()
    [md] = (tmp_path / "out").glob("MOCK_*.md")
    text = md.read_text(encoding="utf-8")
    assert "MOCK 결과입니다" in text and "baseline" in text and "개선되지 않은 지표" in text
    report = json.loads(md.with_suffix(".json").read_text(encoding="utf-8"))
    assert report["meta"]["mock"] and len(report["rows"]["improved"]) == 8


def test_live_eval_stops_before_running_when_over_budget(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["evaluate", "--max-cost", "0.0001"])
    with pytest.raises(SystemExit, match="예상 비용"):
        evaluate.main()


def test_trace_is_readable_and_masks_secrets(app, monkeypatch):
    monkeypatch.setattr(config, "API_KEY", "my-private-value")
    app.run("BM25가 뭐야? 내 키는 sk-ant-abc123 그리고 my-private-value")
    raw = config.TRACE_FILE.read_text(encoding="utf-8")
    assert "sk-ant-abc123" not in raw and "my-private-value" not in raw and "[REDACTED]" in raw
    [events] = load_runs(config.TRACE_FILE).values()
    assert "retriever" in render(events) and "경로: router" in render(events)
    assert len(summarize("가" * 1000)) < 400
