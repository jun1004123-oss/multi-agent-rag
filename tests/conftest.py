import os

# 테스트는 셸이나 .env에 키가 있어도 외부 호출을 하지 않는다 (rag.config를 불러오기 전에 비운다)
os.environ["ANTHROPIC_API_KEY"] = ""
os.environ["LANGSMITH_TRACING"] = "false"

import pytest

from rag import config
from rag.graph import RagApp


@pytest.fixture(autouse=True)
def isolated_paths(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "TRACE_FILE", tmp_path / "traces.jsonl")
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "cache")


@pytest.fixture
def app():
    return RagApp(mock=True)
