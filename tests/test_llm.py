"""가짜 HTTP 응답으로 Claude 호출 코드를 검증한다. 실제 네트워크 호출은 없다."""
import json

import anthropic
import httpx2
import pytest

from rag import config
from rag.llm import ClaudeLLM, LLMError

FAKE_KEY = "sk-ant-test-0000"
INPUTS = {"question": "BM25?", "docs": "[1] BM25"}


def make_llm(responses: list[httpx2.Response]):
    requests = []

    def handler(request):
        requests.append(request)
        return responses[min(len(requests), len(responses)) - 1]

    http = anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handler))
    return ClaudeLLM(client=anthropic.Anthropic(api_key=FAKE_KEY, http_client=http, max_retries=2)), requests


def message(text: str, stop_reason: str = "end_turn") -> httpx2.Response:
    return httpx2.Response(200, json={
        "id": "msg_1", "type": "message", "role": "assistant", "model": config.CHAT_MODEL,
        "content": [{"type": "thinking", "thinking": "", "signature": "x"}, {"type": "text", "text": text}],
        "stop_reason": stop_reason, "stop_sequence": None,
        "usage": {"input_tokens": 1000, "output_tokens": 200},
    })


def rate_limited() -> httpx2.Response:
    return httpx2.Response(429, headers={"retry-after-ms": "1"},
                           json={"type": "error", "error": {"type": "rate_limit_error", "message": "slow down"}})


def test_request_shape_usage_and_cache():
    llm, requests = make_llm([message('{"relevant": [1]}')])
    log = []
    assert llm.call("grader", INPUTS, log).relevant == [1]
    body = json.loads(requests[0].content)
    assert body["model"] == config.CHAT_MODEL
    assert body["output_config"]["effort"] == "low"
    assert body["output_config"]["format"]["type"] == "json_schema"
    assert "temperature" not in body
    assert log[0]["cost_usd"] == pytest.approx(0.0002)  # 1000 x $0.10/M + 200 x $0.50/M

    assert llm.call("grader", INPUTS, log).relevant == [1]
    assert len(requests) == 1 and log[1]["cached"]


def test_retries_on_429():
    llm, requests = make_llm([rate_limited(), message('{"relevant": []}')])
    assert llm.call("grader", INPUTS, []).relevant == []
    assert len(requests) == 2


def test_errors_become_llm_error_without_key():
    llm, _ = make_llm([rate_limited()])
    with pytest.raises(LLMError, match="429") as e:
        llm.call("grader", INPUTS, [])
    assert FAKE_KEY not in str(e.value)


def test_refusal_is_not_cached_but_is_counted():
    llm, requests = make_llm([message("", "refusal")])
    log = []
    for _ in range(2):
        with pytest.raises(LLMError):
            llm.call("grader", INPUTS, log)
    assert len(requests) == 2 and len(log) == 2


def test_missing_key_is_reported():
    with pytest.raises(LLMError, match="ANTHROPIC_API_KEY"):
        ClaudeLLM()
