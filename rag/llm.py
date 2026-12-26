"""LLM 호출 계층: Claude(실제)와 Mock. 둘 다 call(task, inputs, log) 하나만 제공한다."""
import hashlib
import json
import time

import anthropic
from pydantic import BaseModel, ValidationError

from rag import config, mock
from rag.prompts import TASKS


class LLMError(RuntimeError):
    pass


class ClaudeLLM:
    """Claude API 호출 + 디스크 응답 캐시. 429·5xx·네트워크 오류 재시도는 SDK가 지수 백오프로 처리한다."""

    name = "claude"

    def __init__(self, use_cache: bool = True, client: anthropic.Anthropic | None = None):
        if client is None and not config.API_KEY:
            raise LLMError("ANTHROPIC_API_KEY가 없습니다. .env에 넣거나 --mock을 쓰세요.")
        for model in (config.CHAT_MODEL, config.JUDGE_MODEL):
            config.cost_usd(model, 0, 0)  # 단가를 모르는 모델은 시작할 때 알린다
        self.client = client or anthropic.Anthropic(
            api_key=config.API_KEY, max_retries=config.MAX_RETRIES, timeout=60
        )
        self.use_cache = use_cache
        self._last_call = 0.0

    def call(self, task: str, inputs: dict, log: list[dict]) -> BaseModel:
        system, template, schema = TASKS[task]
        prompt = template.format(**inputs)
        model = config.JUDGE_MODEL if task == "judge" else config.CHAT_MODEL
        key_src = json.dumps([model, config.EFFORT, system, prompt, schema.model_json_schema()], ensure_ascii=False)
        path = config.CACHE_DIR / "llm" / f"{hashlib.sha256(key_src.encode()).hexdigest()}.json"

        if self.use_cache and path.exists():
            saved = json.loads(path.read_text(encoding="utf-8"))
            log.append({**saved["usage"], "cached": True})
            return schema.model_validate(saved["output"])

        time.sleep(max(0.0, self._last_call + config.MIN_INTERVAL_S - time.monotonic()))
        self._last_call = start = time.monotonic()
        try:
            response = self.client.messages.create(
                model=model,
                max_tokens=4000,  # Haiku 5.5는 기본으로 생각(thinking)을 하므로 여유를 둔다
                system=system,
                messages=[{"role": "user", "content": prompt}],
                output_config={
                    "effort": config.EFFORT,
                    "format": {"type": "json_schema", "schema": anthropic.transform_schema(schema)},
                },
            )
        except anthropic.APIStatusError as e:
            raise LLMError(f"{task}: Claude API 오류 {e.status_code} ({type(e).__name__})") from e
        except anthropic.APIConnectionError as e:
            raise LLMError(f"{task}: Claude API 연결 실패") from e

        # 거절되거나 잘린 응답도 청구되므로, 내용을 해석하기 전에 사용량부터 기록한다
        tokens_in, tokens_out = response.usage.input_tokens, response.usage.output_tokens
        usage = {
            "task": task,
            "model": model,
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "cost_usd": config.cost_usd(model, tokens_in, tokens_out),
            "latency_ms": round((time.monotonic() - start) * 1000, 1),
        }
        log.append({**usage, "cached": False})
        if response.stop_reason != "end_turn":
            raise LLMError(f"{task}: 사용할 수 없는 응답 (stop_reason={response.stop_reason})")
        try:
            output = schema.model_validate_json("".join(b.text for b in response.content if b.type == "text"))
        except ValidationError as e:
            raise LLMError(f"{task}: 응답이 스키마와 맞지 않습니다") from e
        if self.use_cache:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps({"usage": usage, "output": output.model_dump()}, ensure_ascii=False), encoding="utf-8"
            )
        return output


class MockLLM:
    """키 없이 파이프라인을 검증하기 위한 규칙 기반 가짜 LLM. 품질 수치로 쓰면 안 된다."""

    name = "MOCK"

    def call(self, task: str, inputs: dict, log: list[dict]) -> BaseModel:
        output = mock.respond(task, inputs)
        log.append({
            "task": task, "model": "mock", "cost_usd": 0.0, "latency_ms": 0.0, "cached": False,
            "tokens_in": sum(len(str(v)) for v in inputs.values()) // 2,  # 글자 수 기반 가짜 토큰
            "tokens_out": len(output.model_dump_json()) // 2,
        })
        return output
