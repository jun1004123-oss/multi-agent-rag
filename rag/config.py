"""환경변수 설정. 모든 값은 .env 또는 셸 환경변수로 바꿀 수 있다."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

API_KEY = os.getenv("ANTHROPIC_API_KEY", "").strip()
CHAT_MODEL = os.getenv("CHAT_MODEL") or "claude-haiku-5-5"
JUDGE_MODEL = os.getenv("JUDGE_MODEL") or CHAT_MODEL
EFFORT = os.getenv("LLM_EFFORT") or "low"
MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES") or 5)  # 429·5xx 재시도(SDK 내장 지수 백오프)
MIN_INTERVAL_S = float(os.getenv("LLM_MIN_INTERVAL_S") or 0)  # 호출 사이 최소 간격
EMBED_MODEL = os.getenv("EMBED_MODEL") or "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

DATA_DIR = ROOT / "data"
CACHE_DIR = ROOT / ".cache"
TRACE_FILE = ROOT / "traces" / "traces.jsonl"
REPORT_DIR = ROOT / "reports"

TOP_K = 4
MAX_REWRITES = 1  # 질의 재작성 후 재검색 횟수 상한
MAX_GENERATIONS = 2  # 첫 생성 + 재생성 1회

# USD / 1M 토큰 (입력, 출력). 2026-12-26 공식 가격표 기준.
# https://platform.claude.com/docs/en/about-claude/pricing  (Haiku 5.5는 프롬프트 10만 토큰 이하 단가)
PRICES = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-6": (2.00, 10.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-opus-5-6": (4.00, 20.00),
    "claude-opus-5-5": (4.00, 20.00),
    "mock": (0.0, 0.0),
}


def cost_usd(model: str, tokens_in: int, tokens_out: int) -> float:
    if model not in PRICES:
        raise ValueError(f"{model}의 단가가 없습니다. rag/config.py의 PRICES에 추가하세요.")
    price_in, price_out = PRICES[model]
    return (tokens_in * price_in + tokens_out * price_out) / 1_000_000
