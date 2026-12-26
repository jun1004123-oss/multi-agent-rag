# 멀티 에이전트 RAG 챗봇 (PoC)

LangGraph로 역할을 나눈 에이전트들이 학습 노트를 검색해 출처와 함께 답하는 챗봇입니다.
모든 실행은 로컬 트레이스로 남고, 같은 골든셋으로 단순 RAG(baseline)와 멀티 에이전트(improved)를 비교합니다.

- LLM: Claude API, 기본 `claude-haiku-5-5`
- 임베딩: 로컬 모델 `paraphrase-multilingual-MiniLM-L12-v2` (fastembed, 키 불필요, 약 220MB)
- 지식베이스: `data/`의 한국어 학습 노트 8개 (LangGraph, 멀티 에이전트, RAG, 트레이싱, 평가, LLMOps)

> **실측 요약 (2026-12-26, 22문항, Haiku 5.5):** baseline 대비 정확성 0.75 → 0.89, 검색 hit@4 0.72 → 1.00,
> 과잉 거절률 0.17 → 0.00. 대신 지연 p50은 약 3.8배, 문항당 비용은 약 2.8배로 늘었고 충실성은 1.00 → 0.97로 조금 낮아졌습니다.

## 구조

```mermaid
flowchart TD
    Q([질문 + 대화 이력]) --> router
    router -- 잡담 --> smalltalk --> E([답변])
    router -- 문서 질문 --> retriever[retriever<br/>임베딩 + BM25]
    retriever --> grader[grader<br/>관련 문서만 남김]
    grader -- 관련 문서 없음, 재작성 전 --> rewriter --> retriever
    grader -- 재검색 후에도 없음 --> refuse
    grader -- 관련 문서 있음 --> generator[generator<br/>출처 인용]
    generator -- 답할 수 없음, 재작성 전 --> rewriter
    generator -- 재검색 후에도 답할 수 없음 --> E
    generator --> verifier[verifier<br/>인용 번호 + 근거 검사]
    verifier -- 통과 --> E
    verifier -- 실패, 1회 재생성 --> generator
    verifier -- 두 번 실패 --> refuse
    refuse[refuse<br/>모른다고 답함] --> E
```

| 파이프라인 | 흐름 |
|---|---|
| `baseline` | 임베딩 검색 → 생성 |
| `hybrid` | 임베딩 + BM25 검색 → 생성 (검색 방식의 효과만 보는 비교용) |
| `improved` | 위 그림 전체 |

| 파일 | 역할 |
|---|---|
| `rag/graph.py` | 상태, 에이전트 노드, 분기, 실행 |
| `rag/prompts.py` | 에이전트별 프롬프트와 출력 스키마 |
| `rag/retrieval.py` | 청킹, 임베딩, BM25, RRF |
| `rag/llm.py`, `rag/mock.py` | Claude 호출과 응답 캐시, 키 없는 가짜 LLM |
| `rag/tracing.py` | JSONL 트레이스 기록과 보기 |
| `rag/evaluate.py` | 채점, 비교, 리포트 |
| `rag/chat.py`, `app.py` | CLI, Streamlit UI |
| `eval/golden.jsonl` | 골든셋 22문항 |
| `samples/` | 제출용 샘플 트레이스와 리포트 |

## 설치와 키 설정

[uv](https://docs.astral.sh/uv/)가 필요합니다. Python 3.12는 uv가 준비합니다.

```bash
uv sync
cp .env.example .env && chmod 600 .env
```

키는 [Claude Console](https://platform.claude.com/)에서 발급해 `.env`의 `ANTHROPIC_API_KEY`에 넣습니다.
Claude API는 유료이고, `.env`는 git에 올라가지 않습니다. 키가 없으면 챗봇은 자동으로 MOCK 모드가 됩니다.

## 실행

```bash
# 챗봇
uv run python -m rag.chat                          # 대화형
uv run python -m rag.chat -q "RRF가 뭐야?"          # 질문 1건
uv run python -m rag.chat --mock -q "RRF가 뭐야?"   # 키 없이
uv run streamlit run app.py                        # 웹 UI

# 트레이스
uv run python -m rag.tracing                       # 가장 최근 실행
uv run python -m rag.tracing --list                # 최근 20건
uv run python -m rag.tracing --run RUN_ID
uv run python -m rag.tracing --file samples/trace_LIVE.jsonl

# 평가 (결과는 reports/에 md와 json으로 저장)
uv run python -m rag.evaluate                      # baseline vs improved 실측
uv run python -m rag.evaluate --limit 6            # 일부 문항만
uv run python -m rag.evaluate --mock               # 키 없이 배관 검증
uv run python -m rag.evaluate --retrieval-only     # LLM 없이 검색 방식만 실측

# 테스트 (외부 API를 호출하지 않음)
uv run pytest
```

## 지표

| 지표 | 정의 |
|---|---|
| hit@1, hit@4 | 상위 1개, 4개 검색 결과에 정답 문단이 있는 문항 비율. improved는 마지막 검색 기준 |
| MRR@4 | 첫 정답 순위의 역수 평균. 4위 밖이면 0 |
| 정확성 | LLM 심판이 기대 답변과 비교해 0, 0.5, 1로 채점. 답이 있는 문항을 거절하면 0 |
| 충실성 | LLM 심판이 답변이 근거로 뒷받침되는지 0, 0.5, 1로 채점. 답한 문항만 |
| 키워드 포함률 | 기대 키워드 묶음 중 답변에 나온 비율 (규칙) |
| 인용 유효율 | 인용이 있고 번호가 모두 실제 문서를 가리키는 비율 (규칙) |
| 거절 정확도 | 답이 없는 문항을 거절한 비율 |
| 과잉 거절률 | 답이 있는 문항을 거절한 비율. 낮을수록 좋음 |
| 지연 p50, p95 | 문항당 처리 시간. 캐시된 호출은 처음 걸린 시간을 더해 계산 |
| 토큰, 비용 | 문항당 평균. 심판 호출은 빼고, 비용은 공식 단가로 추정 |

골든셋은 직접 질문 12, 모호한 질문 4, 후속 질문 2, 답이 없는 질문 4문항입니다.

## 개선 실험

### 1. baseline vs improved (Claude 실측)

답변과 심판 모두 `claude-haiku-5-5`, effort `low`입니다. v1을 측정한 뒤 트레이스에서 찾은 문제를 고쳐 v2를 측정했습니다.

| 지표 | baseline | improved v1 | improved v2 | baseline 대비 v2 |
|---|---|---|---|---|
| 검색 hit@1 | 0.67 | 0.72 | 0.78 | 개선 |
| 검색 hit@4 | 0.72 | 0.89 | 1.00 | 개선 |
| 검색 MRR@4 | 0.69 | 0.81 | 0.87 | 개선 |
| 정확성 | 0.75 | 0.81 | 0.89 | 개선 |
| 충실성 | 1.00 | 0.94 | 0.97 | **악화** |
| 키워드 포함률 | 0.78 | 0.89 | 1.00 | 개선 |
| 인용 유효율 | 1.00 | 0.94 | 1.00 | 동일 |
| 거절 정확도 | 1.00 | 1.00 | 1.00 | 동일 |
| 과잉 거절률 (낮을수록 좋음) | 0.17 | 0.06 | 0.00 | 개선 |
| 지연 p50 (ms) | 868 | 3,658 | 3,308 | **악화** |
| 지연 p95 (ms) | 1,379 | 7,096 | 4,776 | **악화** |
| 문항당 평균 토큰 | 1,256 | 3,445 | 3,642 | **악화** |
| 문항당 추정 비용 (USD) | 0.000157 | 0.000417 | 0.000438 | **악화** |

전체 리포트: [v1](samples/report_LIVE_v1.md), [v2](samples/report_LIVE_v2.md).
실호출 트레이스 5건: [trace_LIVE.jsonl](samples/trace_LIVE.jsonl) (첫 번째가 v1에서 실패한 a04, 두 번째가 v2의 같은 질문).

**v1에서 v2로 바꾼 것**

| 트레이스에서 본 문제 | 수정 |
|---|---|
| a04 "돈이 너무 많이 나가는데 줄일 방법 있어?"를 라우터가 잡담으로 분류해 검색하지 않음 | 라우터가 해결책을 구하는 입력과 애매한 입력을 `docs`로 보냄. 잘못 보내도 grader가 걸러 냄 |
| a03에서 생성기가 "답할 수 없음"이라고 하면 재작성 기회가 남아도 바로 거절함 | 기회가 남아 있으면 재작성 후 재검색 |

**결과를 읽을 때 주의할 점**

- 골든셋의 실패를 보고 고친 뒤 같은 골든셋으로 다시 쟀으므로 **v2 점수는 과적합됐을 수 있습니다.** 새 질문으로 다시 확인해야 합니다.
- 직접 질문 12문항은 baseline도 모두 맞혔습니다. 정확성 향상은 모호한 질문과 후속 질문 6문항에서만 나왔습니다.
- 두 번째 수정(생성기 → 재작성)과 검증기의 재생성은 이번 실측에서 **한 번도 발동하지 않았습니다.** 효과는 확인되지 않았고, a03은 라우터가 질문을 다르게 풀어 써서 검색에 성공한 결과입니다.
- 남은 실패: a02는 두 버전 모두 0점입니다(DB 체크포인터로 바꿔야 한다는 핵심이 빠짐). d12는 v1의 1점에서 v2의 0.5점으로 떨어졌습니다(429 재시도 설명이 빠짐).
- 버전마다 한 번씩만 측정했습니다. 한 문항이 정확성을 최대 약 0.06 움직입니다.
- baseline은 두 버전에서 같은 프롬프트라 v2 측정 때 캐시된 응답을 다시 썼습니다.

### 2. 검색 방식 비교 (LLM 없이 실측)

답이 있는 18문항을 원문 그대로 한 번 검색한 결과입니다([전체 리포트](samples/report_RETRIEVAL.md)).

| 지표 | 임베딩만 | BM25만 | 하이브리드 |
|---|---|---|---|
| hit@1 | 0.67 | **0.83** | 0.72 |
| hit@4 | 0.72 | **0.83** | 0.78 |
| MRR@4 | 0.69 | **0.83** | 0.75 |

- 하이브리드는 임베딩만 쓸 때보다 낫지만 **BM25만 쓸 때보다 낮습니다.** 차이는 1~3문항입니다.
- 골든셋을 노트를 보고 만들어 단어가 겹치는 질문이 많아 BM25에 유리했을 수 있습니다. a04처럼 임베딩만 찾은 문항도 있어 하이브리드를 유지했습니다.
- BM25 가중치를 올리면 점수는 오를 수 있지만 이 골든셋에 맞추는 튜닝이 되므로 하지 않았습니다.

### 비용과 재실행

| 실행 | 입력 토큰 | 출력 토큰 | 추정 비용 |
|---|---|---|---|
| 질문 1건 확인 | 3,302 | 175 | $0.0004 |
| 평가 v1 (심판 포함) | 128,545 | 10,397 | $0.0181 |
| 평가 v2 (심판 포함, 캐시 제외) | 44,567 | 3,451 | $0.0062 |
| **합계** | **176,414** | **14,023** | **$0.0247** |

비용은 응답의 토큰 수에 공식 단가를 곱한 값이며 실제 청구서와 대조하지는 않았습니다.
평가는 예상액이나 누적액이 `--max-cost`(기본 $1)를 넘으면 멈춥니다.

한 가지씩 바꿔 보려면 다음을 조정하고 같은 명령을 다시 실행합니다.

- 검색 방식의 효과만 보기: `--pipelines baseline,hybrid,improved`
- 프롬프트: `rag/prompts.py`를 고치고 `PROMPT_VERSION`을 올림
- 검색 개수, 재시도 횟수: `rag/config.py`의 `TOP_K`, `MAX_REWRITES`, `MAX_GENERATIONS`
- 모델: `.env`의 `CHAT_MODEL`, `JUDGE_MODEL`, `LLM_EFFORT`

## 트레이싱과 운영

- 실행마다 `traces/traces.jsonl`에 run_id, 노드별 입출력 요약, 지연, 토큰, 비용, 캐시 여부, 오류를 남깁니다.
- 긴 글은 300자로 자르고, 설정된 키와 `sk-ant-` 형태의 값은 가립니다. 질문과 답변은 남으므로 개인정보는 입력하지 마세요.
- 429와 5xx는 SDK가 지수 백오프로 재시도합니다. `LLM_MIN_INTERVAL_S`로 호출 간격을 둘 수 있습니다.
- LLM 응답과 문서 임베딩은 `.cache/`에 저장합니다. 챗봇과 평가 모두 `--no-cache`로 LLM 캐시를 끌 수 있습니다.
- LangSmith는 `.env`에 `LANGSMITH_TRACING=true`와 `LANGSMITH_API_KEY`를 넣으면 켜집니다. 이때 질문과 답변이 외부로 전송됩니다.

## 과제 요구사항 대응

| 요구사항 | 구현 | 상태 |
|---|---|---|
| 상태 기반 오케스트레이션 | `rag/graph.py`의 StateGraph, 조건부 분기, 횟수 제한 | 완료 |
| 멀티 에이전트 | router, grader, rewriter, generator, verifier 등 역할별 노드 | 완료 |
| 에이전트 트레이싱 | `rag/tracing.py`, `samples/trace_LIVE.jsonl` | 완료 |
| 자동 평가 | `rag/evaluate.py`, `eval/golden.jsonl` | 완료 (실측) |
| LLMOps 기초 | 프롬프트 버전, 응답 캐시, 재시도, 비용 상한, 키 가림 | 완료 |
| 지표 기반 성능 개선 | baseline → v1 → v2 비교, 검색 방식 비교 | 완료 (실측, 과적합 가능성 있음) |

## 한계

- 골든셋이 22문항이고 노트를 쓴 쪽에서 만들었습니다. 작은 차이는 잡음일 수 있습니다.
- 답변 모델과 심판 모델이 같아 점수가 후할 수 있습니다. `JUDGE_MODEL`을 다른 모델로 바꿔 확인하세요.
- MOCK 리포트의 숫자는 배관 검증용이며 성능이 아닙니다.
- 대화 이력은 최근 3턴만 쓰고, 프로그램을 끄면 사라집니다.
