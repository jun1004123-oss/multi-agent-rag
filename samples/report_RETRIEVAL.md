# 평가 리포트: dense vs bm25 vs hybrid

- 실행 시각: 2026-12-26T17:45:20+09:00
- 모드: RETRIEVAL
- 임베딩: sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
- 문항 수: 18

## 지표 비교

| 지표 | dense | bm25 | hybrid | 차이 | 판정 |
|---|---|---|---|---|---|
| 검색 hit@1 | 0.67 | 0.83 | 0.72 | +0.06 | 개선 |
| 검색 hit@4 | 0.72 | 0.83 | 0.78 | +0.06 | 개선 |
| 검색 MRR@4 | 0.69 | 0.83 | 0.75 | +0.06 | 개선 |

## 개선되지 않은 지표 (dense -> hybrid)

- 없음

## 문항별 결과

| ID | 유형 | 질문 | dense | bm25 | hybrid |
|---|---|---|---|---|---|
| d01 | direct | StateGraph를 이루는 세 가지 요소는 무엇인가요? | MRR 1.00 | MRR 1.00 | MRR 1.00 |
| d02 | direct | 리듀서를 지정하지 않으면 상태 키의 값은 어떻게 갱신되나요? | MRR 1.00 | MRR 1.00 | MRR 1.00 |
| d03 | direct | interrupt로 멈춘 그래프를 재개하면 노드는 어디서부터 실행되나요? | MRR 0.50 | MRR 1.00 | MRR 1.00 |
| d04 | direct | recursion_limit을 넘으면 어떤 오류가 발생하나요? | MRR 1.00 | MRR 1.00 | MRR 1.00 |
| d05 | direct | 슈퍼바이저 패턴의 단점은 무엇인가요? | MRR 1.00 | MRR 1.00 | MRR 1.00 |
| d06 | direct | RRF는 두 검색 결과를 어떻게 합치나요? | MRR 1.00 | MRR 1.00 | MRR 1.00 |
| d07 | direct | BM25가 약한 경우는 언제인가요? | MRR 1.00 | MRR 1.00 | MRR 1.00 |
| d08 | direct | 트레이스와 스팬의 차이를 설명해 주세요. | MRR 1.00 | MRR 1.00 | MRR 1.00 |
| d09 | direct | LangSmith로 자동 기록을 켜려면 어떤 환경변수가 필요한가요? | MRR 1.00 | MRR 1.00 | MRR 1.00 |
| d10 | direct | 정답 문서가 2위에 있을 때 역순위 값은 얼마인가요? | MRR 1.00 | MRR 1.00 | MRR 1.00 |
| d11 | direct | 정확성과 충실성은 어떻게 다른가요? | MRR 1.00 | MRR 1.00 | MRR 1.00 |
| d12 | direct | API에서 400 오류가 나면 재시도하는 게 좋은가요? | MRR 1.00 | MRR 1.00 | MRR 1.00 |
| a01 | ambiguous | 에이전트가 계속 뱅글뱅글 도는데 어떻게 막아? | MRR 0.00 | MRR 0.00 | MRR 0.00 |
| a02 | ambiguous | 껐다 켜면 대화를 다 까먹어. 뭘 바꿔야 돼? | MRR 0.00 | MRR 1.00 | MRR 1.00 |
| a03 | ambiguous | 봇이 없는 말을 지어내는 걸 잡아내고 싶어 | MRR 0.00 | MRR 1.00 | MRR 0.50 |
| a04 | ambiguous | 돈이 너무 많이 나가는데 줄일 방법 있어? | MRR 1.00 | MRR 0.00 | MRR 0.00 |
| m01 | multiturn | 그럼 중앙 조정자가 없는 건 뭐라고 해? | MRR 0.00 | MRR 1.00 | MRR 0.00 |
| m02 | multiturn | 그거 단점은? | MRR 0.00 | MRR 0.00 | MRR 0.00 |

표본이 적으므로 작은 차이는 잡음일 수 있고, p95는 가장 느린 한두 문항이 정합니다.
