"""MockLLM의 규칙. 글자 겹침만 보는 단순한 흉내이며 오프라인 테스트 전용이다."""
import re

from pydantic import BaseModel

from rag.prompts import Answer, Grade, Judgement, Rewrite, Route, Smalltalk, Verdict

GREETING = re.compile(r"^(안녕|고마|감사|반가|hi\b|hello)", re.I)
FILLER = re.compile(r"(그거|그건|그게|이거|좀|뭐|어떻게|알려줘|해줘|있잖아|대체|왜)")


def bigrams(text: str) -> set[str]:
    words = re.findall(r"[가-힣a-z0-9@_]+", text.lower())
    return {w[i:i + 2] for w in words for i in range(max(1, len(w) - 1))}


def overlap(query: str, text: str) -> float:
    q = bigrams(query)
    return len(q & bigrams(text)) / max(1, len(q))


def split_docs(docs: str) -> list[tuple[int, str]]:
    parts = re.split(r"^\[(\d+)\] ", docs, flags=re.M)[1:]
    return [(int(n), body.strip()) for n, body in zip(parts[::2], parts[1::2])]


def respond(task: str, inputs: dict) -> BaseModel:
    question = inputs.get("question", "")
    docs = split_docs(inputs.get("docs", ""))
    if task == "router":
        if GREETING.search(question):
            return Route(route="chat", standalone_question=question)
        previous = re.findall(r"^사용자: (.+)$", inputs["history"], re.M)
        return Route(route="docs", standalone_question=f"{previous[-1]} {question}" if previous else question)
    if task == "smalltalk":
        return Smalltalk(answer="안녕하세요. 학습 노트에 관해 물어보세요. (MOCK)")
    if task == "grader":
        return Grade(relevant=[n for n, body in docs if overlap(question, body) >= 0.3])
    if task == "rewriter":
        return Rewrite(query=FILLER.sub("", question).strip() or question)
    if task == "generator":
        if not docs:
            return Answer(answerable=False, answer="")
        number, body = max(docs, key=lambda d: overlap(question, d[1]))
        if overlap(question, body) < 0.2:
            return Answer(answerable=False, answer="")
        sentences = re.split(r"(?<=다\.)\s", body.split("\n", 1)[-1])
        return Answer(answerable=True, answer=" ".join(f"{s} [{number}]" for s in sentences[:2]))
    if task == "verifier":
        return Verdict(grounded=True, issue="")
    if task == "judge":
        score = overlap(inputs["reference"], inputs["answer"])
        return Judgement(correctness=2 if score > 0.6 else 1 if score > 0.3 else 0, faithfulness=2, reason="MOCK 채점")
    raise KeyError(task)
