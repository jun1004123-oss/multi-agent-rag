"""로컬 검색: numpy 코사인(dense) + BM25, 두 순위를 RRF로 합친 hybrid."""
import hashlib
import math
import re
from collections import Counter
from dataclasses import dataclass

import numpy as np

from rag import config

MAX_CHARS = 200  # 임베딩 모델이 128토큰까지만 읽으므로 짧게 자른다
RRF_K = 60


@dataclass(frozen=True)
class Chunk:
    source: str  # 예: 04_rag.md#청킹  (골든셋 정답과 같은 형식)
    text: str


def load_chunks() -> list[Chunk]:
    """마크다운을 '## 소제목' 단위로 자르고, 길면 문장 경계에서 더 나눈다."""
    chunks = []
    for path in sorted(config.DATA_DIR.glob("*.md")):
        for section in path.read_text(encoding="utf-8").split("\n## ")[1:]:
            heading, body = section.split("\n", 1)
            part = ""
            for sentence in re.split(r"(?<=[.?])\s+(?=[^)])", body.strip()):
                if part and len(part) + len(sentence) > MAX_CHARS:
                    chunks.append(Chunk(f"{path.name}#{heading}", f"{heading}\n{part}"))
                    part = ""
                part = f"{part} {sentence}".strip()
            chunks.append(Chunk(f"{path.name}#{heading}", f"{heading}\n{part}"))
    return chunks


def tokenize(text: str) -> list[str]:
    """영문·숫자는 단어 그대로, 한글은 조사 영향을 줄이려고 글자 2-gram으로 자른다."""
    tokens = []
    for word in re.findall(r"[a-z0-9_@]+|[가-힣]+", text.lower()):
        if "가" <= word[0] <= "힣" and len(word) > 2:
            tokens += [word[i:i + 2] for i in range(len(word) - 1)]
        else:
            tokens.append(word)
    return tokens


class BM25:
    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.docs = [Counter(tokenize(t)) for t in texts]
        lengths = np.array([sum(d.values()) for d in self.docs])
        self.norm = k1 * (1 - b + b * lengths / lengths.mean())
        self.k1 = k1
        df = Counter(term for d in self.docs for term in d)
        self.idf = {t: math.log(1 + (len(texts) - n + 0.5) / (n + 0.5)) for t, n in df.items()}

    def scores(self, query: str) -> np.ndarray:
        total = np.zeros(len(self.docs))
        for term in set(tokenize(query)) & self.idf.keys():
            tf = np.array([d[term] for d in self.docs])
            total += self.idf[term] * tf * (self.k1 + 1) / (tf + self.norm)
        return total


class LocalEmbedder:
    """fastembed(ONNX) 로컬 모델. 첫 실행 때 모델을 .cache/에 내려받고 이후에는 키도 네트워크도 필요 없다."""

    name = config.EMBED_MODEL

    def __init__(self):
        from fastembed import TextEmbedding

        self.model = TextEmbedding(config.EMBED_MODEL, cache_dir=str(config.CACHE_DIR / "fastembed"))

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.array(list(self.model.embed(texts)))


class HashEmbedder:
    """mock용: 글자 2-gram을 해시한 가짜 임베딩. 모델 다운로드 없이 동작한다."""

    name = "MOCK-hash"

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors = np.zeros((len(texts), 512))
        for row, text in enumerate(texts):
            for token in tokenize(text):
                vectors[row, int(hashlib.md5(token.encode()).hexdigest(), 16) % 512] += 1
        return vectors


def normalize(vectors: np.ndarray) -> np.ndarray:
    return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-9)


class Retriever:
    def __init__(self, embedder):
        self.chunks = load_chunks()
        self.embedder = embedder
        texts = [c.text for c in self.chunks]
        self.bm25 = BM25(texts)
        # 문서 임베딩 캐시: 모델이나 문서가 바뀌면 키가 달라져 다시 계산한다
        digest = hashlib.sha256("\0".join([embedder.name, *texts]).encode()).hexdigest()[:16]
        path = config.CACHE_DIR / "embeddings" / f"{digest}.npy"
        if path.exists():
            self.vectors = np.load(path)
        else:
            self.vectors = normalize(embedder.embed(texts))
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, self.vectors)

    def search(self, query: str, mode: str = "hybrid", k: int = config.TOP_K) -> list[Chunk]:
        dense = self.vectors @ normalize(self.embedder.embed([query]))[0]
        if mode == "dense":
            scores = dense
        elif mode == "bm25":
            scores = self.bm25.scores(query)
        else:
            scores = sum(1 / (RRF_K + 1 + ranks(s)) for s in (dense, self.bm25.scores(query)))
        return [self.chunks[i] for i in np.argsort(-scores, kind="stable")[:k]]


def ranks(scores: np.ndarray) -> np.ndarray:
    """점수를 0부터 시작하는 순위로 바꾼다."""
    result = np.empty(len(scores))
    result[np.argsort(-scores, kind="stable")] = np.arange(len(scores))
    return result
