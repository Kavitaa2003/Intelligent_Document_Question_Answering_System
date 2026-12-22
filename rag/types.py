"""Immutable records shared across ingestion, retrieval, and evaluation."""
from dataclasses import dataclass, asdict
from typing import Literal

@dataclass(frozen=True)
class Unit:
    location: str
    text: str

@dataclass(frozen=True)
class Document:
    id: str
    filename: str
    units: tuple[Unit, ...]
    size: int

    def as_dict(self):
        return asdict(self)

@dataclass(frozen=True)
class Chunk:
    id: str
    document_id: str
    filename: str
    location: str
    start: int
    end: int
    text: str

    @property
    def evidence_id(self):
        return f"{self.filename}::{self.location}"

@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float
    bm25: float | None = None
    cosine: float | None = None
    neural: float | None = None

    def public(self, rank):
        return {"rank":rank, "chunk_id":self.chunk.id, "document_id":self.chunk.document_id,
                "file":self.chunk.filename, "location":self.chunk.location, "excerpt":self.chunk.text,
                "score":round(self.score, 6), "bm25":self.bm25, "cosine":self.cosine, "neural":self.neural}

@dataclass(frozen=True)
class RetrievalConfig:
    mode: Literal["keyword", "semantic", "hybrid", "reranked"] = "hybrid"
    strategy: Literal["fixed", "recursive"] = "recursive"
    chunk_size: int = 800
    overlap: int = 150
    top_k: int = 4
    candidates: int = 15
    min_cosine: float = 0.35

    def __post_init__(self):
        if self.mode not in {"keyword", "semantic", "hybrid", "reranked"}:
            raise ValueError("Unknown retrieval mode")
        if self.strategy not in {"fixed", "recursive"}:
            raise ValueError("Unknown chunk strategy")
        if not 200 <= self.chunk_size <= 1800 or not 0 <= self.overlap < self.chunk_size / 2:
            raise ValueError("Chunk size must be 200–1800; overlap must be less than half the size")
        if not 1 <= self.top_k <= 10 or not self.top_k <= self.candidates <= 50:
            raise ValueError("Candidate count must be between Top-K and 50; Top-K must be 1–10")
        if not -1 <= self.min_cosine <= 1:
            raise ValueError("Cosine threshold must be between -1 and 1")
