"""Shared fixtures: a synthetic rule book that stands in for the PDFs.

The text reproduces the real ICC layout (tab after clause numbers, titles on the
next line, page markers), so every chunker can be tested offline and in CI.
"""

from types import SimpleNamespace

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding

from third_umpire.rag import loading
from third_umpire.sources import load_manifest

SYNTHETIC = "\n".join(
    [
        "<<<PAGE 4>>>",
        "1\t",
        "THE PLAYERS",
        "1.1\t",
        "Number of players",
        "A match is played between two sides, each of 11 players, one of whom shall be captain.",
        "21\t NO BALL",
        "21.1\t",
        "Mode of delivery",
        "21.1.1\t",
        "The umpire shall ascertain whether the bowler intends to bowl right-handed or",
        "left-handed, over or round the wicket, and shall so inform the striker.",
        "21.1.2\t",
        "Underarm bowling shall not be permitted.",
        "<<<PAGE 38>>>",
        "22\t WIDE BALL",
        "22.1\t",
        "Judging a Wide",
        "22.1.1\t",
        "The ball will be considered as passing wide of the striker unless it is sufficiently",
        "within reach for him to be able to hit it with the bat by means of a normal",
        "cricket stroke.",
    ]
    + [
        f"Filler sentence number {i} about fielding positions and the field of play."
        for i in range(40)
    ]
)


@pytest.fixture
def t20i_doc():
    return next(d for d in load_manifest().documents if d.id == "icc_men_t20i_pc_2026_10")


@pytest.fixture
def synthetic_source(monkeypatch):
    """Make RulesPDFLoader return the synthetic text instead of reading a PDF."""
    monkeypatch.setattr(loading, "_marked_text", lambda doc_id: SYNTHETIC)
    return SYNTHETIC


class WhitespaceTokenizer:
    """Stand-in for the BGE tokenizer: one token per word, with character offsets."""

    def encode(self, text, add_special_tokens=False):
        offsets, pos = [], 0
        for word in text.split():
            start = text.index(word, pos)
            offsets.append((start, start + len(word)))
            pos = start + len(word)
        return SimpleNamespace(offsets=offsets)


def fake_markdown(doc):
    return (
        "# **21 NO BALL**\n\n## **21.1 Mode of delivery**\n\n- 21.1.2 Underarm bowling shall "
        "not be permitted.\n\n# **22 WIDE BALL**\n\n## **22.1 Judging a Wide**\n\nWide text."
    )


@pytest.fixture
def offline():
    """Constructor overrides per strategy that avoid model downloads in tests."""
    return {
        "fixed_token": {
            "chunk_tokens": 40,
            "overlap_tokens": 5,
            "tokenizer": WhitespaceTokenizer(),
        },
        "recursive": {"chunk_size": 300, "chunk_overlap": 50},
        "markdown_header": {"markdown_loader": fake_markdown},
        "semantic": {"embeddings": DeterministicFakeEmbedding(size=16), "max_chars": 400},
        "clause": {},
        "parent_child": {"parent_chars": 600, "child_chars": 200},
    }


class FakeSparse:
    """Stand-in for BM25/SPLADE: one dimension per lowercase word (hashed)."""

    def __init__(self, name="bm25"):
        self.name = name

    def _vec(self, text):
        import zlib

        from qdrant_client import models

        counts = {}
        for w in text.lower().replace(".", " ").replace("?", " ").split():
            i = zlib.crc32(w.encode()) % 100_000
            counts[i] = counts.get(i, 0) + 1.0
        return models.SparseVector(indices=list(counts), values=list(counts.values()))

    def encode_documents(self, texts):
        return [self._vec(t) for t in texts]

    def encode_query(self, text):
        return self._vec(text)


class FakeCrossEncoder:
    """Stand-in for a cross-encoder: score = number of query words found in the text."""

    def rerank(self, query, texts):
        words = set(query.lower().strip("?").split())
        return [float(sum(w in t.lower() for w in words)) for t in texts]


@pytest.fixture
def fake_sparse():
    return FakeSparse


@pytest.fixture
def fake_cross_encoder():
    return FakeCrossEncoder()
