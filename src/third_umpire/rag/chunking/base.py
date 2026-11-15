"""The Chunker interface every strategy implements, and the strategy registry.

A Chunker turns one source document into LangChain Documents (chunks). Every chunk
gets the same metadata contract, so indexing, retrieval and evaluation work the
same for all strategies:
    doc_id, doc_title, issuer, formats, gender, effective_from/to  (from the manifest)
    strategy, chunk_index                                          (added here)
Strategies may add their own fields (e.g. section_id, parent_id).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

from langchain_core.documents import Document

from third_umpire.sources import RuleDocument

CHUNKERS: dict[str, type[Chunker]] = {}


def register(cls: type[Chunker]) -> type[Chunker]:
    """Class decorator: makes a strategy available by name (e.g. in experiments/*.yml)."""
    CHUNKERS[cls.name] = cls
    return cls


def get_chunker(name: str, **params) -> Chunker:
    if name not in CHUNKERS:
        raise KeyError(f"unknown chunking strategy '{name}'; available: {sorted(CHUNKERS)}")
    return CHUNKERS[name](**params)


class Chunker(ABC):
    name: ClassVar[str]
    # "chunk": retrieval returns the matched chunk.
    # "parent": retrieval returns the chunk's parent text (small-to-big).
    returns: ClassVar[str] = "chunk"

    def __init__(self, **params):
        self.params = params

    @abstractmethod
    def split(self, doc: RuleDocument) -> list[Document]:
        """Strategy-specific chunking of one source document."""

    def chunk(self, doc: RuleDocument) -> list[Document]:
        chunks = self.split(doc)
        for i, c in enumerate(chunks):
            c.metadata.update(strategy=self.name, chunk_index=i)
        return chunks
