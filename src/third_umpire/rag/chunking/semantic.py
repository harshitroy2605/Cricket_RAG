"""Strategy 4: semantic chunking (implemented from scratch).

What: split the text into sentences, embed every sentence, and start a new chunk
wherever the meaning shifts, i.e. where the cosine distance between consecutive
sentences is unusually large (above the `breakpoint_percentile` of all distances).
A `max_chars` cap still applies so chunks fit the embedding model.
Why it exists: the boundaries follow topic changes rather than character counts,
which helps on prose without reliable headings.
Implemented here rather than imported, to show the algorithm (same idea as
LangChain's SemanticChunker and LlamaIndex's SemanticSplitterNodeParser).
Trade-off: needs an embedding call per sentence at indexing time (slower), and
the threshold is a tunable hyper-parameter.
"""

from __future__ import annotations

import re

import numpy as np
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from third_umpire.config import get_settings
from third_umpire.rag.chunking.base import Chunker, register
from third_umpire.rag.loading import RulesPDFLoader, plain_text
from third_umpire.sources import RuleDocument

# a numbered clause at the start of a line ("21.1.2\t") always starts a new unit
_CLAUSE_LINE = re.compile(r"\n(?=\d{1,2}(?:\.\d{1,2})*\t)")
_SENTENCE_END = re.compile(r"(?<=[.;:])\s+(?=[A-Z(–-])")


def split_sentences(text: str) -> list[str]:
    units = []
    for block in _CLAUSE_LINE.split(text):
        block = re.sub(r"\s*\n\s*", " ", block).strip()  # undo PDF line wrapping
        units.extend(s.strip() for s in _SENTENCE_END.split(block) if s.strip())
    return units


def cosine_distances(vectors: np.ndarray) -> np.ndarray:
    v = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    return 1.0 - np.sum(v[:-1] * v[1:], axis=1)


@register
class SemanticChunker(Chunker):
    name = "semantic"

    def __init__(
        self,
        breakpoint_percentile: float = 90,
        max_chars: int = 1500,
        embeddings: Embeddings | None = None,
    ):
        super().__init__(breakpoint_percentile=breakpoint_percentile, max_chars=max_chars)
        self.percentile, self.max_chars = breakpoint_percentile, max_chars
        self._embeddings = embeddings

    @property
    def embeddings(self) -> Embeddings:
        if self._embeddings is None:
            from third_umpire.rag.embedding import FastEmbedDense

            self._embeddings = FastEmbedDense(get_settings().dense_model)
        return self._embeddings

    def split(self, doc: RuleDocument) -> list[Document]:
        source = RulesPDFLoader(doc).load()[0]
        sentences = split_sentences(plain_text(source))
        if len(sentences) < 2:
            return [Document(page_content=" ".join(sentences), metadata=dict(source.metadata))]
        distances = cosine_distances(np.array(self.embeddings.embed_documents(sentences)))
        threshold = np.percentile(distances, self.percentile)

        chunks, current = [], [sentences[0]]
        for sentence, distance in zip(sentences[1:], distances, strict=True):
            too_long = len(" ".join(current)) + len(sentence) + 1 > self.max_chars
            if distance > threshold or too_long:
                chunks.append(" ".join(current))
                current = []
            current.append(sentence)
        chunks.append(" ".join(current))
        return [Document(page_content=c, metadata=dict(source.metadata)) for c in chunks]
