"""Strategy 1: fixed-size chunks measured in TOKENS of the embedding model.

What: cut the text every N tokens, with an overlap, ignoring sentences and clauses.
Why it exists: the simplest possible strategy and the usual naive baseline.
Detail worth knowing: sizes are counted with the embedding model's own tokenizer
(BGE's WordPiece), not characters or another model's tokenizer, so a chunk is
guaranteed to fit the model's 512-token window. Character offsets from the
tokenizer map each token window back to the exact original text.
Trade-off: predictable size, but sentences and rules are cut mid-way.
"""

from __future__ import annotations

from functools import cached_property

from langchain_core.documents import Document

from third_umpire.config import get_settings
from third_umpire.rag.chunking.base import Chunker, register
from third_umpire.rag.loading import RulesPDFLoader, plain_text
from third_umpire.sources import RuleDocument


@register
class FixedTokenChunker(Chunker):
    name = "fixed_token"

    def __init__(self, chunk_tokens: int = 256, overlap_tokens: int = 32, tokenizer=None):
        super().__init__(chunk_tokens=chunk_tokens, overlap_tokens=overlap_tokens)
        if not 0 <= overlap_tokens < chunk_tokens:
            raise ValueError("overlap_tokens must be >= 0 and < chunk_tokens")
        self.chunk_tokens, self.overlap_tokens = chunk_tokens, overlap_tokens
        self._injected = tokenizer

    @cached_property
    def tokenizer(self):
        if self._injected is not None:
            return self._injected
        from tokenizers import Tokenizer

        return Tokenizer.from_pretrained(get_settings().dense_model)

    def split(self, doc: RuleDocument) -> list[Document]:
        source = RulesPDFLoader(doc).load()[0]
        text = plain_text(source)
        offsets = self.tokenizer.encode(text, add_special_tokens=False).offsets
        step = self.chunk_tokens - self.overlap_tokens
        chunks = []
        for start in range(0, len(offsets), step):
            window = offsets[start : start + self.chunk_tokens]
            piece = text[window[0][0] : window[-1][1]].strip()
            if piece:
                chunks.append(Document(page_content=piece, metadata=dict(source.metadata)))
            if start + self.chunk_tokens >= len(offsets):
                break
        return chunks
