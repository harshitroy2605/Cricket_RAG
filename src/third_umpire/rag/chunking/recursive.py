"""Strategy 2: recursive character splitting (LangChain's RecursiveCharacterTextSplitter).

What: try to split on paragraph breaks, then line breaks, then spaces, so chunks stay
under `chunk_size` characters while breaking at the most natural boundary available.
Consecutive chunks overlap by `chunk_overlap` characters so a sentence cut at a
boundary still appears whole in one of them.
Why it exists: LangChain's default and the most common choice in production RAG.
Trade-off: no knowledge of document structure; a chunk can span two rules or split one.
"""

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from third_umpire.rag.chunking.base import Chunker, register
from third_umpire.rag.loading import RulesPDFLoader, plain_text
from third_umpire.sources import RuleDocument


@register
class RecursiveChunker(Chunker):
    name = "recursive"

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        super().__init__(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )

    def split(self, doc: RuleDocument) -> list[Document]:
        source = RulesPDFLoader(doc).load()[0]
        return self.splitter.create_documents([plain_text(source)], [source.metadata])
