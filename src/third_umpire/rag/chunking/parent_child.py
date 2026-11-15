"""Strategy 6: parent-child ("small-to-big") chunking.

What: cut the text into large PARENT chunks, then cut each parent into small CHILD
chunks. Only children are embedded and searched; retrieval returns the parent.
Why it exists: small chunks give precise embeddings (one idea each), while the
LLM needs the surrounding context to answer. This decouples the two.
Same idea as LangChain's ParentDocumentRetriever and LlamaIndex's auto-merging
retrieval; here the parent text travels in the child's metadata, so no separate
document store is needed.
Trade-off: more vectors to store and search, and the LLM receives more text.
"""

import hashlib

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from third_umpire.rag.chunking.base import Chunker, register
from third_umpire.rag.loading import RulesPDFLoader, plain_text
from third_umpire.sources import RuleDocument


@register
class ParentChildChunker(Chunker):
    name = "parent_child"
    returns = "parent"

    def __init__(self, parent_chars: int = 2000, child_chars: int = 400, child_overlap: int = 50):
        super().__init__(parent_chars=parent_chars, child_chars=child_chars)
        self.parents = RecursiveCharacterTextSplitter(chunk_size=parent_chars, chunk_overlap=0)
        self.children = RecursiveCharacterTextSplitter(
            chunk_size=child_chars, chunk_overlap=child_overlap
        )

    def split(self, doc: RuleDocument) -> list[Document]:
        source = RulesPDFLoader(doc).load()[0]
        out = []
        for parent in self.parents.split_text(plain_text(source)):
            parent_id = hashlib.sha1(f"{doc.id}:{parent}".encode()).hexdigest()[:16]
            for child in self.children.split_text(parent):
                meta = {**source.metadata, "parent_id": parent_id, "parent_text": parent}
                out.append(Document(page_content=child, metadata=meta))
        return out
