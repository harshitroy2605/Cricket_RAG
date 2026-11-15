"""Strategy 3: Markdown header splitting with off-the-shelf tools.

What: convert the PDF to Markdown with a layout-aware parser (pymupdf4llm infers
headings from font size and weight), split on `#`/`##`/`###` headings with
LangChain's MarkdownHeaderTextSplitter, and split any section still longer than
`max_chars` with RecursiveCharacterTextSplitter.
Why it exists: the standard "structure-aware" approach using generic tools, with no
document-specific code. Works for any well-formatted document.
Trade-off: only as good as the parser's heading detection; missed headings merge
sections (pymupdf4llm misses some sub-clause headings in these PDFs).
"""

from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

from third_umpire.rag.chunking.base import Chunker, register
from third_umpire.rag.loading import doc_metadata, load_markdown
from third_umpire.sources import RuleDocument

HEADERS = [("#", "h1"), ("##", "h2"), ("###", "h3")]


@register
class MarkdownHeaderChunker(Chunker):
    name = "markdown_header"

    def __init__(self, max_chars: int = 1500, chunk_overlap: int = 150, markdown_loader=None):
        super().__init__(max_chars=max_chars, chunk_overlap=chunk_overlap)
        self.headers = MarkdownHeaderTextSplitter(HEADERS, strip_headers=False)
        self.long = RecursiveCharacterTextSplitter(
            chunk_size=max_chars, chunk_overlap=chunk_overlap
        )
        self._load = markdown_loader or load_markdown

    def split(self, doc: RuleDocument) -> list[Document]:
        md = self._load(doc).replace("**", "")  # bold markers add tokens, not meaning
        sections = self.headers.split_text(md)
        chunks = self.long.split_documents(sections)
        for c in chunks:
            c.metadata = {**doc_metadata(doc), **c.metadata}  # keeps h1/h2/h3 from the splitter
        return chunks
