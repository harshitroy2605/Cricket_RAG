"""Six chunking strategies behind one interface (see base.Chunker).

| name             | idea                                             | module            |
|------------------|--------------------------------------------------|-------------------|
| fixed_token      | every N model tokens, with overlap               | fixed_token.py    |
| recursive        | LangChain default: paragraph > line > word       | recursive.py      |
| markdown_header  | PDF -> Markdown, split on headings               | markdown_header.py|
| semantic         | split where sentence meaning shifts              | semantic.py       |
| clause           | one chunk per numbered rule, with breadcrumbs    | clause.py         |
| parent_child     | search small chunks, return their large parent   | parent_child.py   |
"""

# importing each module registers its strategy in CHUNKERS
from third_umpire.rag.chunking import (  # noqa: F401
    clause,
    fixed_token,
    markdown_header,
    parent_child,
    recursive,
    semantic,
)
from third_umpire.rag.chunking.base import CHUNKERS, Chunker, get_chunker

__all__ = ["CHUNKERS", "Chunker", "get_chunker"]
