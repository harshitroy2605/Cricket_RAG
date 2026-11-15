"""Loading: rule-book PDF -> clean text, as a LangChain document loader.

Shared by every chunking strategy, so differences between strategies come from
chunking alone (a controlled experiment). The Markdown strategy additionally uses
`load_markdown`, because layout-aware parsing is part of that strategy.

Cleaning (found by inspecting the extracted text in Phase 3):
- odd characters: narrow/normal no-break spaces, a bell character used as a bullet
- the running footer + page number on every page
- the cover page and the table of contents (dot leaders would match every query)
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from functools import lru_cache

import pymupdf
from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document

from third_umpire.config import get_settings
from third_umpire.sources import RuleDocument

PAGE_MARKER = "<<<PAGE {}>>>"
PAGE_MARKER_RE = re.compile(r"^<<<PAGE (\d+)>>>$", re.M)

_CHAR_FIXES = {" ": " ", "\xa0": " ", "\x07": "", "’": "'", "‘": "'"}
_FOOTER_RE = re.compile(r"\nICC MEN'?S [A-Z0-9 \-]+PLAYING CONDITIONS\n\d+\s*$")
_TOC_RE = re.compile(r"\.{5,}\s*\d+\s*$", re.M)  # dot leaders: "The Players.......4"


def clean_page(text: str) -> str:
    for bad, good in _CHAR_FIXES.items():
        text = text.replace(bad, good)
    text = _FOOTER_RE.sub("\n", text)
    return text.strip()


def is_skippable(page_no: int, text: str) -> bool:
    return page_no == 1 or len(_TOC_RE.findall(text)) >= 5


def pdf_path(doc: RuleDocument):
    return get_settings().raw_dir / "rules" / doc.filename


def doc_metadata(doc: RuleDocument) -> dict:
    """Manifest fields copied onto every chunk (filterable in the vector DB)."""
    return {
        "doc_id": doc.id,
        "doc_title": doc.title,
        "issuer": doc.issuer,
        "doc_type": doc.doc_type,
        "formats": doc.formats,
        "variant": doc.variant,
        "gender": doc.gender,
        "effective_from": doc.effective_from.isoformat(),
        "effective_to": doc.effective_to.isoformat() if doc.effective_to else None,
    }


class RulesPDFLoader(BaseLoader):
    """One Document per PDF: cleaned text with <<<PAGE n>>> markers + manifest metadata."""

    def __init__(self, doc: RuleDocument):
        self.doc = doc

    def lazy_load(self) -> Iterator[Document]:
        yield Document(page_content=_marked_text(self.doc.id), metadata=doc_metadata(self.doc))


@lru_cache(maxsize=16)
def _marked_text(doc_id: str) -> str:
    from third_umpire.sources import load_manifest

    doc = next(d for d in load_manifest().documents if d.id == doc_id)
    pages = []
    with pymupdf.open(pdf_path(doc)) as pdf:
        for i, page in enumerate(pdf, start=1):
            text = clean_page(page.get_text())
            if text and not is_skippable(i, text):
                pages.append(f"{PAGE_MARKER.format(i)}\n{text}")
    return "\n".join(pages)


def plain_text(document: Document) -> str:
    """Cleaned text without page markers, for strategies that ignore pages."""
    return PAGE_MARKER_RE.sub("", document.page_content).strip()


def kept_pages(doc: RuleDocument) -> list[int]:
    """0-based page numbers that survive cleaning (no cover, no table of contents)."""
    with pymupdf.open(pdf_path(doc)) as pdf:
        return [
            i - 1
            for i, page in enumerate(pdf, start=1)
            if not is_skippable(i, clean_page(page.get_text()))
        ]


def load_markdown(doc: RuleDocument) -> str:
    """Layout-aware PDF -> Markdown via pymupdf4llm (cached on disk: it takes ~1 min/doc)."""
    cache = get_settings().processed_dir / "rules" / "markdown" / f"{doc.id}.md"
    if cache.exists():
        return cache.read_text(encoding="utf-8")
    import pymupdf4llm

    md = pymupdf4llm.to_markdown(
        str(pdf_path(doc)),
        pages=kept_pages(doc),
        show_progress=False,
        use_ocr=False,  # the PDFs contain real text; OCR would need Tesseract installed
    )
    for bad, good in _CHAR_FIXES.items():
        md = md.replace(bad, good)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(md, encoding="utf-8")
    return md
