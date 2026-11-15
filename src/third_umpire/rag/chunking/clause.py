"""Strategy 5: clause-based chunking (domain-specific structure parsing).

Structure-aware splitter for cricket rule books (ICC playing conditions / MCC Laws).

Why not a fixed-size splitter? Rule books are organised by numbered clauses
("21 No ball" > "21.1 Mode of delivery" > "21.1.1 ..."). Cutting every N characters
splits rules in half and loses the clause number, which is what users and citations
refer to. This splitter:

1. Parses headings: top-level clauses ("21\\t NO BALL"), sub-clauses ("21.1\\t"),
   appendices ("APPENDIX D: ...") and appendix sections (numbering restarts).
2. Makes one chunk per level-2 sub-clause (e.g. 21.1) with all its descendants,
   because that is the size of one "rule".
3. Splits oversized sections at their level-3 children, and only as a last resort
   with RecursiveCharacterTextSplitter, so every chunk fits the embedding model
   (BGE-small reads at most 512 tokens; 1,500 chars + breadcrumb stays under it).
4. Prefixes each chunk with its breadcrumb ("ICC Men's T20I PC > 21 No Ball >
   21.1 Mode of delivery") so the chunk is understandable on its own
   ("contextual chunk headers").
5. Records clause number, titles and pages as metadata for citation and filtering.

It implements LangChain's TextSplitter interface, so it can replace
RecursiveCharacterTextSplitter anywhere in a LangChain pipeline.
"""

from __future__ import annotations

import re
import string
from dataclasses import dataclass, field

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter, TextSplitter

from third_umpire.rag.chunking.base import Chunker, register
from third_umpire.rag.loading import PAGE_MARKER_RE, RulesPDFLoader
from third_umpire.sources import RuleDocument

NUM_RE = re.compile(r"^(\d{1,2}(?:\.\d{1,2}){0,6})\t ?(.*)$")  # "21.1\t" / "2\t THE UMPIRES"
APPENDIX_RE = re.compile(r"^APPENDIX ([A-Z]):\s*(.*)$")
PREAMBLE_RE = re.compile(r"^PREAMBLE\b")


def _is_upper_title(s: str) -> bool:
    letters = [c for c in s if c.isalpha()]
    return bool(letters) and sum(c.isupper() for c in letters) / len(letters) > 0.9


def _title_case(s: str) -> str:
    if not _is_upper_title(s):
        return s.strip()
    out = string.capwords(s.strip().lower())
    return re.sub(r"\((\w+)\)", lambda m: f"({m.group(1).upper()})", out)  # keep (DRS), (DLS)


def _looks_like_title(s: str, following: str = "") -> bool:
    """A short capitalised line, not ending in punctuation, NOT continued by the next line."""
    s, following = s.strip(), following.strip()
    if not (0 < len(s) <= 90 and s[0].isupper() and not s.endswith((".", ":", ";", ","))):
        return False
    continues = bool(following) and (following[0].islower() or following[0] in "(,;")
    return not continues


@dataclass
class Section:
    sid: str  # "21.1", "D.4", "preamble"
    title: str
    level: int  # 1 = clause/appendix section, 2 = sub-clause, ...
    page: int
    parents: list[str] = field(default_factory=list)  # breadcrumb labels above this
    lines: list[str] = field(default_factory=list)
    pages: set[int] = field(default_factory=set)


class ClauseTextSplitter(TextSplitter):
    def __init__(self, max_chars: int = 1500, doc_label: str = "", **kwargs):
        # chunk_size/overlap only apply to the last-resort fallback splitter
        overlap = min(150, max_chars // 10)  # overlap must stay smaller than the chunk
        super().__init__(chunk_size=max_chars, chunk_overlap=overlap, **kwargs)
        self.max_chars = max_chars
        self.doc_label = doc_label
        self._fallback = RecursiveCharacterTextSplitter(chunk_size=max_chars, chunk_overlap=overlap)

    # ---- LangChain interface -------------------------------------------------
    def split_text(self, text: str) -> list[str]:
        return [d.page_content for d in self._split(text, {})]

    def split_documents(self, documents) -> list[Document]:
        out: list[Document] = []
        for doc in documents:
            label = self.doc_label or doc.metadata.get("doc_title", "")
            out.extend(self._split(doc.page_content, doc.metadata, label))
        return out

    # ---- parsing ---------------------------------------------------------------
    def _parse(self, text: str) -> list[Section]:
        sections: list[Section] = []
        stack: list[Section] = []  # current heading path
        appendix: str | None = None
        appendix_title = ""
        page = 0
        lines = text.split("\n")
        i = 0

        def open_section(sid, title, level):
            nonlocal stack
            stack = [s for s in stack if s.level < level]
            parents = [f"{s.sid} {s.title}" for s in stack]
            sec = Section(sid, title, level, page, parents)
            sec.pages.add(page)
            sections.append(sec)
            stack.append(sec)
            return sec

        current: Section | None = None
        while i < len(lines):
            line = lines[i].rstrip(" \r")  # keep a trailing tab: "21.1\t" marks a heading
            i += 1
            m_page = PAGE_MARKER_RE.match(line)
            if m_page:
                page = int(m_page.group(1))
                continue
            if not line.strip():
                continue

            if PREAMBLE_RE.match(line):
                current = open_section("preamble", "Preamble - The Spirit of Cricket", 1)
                if i < len(lines) and "SPIRIT" in lines[i]:
                    i += 1
                continue

            m_app = APPENDIX_RE.match(line)
            if m_app:
                appendix = m_app.group(1)
                title_parts = [m_app.group(2)]
                while i < len(lines) and _is_upper_title(lines[i]) and not NUM_RE.match(lines[i]):
                    title_parts.append(lines[i])
                    i += 1
                appendix_title = _title_case(" ".join(p.strip() for p in title_parts if p.strip()))
                stack = []
                current = open_section(f"{appendix}", appendix_title, 0)
                current.sid = f"Appendix {appendix}"
                continue

            m_num = NUM_RE.match(line)
            if m_num:
                num, rest = m_num.group(1), m_num.group(2).strip()
                level = num.count(".") + 1
                title = rest
                if not title and i < len(lines):
                    nxt = lines[i].strip()
                    # level 1/2 headings carry a title on the next line; deeper ones carry text
                    after = lines[i + 1] if i + 1 < len(lines) else ""
                    if level <= 2 and (_is_upper_title(nxt) or _looks_like_title(nxt, after)):
                        title = nxt
                        i += 1
                        # long upper-case titles wrap onto a second line
                        if level == 1 and i < len(lines) and _is_upper_title(lines[i]):
                            title += " " + lines[i].strip()
                            i += 1
                elif level == 1 and _is_upper_title(title):
                    while (
                        i < len(lines) and _is_upper_title(lines[i]) and not NUM_RE.match(lines[i])
                    ):
                        title += " " + lines[i].strip()
                        i += 1
                sid = f"{appendix}.{num}" if appendix else num
                if level <= 2:
                    current = open_section(sid, _title_case(title), level)
                elif current is not None:
                    # deeper levels stay inside the current chunk, keeping their number
                    current.lines.append(f"{num} {title}".strip())
                continue

            if current is not None:
                current.lines.append(line.strip())
                current.pages.add(page)
        return sections

    # ---- chunk assembly ----------------------------------------------------------
    def _split(self, text: str, metadata: dict, label: str = "") -> list[Document]:
        docs: list[Document] = []
        for sec in self._parse(text):
            body = "\n".join(sec.lines).strip()
            if not body:
                # pure heading (e.g. "21 No Ball" before 21.1): its title lives on in
                # the children's breadcrumbs, so it needs no chunk of its own
                continue
            crumb = " > ".join([p for p in [label, *sec.parents, f"{sec.sid} {sec.title}"] if p])
            pieces = [body] if len(body) <= self.max_chars else self._split_long(body)
            for k, piece in enumerate(pieces):
                header = crumb + (f" (part {k + 1}/{len(pieces)})" if len(pieces) > 1 else "")
                top = (
                    sec.sid.split(".")[0]
                    if not sec.sid.startswith(("Appendix", "preamble"))
                    else sec.sid
                )
                docs.append(
                    Document(
                        page_content=f"{header}\n\n{piece}",
                        metadata={
                            **metadata,
                            "section_id": sec.sid,
                            "section_title": sec.title,
                            "clause": top,
                            "breadcrumb": crumb,
                            "page_start": min(sec.pages),
                            "page_end": max(sec.pages),
                            "part": k + 1,
                            "n_parts": len(pieces),
                        },
                    )
                )
        return docs

    def _split_long(self, body: str) -> list[str]:
        """Split at level-3 items ("21.1.2 ...") first; fall back to character splitting."""
        blocks: list[str] = []
        cur: list[str] = []
        for line in body.split("\n"):
            if re.match(r"^\d{1,2}\.\d{1,2}\.\d{1,2} ", line) and cur:
                blocks.append("\n".join(cur))
                cur = []
            cur.append(line)
        if cur:
            blocks.append("\n".join(cur))
        # greedily pack blocks up to max_chars
        packed: list[str] = []
        buf = ""
        for b in blocks:
            if len(b) > self.max_chars:
                if buf:
                    packed.append(buf)
                    buf = ""
                packed.extend(self._fallback.split_text(b))
            elif len(buf) + len(b) + 1 > self.max_chars:
                packed.append(buf)
                buf = b
            else:
                buf = f"{buf}\n{b}" if buf else b
        if buf:
            packed.append(buf)
        return packed


@register
class ClauseChunker(Chunker):
    """Registry entry for the clause splitter (see module docstring)."""

    name = "clause"

    def __init__(self, max_chars: int = 1500):
        super().__init__(max_chars=max_chars)
        self.splitter = ClauseTextSplitter(max_chars=max_chars)

    def split(self, doc: RuleDocument) -> list[Document]:
        return self.splitter.split_documents(RulesPDFLoader(doc).load())
