"""The rules question-answering chain: retrieve -> build sources -> LLM -> check citations.

    qa = RulesQA.from_config()
    result = qa.ask("Can a bowler bowl underarm in a T20I?")
    print(result.answer, result.citations)

What it guarantees beyond calling an LLM:
- the format and Test variant are detected from the question and used as filters;
- the model sees the top k chunks as numbered sources and must cite them;
- every citation is checked: markers that point to no source are reported as invalid;
- an answer of exactly NOT_COVERED is recorded as an abstention;
- retrieval and generation times are measured separately.
"""

from __future__ import annotations

import hashlib
import re
import time
from dataclasses import dataclass, field
from typing import Any

import yaml
from langchain_core.documents import Document

from third_umpire.config import get_settings
from third_umpire.rag.generation.context import expand_section, format_sources, label
from third_umpire.rag.generation.prompts import NOT_COVERED, get_prompt
from third_umpire.rag.retrieval import (
    build_filter,
    detect_format,
    detect_test_variant,
    get_retriever,
)

_CITATION = re.compile(r"\[(\d+)\]")


@dataclass
class Citation:
    number: int
    doc_id: str
    section_id: str | None
    page: int | None
    label: str


@dataclass
class Answer:
    question: str
    answer: str
    format: str | None
    variant: str | None
    citations: list[Citation] = field(default_factory=list)
    invalid_citations: list[int] = field(default_factory=list)
    abstained: bool = False
    sources: list[Document] = field(default_factory=list)
    retrieve_ms: float = 0.0
    generate_ms: float = 0.0
    model: str = ""
    usage: dict = field(default_factory=dict)  # input/output/total tokens as the provider reports
    cached: bool = False  # answer reused from the prompt cache (identical prompt + model)
    prompt_key: str = ""


def parse_citations(text: str, sources: list[Document]) -> tuple[list[Citation], list[int]]:
    """Citations in order of first appearance; numbers outside 1..len(sources) are invalid."""
    seen, valid, invalid = set(), [], []
    for n in (int(x) for x in _CITATION.findall(text)):
        if n in seen:
            continue
        seen.add(n)
        if 1 <= n <= len(sources):
            m = sources[n - 1].metadata
            valid.append(
                Citation(
                    n,
                    m.get("doc_id", ""),
                    m.get("section_id"),
                    m.get("page_start"),
                    label(sources[n - 1]),
                )
            )
        else:
            invalid.append(n)
    return valid, invalid


def is_abstention(text: str) -> bool:
    return NOT_COVERED.lower().rstrip(".") in text.strip().lower()


def get_llm(model: str | None = None):
    """Groq chat model from settings; fails clearly when no API key is configured."""
    from langchain_groq import ChatGroq

    s = get_settings()
    if s.groq_api_key is None:
        raise RuntimeError(
            "TU_GROQ_API_KEY is not set. Get a free key at "
            "https://console.groq.com/keys and add it to .env"
        )
    return ChatGroq(
        model=model or s.llm_model,
        api_key=s.groq_api_key,
        temperature=0,
        reasoning_effort=s.llm_reasoning_effort,
        timeout=s.llm_timeout_s,
        max_retries=2,
    )


class RulesQA:
    def __init__(
        self,
        retriever,
        llm,
        client=None,
        collection: str | None = None,
        k: int = 5,
        prompt: str = "grounded_v1",
        expand_sections: bool = False,
        model_name: str = "",
    ):
        self.retriever, self.llm, self.client, self.collection = retriever, llm, client, collection
        self.k, self.expand_sections, self.model_name = k, expand_sections, model_name
        self.prompt, self.prompt_name = get_prompt(prompt), prompt

    @classmethod
    def from_config(cls, path=None, llm=None, client=None, overrides=None) -> RulesQA:
        """Build the production pipeline from config/pipeline.yml (see that file).

        `overrides` replaces top-level keys (e.g. {"retriever": {...}, "k": 5}), which is
        how the answer-evaluation runner tests variants without editing the file.
        """
        from third_umpire.rag.embedding import get_embedder
        from third_umpire.rag.embedding.sparse import FastEmbedSparseEncoder
        from third_umpire.rag.indexing import collection_name, get_client

        s = get_settings()
        cfg: dict[str, Any] = yaml.safe_load(
            (path or s.pipeline_config).read_text(encoding="utf-8")
        )
        cfg.update(overrides or {})
        client = client or get_client()
        sparse = sorted(cfg.get("index_sparse", []))
        name = collection_name(cfg["chunker"], cfg["embedder"], sparse)
        if not client.collection_exists(name):
            raise RuntimeError(
                f"Qdrant collection '{name}' not found. Build it with: "
                "uv run python scripts/run_experiment.py experiments/retrieval.yml "
                "--only dense"
            )
        spec = dict(cfg["embedder"])
        embedder = get_embedder(spec.pop("model"), **spec)
        rspec = dict(cfg["retriever"])
        retriever = get_retriever(
            rspec.pop("name"),
            client=client,
            collection=name,
            embedder=embedder,
            sparse={n: FastEmbedSparseEncoder(n) for n in sparse},
            k=cfg.get("k", 5),
            **rspec,
        )
        return cls(
            retriever,
            llm or get_llm(),
            client=client,
            collection=name,
            k=cfg.get("k", 5),
            prompt=cfg.get("prompt", "grounded_v1"),
            expand_sections=cfg.get("expand_sections", False),
            model_name=s.llm_model,
        )

    def retrieve(self, question: str, fmt: str | None, variant: str | None) -> list[Document]:
        docs = self.retriever.invoke(question, filter=build_filter(fmt, variant), k=self.k)
        if self.expand_sections and self.client is not None:
            docs = [expand_section(d, self.client, self.collection) for d in docs]
        return docs

    def ask(self, question: str, fmt: str | None = None, cache: dict | None = None) -> Answer:
        """Answer one question. `cache` maps prompt key -> {"text", "usage"}: an identical
        prompt sent to the same model is not sent again (temperature 0), which lets
        evaluation variants reuse answers wherever their retrieved sources are the same."""
        fmt = fmt or detect_format(question)
        variant = detect_test_variant(question) if fmt in (None, "test") else None
        t0 = time.perf_counter()
        sources = self.retrieve(question, fmt, variant)
        t1 = time.perf_counter()
        messages = self.prompt.invoke({"question": question, "sources": format_sources(sources)})
        key = hashlib.sha1(f"{self.model_name}\n{messages.to_string()}".encode()).hexdigest()
        cached = cache is not None and key in cache
        if cached:
            text, usage = cache[key]["text"], cache[key].get("usage", {})
        else:
            msg = self.llm.invoke(messages)
            text = msg.content if isinstance(msg.content, str) else str(msg.content)
            text = text.strip()
            usage = dict(getattr(msg, "usage_metadata", None) or {})
            if cache is not None:
                cache[key] = {"text": text, "usage": usage}
        t2 = time.perf_counter()
        abstained = is_abstention(text)
        citations, invalid = ([], []) if abstained else parse_citations(text, sources)
        return Answer(
            question,
            text,
            fmt,
            variant,
            citations,
            invalid,
            abstained,
            sources,
            round((t1 - t0) * 1000, 1),
            0.0 if cached else round((t2 - t1) * 1000, 1),
            self.model_name,
            usage,
            cached,
            key,
        )
