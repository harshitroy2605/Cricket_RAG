"""Typed loader for sources/rules_manifest.yml.

Pydantic validates the manifest when it is loaded, so a typo (bad date, unknown
issuer, duplicate id) fails immediately instead of producing badly labelled chunks.
"""

from datetime import date
from functools import lru_cache
from typing import Literal

import yaml
from pydantic import BaseModel, HttpUrl, model_validator

from third_umpire.config import PROJECT_ROOT

MANIFEST_PATH = PROJECT_ROOT / "sources" / "rules_manifest.yml"

Format = Literal["all", "test", "odi", "t20i"]


class RuleDocument(BaseModel):
    id: str
    title: str
    issuer: Literal["MCC", "ICC"]
    doc_type: Literal["laws", "playing_conditions", "change_summary"]
    formats: list[Format]
    variant: str | None = None
    gender: Literal["all", "male", "female"]
    effective_from: date
    effective_to: date | None  # None = currently in force
    supersedes: str | None
    url: HttpUrl
    file_type: Literal["pdf", "docx"]
    enabled: bool = True  # False = listed but deferred (not downloaded or indexed)

    @property
    def filename(self) -> str:
        return f"{self.id}.{self.file_type}"

    @property
    def is_current(self) -> bool:
        return self.effective_to is None

    @model_validator(mode="after")
    def _dates_in_order(self) -> "RuleDocument":
        if self.effective_to and self.effective_to < self.effective_from:
            raise ValueError(f"{self.id}: effective_to is before effective_from")
        return self


class Manifest(BaseModel):
    documents: list[RuleDocument]

    @model_validator(mode="after")
    def _ids_unique_and_links_valid(self) -> "Manifest":
        ids = [d.id for d in self.documents]
        dupes = {i for i in ids if ids.count(i) > 1}
        if dupes:
            raise ValueError(f"duplicate document ids: {sorted(dupes)}")
        for d in self.documents:
            if d.supersedes and d.supersedes not in ids:
                raise ValueError(f"{d.id}: supersedes unknown id '{d.supersedes}'")
        return self


def enabled_documents() -> list[RuleDocument]:
    return [d for d in load_manifest().documents if d.enabled]


@lru_cache
def load_manifest() -> Manifest:
    return Manifest.model_validate(yaml.safe_load(MANIFEST_PATH.read_text(encoding="utf-8")))
