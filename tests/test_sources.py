import pytest
from pydantic import ValidationError

from third_umpire.sources import Manifest, load_manifest


def test_manifest_is_valid():
    m = load_manifest()
    assert len(m.documents) >= 5
    current_laws = [d for d in m.documents if d.doc_type == "laws" and d.is_current]
    assert len(current_laws) == 1  # exactly one edition of the Laws in force


def test_no_gaps_between_law_editions():
    laws = sorted(
        (d for d in load_manifest().documents if d.doc_type == "laws"),
        key=lambda d: d.effective_from,
    )
    for older, newer in zip(laws, laws[1:], strict=False):
        assert (newer.effective_from - older.effective_to).days == 1


def test_bad_manifest_is_rejected():
    doc = load_manifest().documents[0].model_dump(mode="json")
    with pytest.raises(ValidationError):
        Manifest.model_validate({"documents": [doc, doc]})  # duplicate id
    with pytest.raises(ValidationError):
        Manifest.model_validate({"documents": [{**doc, "issuer": "BCCI"}]})  # unknown issuer
