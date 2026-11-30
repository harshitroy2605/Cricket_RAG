"""The external question-set checker: rejects bad lines, repairs doc_ids safely."""

import json

from third_umpire.rag.evaluation.golden_check import check_set, evidence_overlap

TEXTS = {
    "t20": "21.1 Underarm bowling shall not be permitted except by special agreement.",
    "odi": "21.1 Underarm bowling shall not be permitted except by special agreement.",
    "test5": "Play shall continue until a minimum of 90 overs has been bowled in the day.",
    "test4": "Play shall continue until a minimum of 98 overs has been bowled in the day.",
}
FORMATS = {"t20": ["t20i"], "odi": ["odi"], "test5": ["test"], "test4": ["test"]}


def line(**kw):
    base = {
        "id": "x1",
        "question": "Can you bowl underarm?",
        "format": "t20i",
        "doc_ids": ["t20"],
        "section_id": "21.1",
        "evidence": "Underarm bowling shall not be permitted",
        "kind": "general",
    }
    return json.dumps(base | kw)


def test_good_line_is_kept_and_prefixed():
    res = check_set(line(), TEXTS, FORMATS, prefix="gpt")
    assert [q.id for q in res.kept] == ["gpt-x1"] and not res.rejected


def test_code_fences_bad_json_and_missing_fields_are_rejected():
    raw = "```json\n" + line() + "\nnot json\n" + json.dumps({"id": "x2"}) + "\n```"
    res = check_set(raw, TEXTS, FORMATS)
    assert len(res.kept) == 1 and len(res.rejected) == 2


def test_paraphrased_evidence_is_rejected():
    res = check_set(line(evidence="bowling underarm is never allowed"), TEXTS, FORMATS)
    assert not res.kept and "not found verbatim" in res.rejected[0]


def test_wrong_documents_are_removed_not_trusted():
    raw = line(
        id="x3",
        format="test",
        doc_ids=["test5", "test4", "odi"],
        question="Minimum overs in a five-day Test day?",
        evidence="a minimum of 90 overs has been bowled",
    )
    res = check_set(raw, TEXTS, FORMATS)
    assert res.kept[0].doc_ids == ["test5"]  # four-day lacks it; odi is wrong format
    assert len(res.repaired) == 2


def test_duplicate_ids_and_copied_wording_are_flagged():
    res = check_set(line() + "\n" + line(), TEXTS, FORMATS)
    assert len(res.kept) == 1 and "duplicate" in res.rejected[0]
    copied = line(question="Underarm bowling shall not be permitted?")
    assert any("reuses" in w for w in check_set(copied, TEXTS, FORMATS).warnings)
    assert evidence_overlap("Can I bowl underarm?", "Underarm bowling shall not") < 0.8
