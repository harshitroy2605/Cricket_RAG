"""The web service, offline: a fake rules assistant, no network calls."""

import hashlib
import hmac
import json

import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document

from third_umpire.app import main as app_main
from third_umpire.app import whatsapp as wa
from third_umpire.app.guards import DailyBudget, SeenMessages, UserRateLimit
from third_umpire.config import Settings
from third_umpire.rag.generation import NOT_COVERED
from third_umpire.rag.generation.answer import Answer, Citation

SRC = Document(
    page_content="T20I > 13.9\n\nNo bowler shall bowl more than four (4) overs.",
    metadata={
        "doc_id": "t20",
        "doc_title": "ICC T20I PC",
        "formats": ["t20i"],
        "section_id": "13.9",
        "page_start": 23,
        "also_in": [],
    },
)


class FakeQA:
    collection = "test-collection"

    def __init__(self, fail: Exception | None = None):
        self.fail, self.calls = fail, 0

    def ask(self, question, fmt=None, cache=None):
        self.calls += 1
        if self.fail:
            raise self.fail
        if "World Cup" in question:
            return Answer(question, NOT_COVERED, None, None, [], [], True, [SRC])
        return Answer(
            question,
            "Four overs [1].",
            "t20i",
            None,
            [Citation(1, "t20", "13.9", 23, "ICC T20I PC, clause 13.9, page 23")],
            [],
            False,
            [SRC],
        )


SETTINGS = Settings(
    _env_file=None,
    whatsapp_app_secret="s3cret",
    whatsapp_verify_token="vt",
    whatsapp_token="tok",
    whatsapp_phone_number_id="123",
    api_key="k",
    daily_answer_cap=3,
    answers_per_user_per_hour=2,
)


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(app_main, "get_settings", lambda: SETTINGS)
    sent = []
    monkeypatch.setattr(wa, "send_text", lambda to, body, *a: sent.append((to, body)))
    app_main.app.state.qa = FakeQA()
    with TestClient(app_main.app) as c:
        c.sent = sent
        yield c
    app_main.app.state.qa = None


def signed(payload: dict) -> tuple[bytes, dict]:
    body = json.dumps(payload).encode()
    sig = "sha256=" + hmac.new(b"s3cret", body, hashlib.sha256).hexdigest()
    return body, {"X-Hub-Signature-256": sig, "Content-Type": "application/json"}


def message(mid, text, sender="919999999999", kind="text"):
    m = {"id": mid, "from": sender, "type": kind}
    if kind == "text":
        m["text"] = {"body": text}
    return {"entry": [{"changes": [{"value": {"messages": [m]}}]}]}


def test_health_and_ask_with_key(client):
    assert client.get("/health").json()["collection"] == "test-collection"
    assert client.post("/ask", json={"question": "Max overs in a T20I?"}).status_code == 401
    r = client.post("/ask", json={"question": "Max overs in a T20I?"}, headers={"X-API-Key": "k"})
    assert r.status_code == 200 and r.json()["citations"][0]["number"] == 1


def test_webhook_verification(client):
    ok = client.get(
        "/webhook",
        params={"hub.mode": "subscribe", "hub.verify_token": "vt", "hub.challenge": "42"},
    )
    assert ok.status_code == 200 and ok.text == "42"
    assert (
        client.get(
            "/webhook",
            params={"hub.mode": "subscribe", "hub.verify_token": "no", "hub.challenge": "42"},
        ).status_code
        == 403
    )


def test_unsigned_webhook_is_rejected(client):
    r = client.post("/webhook", json=message("m1", "hi"))
    assert r.status_code == 403 and client.sent == []


def test_question_is_answered_once_with_sources(client):
    body, headers = signed(message("m1", "How many overs can a bowler bowl in a T20I?"))
    assert client.post("/webhook", content=body, headers=headers).status_code == 200
    client.post("/webhook", content=body, headers=headers)  # Meta re-sends: answered once
    assert len(client.sent) == 1
    to, text = client.sent[0]
    assert to == "919999999999" and "Four overs [1]." in text
    assert "[1] T20I, clause 13.9, page 23" in text


def test_greeting_non_text_and_refusal(client):
    for mid, text, kind in (
        ("a", "Hello!", "text"),
        ("b", "", "image"),
        ("c", "Who won the World Cup?", "text"),
    ):
        body, headers = signed(message(mid, text, kind=kind))
        client.post("/webhook", content=body, headers=headers)
    texts = [t for _, t in client.sent]
    assert texts[0] == wa.HELP and texts[1] == wa.TEXT_ONLY and texts[2] == NOT_COVERED
    assert app_main.app.state.qa.calls == 1  # greeting and image cost no LLM call


def test_per_user_limit_and_daily_budget(client):
    for i in range(3):
        body, headers = signed(message(f"u{i}", "Max overs per bowler in a T20I?"))
        client.post("/webhook", content=body, headers=headers)
    assert client.sent[2][1] == wa.SLOW_DOWN  # limit 2 per user per hour
    body, headers = signed(message("x", "Max overs per bowler in a T20I?", sender="447000000000"))
    client.post("/webhook", content=body, headers=headers)
    body, headers = signed(message("y", "Max overs per bowler in a T20I?", sender="447000000001"))
    client.post("/webhook", content=body, headers=headers)
    assert client.sent[-1][1] == wa.BUSY  # daily cap of 3 answers reached


def test_provider_limit_becomes_busy_message(client):
    app_main.app.state.qa.fail = RuntimeError("Error code: 429 - rate limit reached")
    body, headers = signed(message("z", "Max overs per bowler in a T20I?"))
    client.post("/webhook", content=body, headers=headers)
    assert client.sent[-1][1] == wa.BUSY


def test_guards_offline():
    day = [1]
    b = DailyBudget(1, today=lambda: day[0])
    assert b.try_spend() and not b.try_spend()
    day[0] = 2
    assert b.try_spend()
    t = [0.0]
    r = UserRateLimit(1, clock=lambda: t[0])
    assert r.allow("u") and not r.allow("u")
    t[0] = 3601
    assert r.allow("u")
    s = SeenMessages(size=1)
    assert s.first_time("a") and not s.first_time("a") and s.first_time("b") and s.first_time("a")
    assert wa.user_key("919999999999") != "919999999999" and wa.is_greeting("Hi!!")
