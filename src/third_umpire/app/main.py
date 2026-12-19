"""Third Umpire web service.

    uv run uvicorn third_umpire.app.main:app --port 8000

GET  /health    liveness, index name and today's remaining answer budget
POST /ask       {"question": "..."} -> answer, citations, sources (X-API-Key when TU_API_KEY is set)
GET  /webhook   WhatsApp webhook verification (Meta calls it once when you save the URL)
POST /webhook   incoming WhatsApp messages; replies are sent in the background so Meta
                gets its 200 at once

The rules assistant (embedding model, index, LLM client) is built once at start-up.
"""

from __future__ import annotations

import json
import logging
import time
from contextlib import asynccontextmanager

from fastapi import BackgroundTasks, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from third_umpire.app import whatsapp as wa
from third_umpire.app.guards import DailyBudget, SeenMessages, UserRateLimit
from third_umpire.config import get_settings
from third_umpire.rag.generation.context import label

log = logging.getLogger("third_umpire.app")


@asynccontextmanager
async def lifespan(app: FastAPI):
    s = get_settings()
    logging.basicConfig(level=s.log_level, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    if getattr(app.state, "qa", None) is None:  # tests inject their own
        from third_umpire.rag.generation import RulesQA

        app.state.qa = RulesQA.from_config()
        t0 = time.perf_counter()
        app.state.qa.retrieve("warm up", None, None)  # load the embedding model now, not on
        log.info("embedding model loaded in %.1fs", time.perf_counter() - t0)  # the 1st message
    app.state.budget = DailyBudget(s.daily_answer_cap)
    app.state.per_user = UserRateLimit(s.answers_per_user_per_hour)
    app.state.seen = SeenMessages()
    log.info("ready: collection=%s cap=%s", app.state.qa.collection, s.daily_answer_cap)
    yield


app = FastAPI(title="Third Umpire", version="0.1.0", lifespan=lifespan)


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=500)


def _is_rate_limited(e: Exception) -> bool:
    msg = str(e)
    return "429" in msg or "rate limit" in msg.lower()


@app.get("/health")
def health(request: Request) -> dict:
    return {
        "status": "ok",
        "collection": request.app.state.qa.collection,
        "answers_left_today": request.app.state.budget.remaining,
    }


@app.post("/ask")
def ask(q: Question, request: Request, x_api_key: str | None = Header(default=None)) -> dict:
    s = get_settings()
    if s.api_key and x_api_key != s.api_key.get_secret_value():
        raise HTTPException(status_code=401, detail="invalid API key")
    if not request.app.state.budget.try_spend():
        raise HTTPException(status_code=429, detail=wa.BUSY)
    t0 = time.perf_counter()
    try:
        ans = request.app.state.qa.ask(q.question)
    except Exception as e:
        if _is_rate_limited(e):
            raise HTTPException(status_code=429, detail=wa.BUSY) from e
        raise
    return {
        "answer": ans.answer,
        "abstained": ans.abstained,
        "format": ans.format,
        "citations": [
            {"number": c.number, "source": label(ans.sources[c.number - 1])} for c in ans.citations
        ],
        "guard": ans.guard,
        "latency_ms": round((time.perf_counter() - t0) * 1000),
    }


@app.get("/webhook", response_class=PlainTextResponse)
def verify_webhook(
    mode: str = Query("", alias="hub.mode"),
    token: str = Query("", alias="hub.verify_token"),
    challenge: str = Query("", alias="hub.challenge"),
) -> str:
    expected = get_settings().whatsapp_verify_token
    if mode == "subscribe" and expected and token == expected.get_secret_value():
        return challenge
    raise HTTPException(status_code=403, detail="verification failed")


@app.post("/webhook")
async def receive(
    request: Request,
    background: BackgroundTasks,
    x_hub_signature_256: str | None = Header(default=None),
) -> dict:
    s = get_settings()
    body = await request.body()
    if not s.whatsapp_app_secret or not wa.verify_signature(
        body, x_hub_signature_256, s.whatsapp_app_secret.get_secret_value()
    ):
        raise HTTPException(status_code=403, detail="bad signature")
    for m in wa.parse_messages(json.loads(body or b"{}")):
        if m["id"] and request.app.state.seen.first_time(m["id"]):
            background.add_task(handle_message, request.app, m)
    return {"status": "received"}


def reply_for(app: FastAPI, m: dict) -> str:
    """The text to send back for one incoming message (no network calls here)."""
    if m["type"] != "text" or not m["text"]:
        return wa.TEXT_ONLY
    if wa.is_greeting(m["text"]):
        return wa.HELP  # free: no LLM call
    user = wa.user_key(m["sender"])
    if not app.state.per_user.allow(user):
        return wa.SLOW_DOWN
    if not app.state.budget.try_spend():
        return wa.BUSY
    t0 = time.perf_counter()
    try:
        ans = app.state.qa.ask(m["text"][:500])
    except Exception as e:
        if _is_rate_limited(e):
            return wa.BUSY
        log.exception("answer failed for user=%s", user)
        return wa.ERROR
    log.info(
        "answered user=%s ms=%d abstained=%s guard=%s question=%r",
        user,
        (time.perf_counter() - t0) * 1000,
        ans.abstained,
        ans.guard or "-",
        m["text"][:200],
    )
    return wa.format_reply(ans)


def handle_message(app: FastAPI, m: dict) -> None:
    s = get_settings()
    text = reply_for(app, m)
    try:
        wa.send_text(
            m["sender"],
            text,
            s.whatsapp_token.get_secret_value(),
            s.whatsapp_phone_number_id,
            s.graph_api_version,
        )
    except Exception:
        log.exception("sending the reply failed for user=%s", wa.user_key(m["sender"]))
