"""WhatsApp Cloud API: webhook signature check, message parsing, reply formatting, sending.

Only Meta's official Cloud API is used (decision D17).
"""

from __future__ import annotations

import hashlib
import hmac
import re

import httpx

from third_umpire.rag.generation.context import book_name

MAX_LEN = 4000  # WhatsApp text messages allow 4096 characters

HELP = (
    "Hi! I'm Third Umpire. Ask me about the ICC men's playing conditions for Tests, ODIs "
    'and T20Is (in force from October 2026), for example: "How many overs can one bowler '
    'bowl in a T20I?"\n\nI answer only from the official rule books and show the clause I '
    "used. I don't give match results, statistics, predictions, betting or fantasy tips.\n\n"
    "Privacy: your questions are stored without your phone number to improve the service."
)
BUSY = "I've reached my question limit for today. Please try again tomorrow."
SLOW_DOWN = "You've asked a lot of questions this hour. Please try again a little later."
TEXT_ONLY = "I can only read text messages. Please type your question."
ERROR = "Sorry, something went wrong on my side. Please try again in a few minutes."
GREETINGS = {"hi", "hello", "hey", "help", "start", "menu", "namaste", "hii", "helo"}


def verify_signature(body: bytes, header: str | None, app_secret: str) -> bool:
    """Meta signs every webhook with the app secret (X-Hub-Signature-256: sha256=<hex>)."""
    if not header or not header.startswith("sha256="):
        return False
    expected = hmac.new(app_secret.encode(), body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, header.removeprefix("sha256="))


def parse_messages(payload: dict) -> list[dict]:
    """Incoming messages as {id, sender, type, text}; delivery receipts are ignored."""
    out = []
    for entry in payload.get("entry", []):
        for change in entry.get("changes", []):
            for m in change.get("value", {}).get("messages", []) or []:
                out.append(
                    {
                        "id": m.get("id", ""),
                        "sender": m.get("from", ""),
                        "type": m.get("type", ""),
                        "text": (m.get("text") or {}).get("body", "").strip(),
                    }
                )
    return out


def is_greeting(text: str) -> bool:
    return re.sub(r"[^a-z]", "", text.lower()) in GREETINGS


def format_reply(ans) -> str:
    """The answer, then one short source line per citation: book, clause and page."""
    if ans.abstained:
        return ans.answer
    lines = [ans.answer, "", "Sources:"]
    for c in ans.citations:
        m = ans.sources[c.number - 1].metadata
        line = f"[{c.number}] {book_name(m)}"
        if m.get("section_id"):
            line += f", clause {m['section_id']}"
        if m.get("page_start"):
            line += f", page {m['page_start']}"
        if m.get("also_in"):
            line += f" (same in {', '.join(m['also_in'])})"
        lines.append(line)
    text = "\n".join(lines)
    return text if len(text) <= MAX_LEN else text[: MAX_LEN - 1] + "…"


def user_key(phone: str) -> str:
    """Logs and rate limits use a hash, never the phone number itself."""
    return hashlib.sha256(phone.encode()).hexdigest()[:16]


def send_text(to: str, body: str, token: str, phone_number_id: str, version: str) -> None:
    resp = httpx.post(
        f"https://graph.facebook.com/{version}/{phone_number_id}/messages",
        headers={"Authorization": f"Bearer {token}"},
        json={
            "messaging_product": "whatsapp",
            "recipient_type": "individual",
            "to": to,
            "type": "text",
            "text": {"preview_url": False, "body": body},
        },
        timeout=20,
    )
    resp.raise_for_status()
