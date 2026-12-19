"""Usage guards for a public bot (decision D18).

All state is in memory: the service runs as a single replica that may scale to zero, so a
restart forgets the counts. That is acceptable because Groq enforces its own daily limit
and the service answers a refused request (429) with the same polite "busy" message.
"""

from __future__ import annotations

import time
from collections import OrderedDict, defaultdict, deque
from datetime import UTC, datetime


class DailyBudget:
    """At most `cap` answers per UTC day across all users."""

    def __init__(self, cap: int, today=lambda: datetime.now(UTC).date()):
        self.cap, self.today = cap, today
        self.day, self.used = today(), 0

    def _roll(self) -> None:
        if self.today() != self.day:
            self.day, self.used = self.today(), 0

    def try_spend(self) -> bool:
        self._roll()
        if self.used >= self.cap:
            return False
        self.used += 1
        return True

    @property
    def remaining(self) -> int:
        self._roll()
        return max(0, self.cap - self.used)


class UserRateLimit:
    """At most `limit` answers per user in any 60-minute window."""

    def __init__(self, limit: int, clock=time.monotonic):
        self.limit, self.clock = limit, clock
        self.hits: dict[str, deque] = defaultdict(deque)

    def allow(self, user: str) -> bool:
        now, q = self.clock(), self.hits[user]
        while q and now - q[0] >= 3600:
            q.popleft()
        if len(q) >= self.limit:
            return False
        q.append(now)
        return True


class SeenMessages:
    """Remembers recent WhatsApp message ids: Meta re-sends a webhook it thinks failed,
    for example while the service is still starting, and each message must be answered once."""

    def __init__(self, size: int = 2000):
        self.size, self.ids = size, OrderedDict()

    def first_time(self, message_id: str) -> bool:
        if message_id in self.ids:
            return False
        self.ids[message_id] = True
        if len(self.ids) > self.size:
            self.ids.popitem(last=False)
        return True
