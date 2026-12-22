"""Host-local request spacing. Only timing metadata lives in this sidecar."""
from __future__ import annotations

from contextlib import closing, contextmanager
from email.utils import parsedate_to_datetime
import math
from pathlib import Path
import sqlite3
import time


class YieldRead(TimeoutError):
    """A monitoring read would compete with a higher-priority operation."""


class ReadBudget:
    def __init__(self, ledger: Path, *, role: str):
        if role not in ('chart', 'trader', 'collector'):
            raise ValueError('Invalid reader')
        self.role = role
        self.path = Path(ledger).resolve().with_suffix('.reads.sqlite')
        with closing(sqlite3.connect(self.path, timeout=.5)) as db:
            db.execute("""CREATE TABLE IF NOT EXISTS slots (
                bucket TEXT PRIMARY KEY, earliest REAL, priority REAL, slow_until REAL)""")

    @contextmanager
    def _slot(self, bucket):
        # Never hold a transaction while sleeping or performing network I/O.
        with closing(sqlite3.connect(self.path, timeout=.1)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT earliest,priority,slow_until FROM slots WHERE bucket=?",
                             (bucket,)).fetchone()
            state = list(row or (0., 0., 0.))
            yield state, db
            db.execute("INSERT OR REPLACE INTO slots VALUES (?,?,?,?)", (bucket, *state))

    def acquire(self, bucket: str, spacing: float, *, deadline=None, max_wait=10.,
                background_market=False):
        started = time.monotonic()
        stop = started + max_wait
        if deadline is not None:
            stop = min(stop, deadline)
        while True:
            with self._slot(bucket) as (slot, db):
                # UTC is shared across processes and reboots. Monotonic bounds the caller.
                now = time.time()
                ready, priority, slow = slot
                if self.role != 'trader':
                    ready = max(ready, priority)
                # Signed public market pages can consume the same IP budget.
                # Recheck under the slot lock after each sleep. The grace period
                # is local to the collector, never a hold on the trading path.
                if background_market and self.role == "collector" and time.monotonic() - started < 60:
                    signed = db.execute(
                        "SELECT earliest FROM slots WHERE bucket='signed-markets'"
                    ).fetchone()
                    if signed and -3 < signed[0] - now <= 1:
                        ready = max(ready, signed[0] + 3)
                delay = ready - now
                if delay > 0 and self.role == 'chart':
                    raise YieldRead('Chart deferred')
                if time.monotonic() + max(0., delay) >= stop:
                    raise TimeoutError('Read pacing would exceed deadline')
                if delay <= 0:
                    slot[0] = now + spacing * (1.25 if slow > now else 1)
                    if self.role == 'trader':
                        slot[1] = 0.
                    return
                if self.role == 'trader':
                    # Give a waiting trading read first use of the next slot.
                    slot[1] = ready + .08
            time.sleep(delay)

    def balance_received(self):
        """Protect the one-per-second bucket when network latency eats the start margin."""
        earliest = time.time() + 1.
        with self._slot("balance") as (slot, _):
            if earliest > slot[0]:
                slot[0] = earliest
                if slot[1] > 0:
                    slot[1] = max(slot[1], earliest + .08)

    def defer(self, bucket, seconds):
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError('Invalid backoff')
        with self._slot(bucket) as (slot, _):
            slot[0] = max(slot[0], time.time() + seconds)
            slot[2] = max(slot[2], slot[0] + 60)


def retry_delay(headers, fallback):
    """Honor both HTTP date and seconds even when a caller must give up sooner."""
    try:
        value = float(headers.get('Retry-After', ''))
    except (TypeError, ValueError):
        try:
            stamp = parsedate_to_datetime(headers.get("Retry-After", ""))
            if stamp.tzinfo is None:
                return fallback
            value = stamp.timestamp() - time.time()
        except (AttributeError, TypeError, ValueError, OverflowError, OSError):
            return fallback
    return max(fallback, value) if math.isfinite(value) else fallback
