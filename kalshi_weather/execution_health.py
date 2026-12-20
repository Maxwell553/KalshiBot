"""Local, account-free status for the live chart and the production scheduler."""
import json
import logging
import os
import tempfile
import time

logger = logging.getLogger(__name__)


def status_path(db):
    return db.with_suffix(".execution.json")


class ExecutionHealth:
    def __init__(self, db):
        self.path = status_path(db)
        self.state = dict(pid=os.getpid(), phase="starting", last_scan=None,
                          markets=0, misses=0, reason=None, next_scan=None,
                          reconciled=None, fill_stream=False, pending=False)

    def publish(self, phase, **fields):
        self.state.update(phase=phase, heartbeat=time.time(), **fields)
        tmp = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", dir=self.path.parent, delete=False) as f:
                tmp = f.name
                json.dump(self.state, f, allow_nan=False)
            os.replace(tmp, self.path)
        except OSError as exc:
            logger.warning("Cannot publish execution health (%s)", type(exc).__name__)
        finally:
            if tmp:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass

    def finish(self, markets, reason):
        if markets:
            self.state.update(last_scan=time.time(), markets=markets)
        self.state.update(reason=reason, misses=self.state["misses"] + 1 if reason else 0)

    def delay(self, normal, elapsed, transient):
        if transient:
            return min(normal, 15 * 2 ** min(3, max(0, self.state["misses"] - 1)))
        return max(5., normal - elapsed)


def read_execution(db):
    """Require both recent main-thread progress and a live process."""
    try:
        state = json.loads(status_path(db).read_text())
        pid = state["pid"]
        if type(pid) is not int or pid <= 0:
            raise ValueError
        os.kill(pid, 0)
        age = time.time() - state["heartbeat"]
        phase = state["phase"]
        if not 0 <= age <= (90 if phase in ("scanning", "syncing") else 20):
            phase = "stale"
        return {**{k: state[k] for k in (
            "heartbeat", "last_scan", "markets", "misses", "reason", "next_scan",
            "reconciled", "fill_stream", "pending")}, "phase": phase}
    except ProcessLookupError:
        return {"phase": "stopped"}
    except (OSError, KeyError, TypeError, ValueError, OverflowError):
        return {"phase": "unknown"}
