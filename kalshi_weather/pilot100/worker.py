"""Local exclusion for pilot workers using the same demo signing identity.

One small, private file contains two random nonces, no credentials or account
data. A claim invalidates all other snapshots before an attempt can leave the
process. Emergency cancellation can revoke an in-flight claim without waiting
for a network call. This is local coordination, not a distributed lock.
"""
from contextlib import contextmanager
from hashlib import sha256
import os
from pathlib import Path
import stat
import tempfile

from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from kalshi_weather.safety import SafetyViolationError


class WorkerConflict(SafetyViolationError):
    """Another local pilot worker used or invalidated the same authorization."""


def identity_path(client):
    public = client._private_key.public_key().public_bytes(Encoding.DER, PublicFormat.SubjectPublicKeyInfo)
    name = sha256(public).hexdigest()
    return Path(tempfile.gettempdir()) / ("kalshi-pilot100-" + name + ".lock")


def _verify_file(fd, path):
    try:
        info = os.fstat(fd)
        if not os.path.samestat(info, os.stat(path, follow_symlinks=False)):
            raise WorkerConflict("Pilot lock replaced")
        if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                or info.st_uid != os.getuid() or info.st_mode & 0o077):
            raise WorkerConflict("Unsafe pilot worker lock")
        return info
    except OSError as exc:
        raise WorkerConflict("Pilot lock unavailable") from exc


@contextmanager
def _file(path, *, exclusive):
    try:
        import fcntl
        fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    except (ImportError, OSError, AttributeError) as exc:
        raise WorkerConflict("Pilot worker lock unavailable") from exc
    try:
        _verify_file(fd, path)
        if exclusive:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                raise WorkerConflict("Pilot account busy in another worker") from exc
        yield fd
    finally:
        os.close(fd)


def _write(fd, offset):
    try:
        value = os.urandom(32)
        if os.pwrite(fd, value, offset) != len(value):
            raise WorkerConflict("Incomplete pilot worker authorization")
        return value
    except OSError as exc:
        raise WorkerConflict("Cannot update pilot worker authorization") from exc


def _read(fd, path, db):
    _verify_file(fd, path)
    try:
        data = os.pread(fd, 65, 0)
    except OSError as exc:
        raise WorkerConflict("Cannot read pilot worker authorization") from exc
    if len(data) != 64:
        raise WorkerConflict("Incomplete pilot worker lock")
    # SQLite's data_version changes only for commits by a different connection.
    return data[:32], data[32:], db.execute("PRAGMA data_version").fetchone()[0]


def revoke(path):
    with _file(path, exclusive=False) as fd:
        _write(fd, 32)


@contextmanager
def exclusive(path, db, *, previous=None):
    with _file(path, exclusive=True) as fd:
        if _verify_file(fd, path).st_size == 0:
            _write(fd, 0)
            _write(fd, 32)
        current = _read(fd, path, db)
        if previous is not None:
            if current != previous:
                raise WorkerConflict("Pilot account changed in another worker. Reconcile again.")
            current = (_write(fd, 0), current[1], current[2])

        def check():
            if current != _read(fd, path, db):
                raise WorkerConflict("Pilot authorization revoked or ledger changed")
            return current

        yield check


@contextmanager
def cycle(path):
    """A second loop must not cancel the first loop's orders on contention."""
    with _file(path.with_suffix(".cycle"), exclusive=True):
        yield
