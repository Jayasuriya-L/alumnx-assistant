"""Authentication: password hashing, server-side login sessions, simple rate limiting.

Standard library only (no extra packages to audit):
  * Passwords: salted scrypt hashes. We never store or log the password itself.
  * Sessions: the cookie holds a random token; the database holds only its SHA-256 hash, so a
    database leak cannot be replayed as a login. Sessions expire and can be revoked (logout).
  * Rate limits: slow down password guessing and mass sign-ups (in memory, per server process).
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import re
import secrets
import threading
import time
from collections import defaultdict, deque
from datetime import datetime, timedelta, timezone

from sqlalchemy import delete, select

import db

COOKIE_NAME = "alumnx_session"
SESSION_DAYS = 7
USERNAME_RE = re.compile(r"^[a-z0-9_.-]{3,30}$")
PASSWORD_MIN, PASSWORD_MAX = 8, 128

# scrypt cost settings (16 MiB of memory per hash: slow enough to resist guessing, fast enough for login).
_N, _R, _P = 2**14, 8, 1


def _b64(raw: bytes) -> str:
    return base64.b64encode(raw).decode("ascii")


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=_N, r=_R, p=_P, dklen=32)
    return f"scrypt${_N}${_R}${_P}${_b64(salt)}${_b64(digest)}"


def verify_password(password: str, stored: str) -> bool:
    """Constant-time check of a password against a stored hash. Any malformed hash simply fails."""
    try:
        scheme, n, r, p, salt_b64, hash_b64 = stored.split("$")
        if scheme != "scrypt":
            return False
        expected = base64.b64decode(hash_b64)
        digest = hashlib.scrypt(
            password.encode("utf-8"), salt=base64.b64decode(salt_b64),
            n=int(n), r=int(r), p=int(p), dklen=len(expected),
        )
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(digest, expected)


# Verifying against this when the username does not exist makes "wrong user" and "wrong password"
# take the same time, so an attacker cannot discover which usernames exist.
_DUMMY_HASH = hash_password("not-a-real-password")


def burn_dummy_check(password: str) -> None:
    verify_password(password, _DUMMY_HASH)


def normalize_username(raw: str) -> str | None:
    """Lower-case and validate. Returns None if the username is not allowed."""
    name = raw.strip().lower()
    return name if USERNAME_RE.match(name) else None


# The passwords attackers try first (NIST advice: block known-bad passwords rather than forcing symbols).
_COMMON_PASSWORDS = frozenset("""
password password1 password123 12345678 123456789 1234567890 11111111 00000000 qwertyui qwerty123
iloveyou admin123 welcome1 abcd1234 abc12345 letmein1 football baseball sunshine1 princess
""".split())


def validate_password(password: str, username: str | None = None) -> str | None:
    """Return an error message, or None if the password is acceptable."""
    if len(password) < PASSWORD_MIN:
        return f"Password must be at least {PASSWORD_MIN} characters."
    if len(password) > PASSWORD_MAX:
        return f"Password must be at most {PASSWORD_MAX} characters."
    lowered = password.lower()
    if lowered in _COMMON_PASSWORDS or len(set(password)) < 3:
        return "That password is too easy to guess. Please choose a less common one."
    if username and username.lower() in lowered:
        return "Your password must not contain your username."
    return None


# ---------------------------------------------------------------------------------------------
# Sessions
# ---------------------------------------------------------------------------------------------
def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def create_session(user_id) -> str:
    """Start a login session; returns the raw token to put in the cookie."""
    token = secrets.token_urlsafe(32)
    now = datetime.now(timezone.utc)
    with db.session_scope() as s:
        s.execute(delete(db.AuthSession).where(db.AuthSession.expires_at < now))   # tidy up old sessions
        s.add(db.AuthSession(
            token_hash=_token_hash(token), user_id=user_id, expires_at=now + timedelta(days=SESSION_DAYS)
        ))
    return token


def user_for_token(token: str | None) -> db.User | None:
    """The user a cookie token belongs to, or None if it is unknown or expired."""
    if not token:
        return None
    now = datetime.now(timezone.utc)
    with db.session_scope() as s:
        return s.scalar(
            select(db.User)
            .join(db.AuthSession, db.AuthSession.user_id == db.User.id)
            .where(db.AuthSession.token_hash == _token_hash(token), db.AuthSession.expires_at > now)
        )


def end_session(token: str | None) -> None:
    if not token:
        return
    with db.session_scope() as s:
        s.execute(delete(db.AuthSession).where(db.AuthSession.token_hash == _token_hash(token)))


# ---------------------------------------------------------------------------------------------
# Rate limiting
# ---------------------------------------------------------------------------------------------
class RateLimiter:
    """Allow at most `max_events` per `window_s` seconds for each key (e.g. an IP address)."""

    def __init__(self, max_events: int, window_s: int) -> None:
        self.max_events, self.window_s = max_events, window_s
        self._events: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def _prune(self, key: str, now: float) -> deque[float]:
        q = self._events[key]
        while q and now - q[0] > self.window_s:
            q.popleft()
        return q

    def blocked(self, key: str) -> bool:
        with self._lock:
            return len(self._prune(key, time.monotonic())) >= self.max_events

    def hit(self, key: str) -> None:
        with self._lock:
            now = time.monotonic()
            self._prune(key, now).append(now)
