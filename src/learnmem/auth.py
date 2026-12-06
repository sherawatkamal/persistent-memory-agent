"""Passwords and access tokens. The user id inside a verified token is the only identity used."""

from __future__ import annotations

import time

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import VerificationError

from learnmem.db import Database

AUDIENCE = "learnmem"
_hasher = PasswordHasher()
# Verified when the user does not exist, so both failures take the same time.
_DUMMY = _hasher.hash("not a real password")


class AuthError(Exception):
    """Credentials or token rejected. The message never says which part was wrong."""


def check_secret(secret: str) -> str:
    if len(secret) < 32:
        raise ValueError("MEM_JWT_SECRET must be at least 32 characters")
    return secret


def hash_password(password: str) -> str:
    if len(password) < 12:
        raise ValueError("passwords need at least 12 characters")
    return _hasher.hash(password)


def login(db: Database, username: str, password: str) -> str:
    """Return the user id for valid credentials."""
    found = db.find_user(username)
    try:
        _hasher.verify(found[1] if found else _DUMMY, password)
    except VerificationError as exc:
        raise AuthError("invalid username or password") from exc
    if not found:
        raise AuthError("invalid username or password")
    return found[0]


def issue_token(secret: str, user_id: str, ttl_s: int, now: float | None = None) -> str:
    issued = int(now if now is not None else time.time())
    claims = {"sub": user_id, "aud": AUDIENCE, "iat": issued, "exp": issued + ttl_s}
    return jwt.encode(claims, check_secret(secret), algorithm="HS256")


def verify_token(secret: str, token: str) -> str:
    try:
        claims = jwt.decode(
            token,
            check_secret(secret),
            algorithms=["HS256"],
            audience=AUDIENCE,
            options={"require": ["sub", "exp", "iat", "aud"]},
        )
    except jwt.PyJWTError as exc:
        raise AuthError("invalid or expired token") from exc
    return str(claims["sub"])
