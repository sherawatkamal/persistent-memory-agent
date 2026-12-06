"""HTTP API. Identity comes only from a verified bearer token, never from a request body."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, ConfigDict, Field

from learnmem.agent import Agent, PolicyViolation, TurnResult
from learnmem.auth import AuthError, check_secret, issue_token, login, verify_token
from learnmem.config import Settings
from learnmem.db import Database, SessionNotFound
from learnmem.llm import LLMError, build_llm
from learnmem.store import MemoryRecord, MemoryStore, NotFound


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Credentials(Strict):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=256)


class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"  # noqa: S105 - the scheme name, not a secret
    expires_in: int


class ChatRequest(Strict):
    session_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    message: str = Field(min_length=1, max_length=2000)


class Correction(Strict):
    text: str = Field(min_length=3, max_length=200)


_bearer = HTTPBearer(auto_error=False)


def current_user(
    request: Request,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
) -> str:
    """The only source of identity: the subject of a valid token for an existing account."""
    if credentials is None:
        raise HTTPException(401, "missing token", {"WWW-Authenticate": "Bearer"})
    try:
        user_id = verify_token(request.app.state.secret, credentials.credentials)
    except AuthError as exc:
        raise HTTPException(401, str(exc), {"WWW-Authenticate": "Bearer"}) from exc
    if request.app.state.db.username(user_id) is None:
        raise HTTPException(401, "invalid or expired token", {"WWW-Authenticate": "Bearer"})
    return user_id


User = Annotated[str, Depends(current_user)]


def create_app(
    settings: Settings | None = None, store: MemoryStore | None = None, llm: object = None
) -> FastAPI:
    config = settings or Settings()
    secret = check_secret(config.jwt_secret.get_secret_value())
    db = Database(config.data_dir / "app.db", config.session_ttl_s)
    memories = store or MemoryStore(config)
    agent = Agent(memories, db, llm or build_llm(config), config)  # type: ignore[arg-type]

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield
        memories.close()

    app = FastAPI(title="Learning assistant with persistent memory", lifespan=lifespan)
    app.state.secret, app.state.db = secret, db

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "model": agent.llm.model}

    @app.post("/auth/token")
    def token(body: Credentials) -> Token:
        try:
            user_id = login(db, body.username, body.password)
        except AuthError as exc:
            raise HTTPException(401, str(exc)) from exc
        db.audit(user_id, "login")
        return Token(
            access_token=issue_token(secret, user_id, config.token_ttl_s),
            expires_in=config.token_ttl_s,
        )

    @app.get("/me")
    def me(user: User) -> dict[str, str | None]:
        return {"user_id": user, "username": db.username(user)}

    @app.post("/sessions", status_code=201)
    def start_session(user: User) -> dict[str, str]:
        return {"session_id": db.start_session(user)}

    @app.delete("/sessions/{session_id}", status_code=204)
    def end_session(session_id: str, user: User) -> None:
        try:
            db.end_session(user, session_id)
        except SessionNotFound as exc:
            raise HTTPException(404, "unknown session") from exc

    @app.post("/chat")
    def chat(body: ChatRequest, user: User) -> TurnResult:
        try:
            return agent.turn(user, body.session_id, body.message)
        except SessionNotFound as exc:
            raise HTTPException(404, "unknown or expired session") from exc
        except LLMError as exc:
            raise HTTPException(503, f"model unavailable: {exc}") from exc

    @app.get("/memories")
    def list_memories(user: User) -> list[MemoryRecord]:
        return memories.all(user)

    @app.patch("/memories/{memory_id}")
    def correct(memory_id: str, body: Correction, user: User) -> MemoryRecord:
        try:
            return agent.correct(user, memory_id, body.text)
        except NotFound as exc:
            raise HTTPException(404, "unknown memory") from exc
        except PolicyViolation as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.delete("/memories/{memory_id}", status_code=204)
    def delete(memory_id: str, user: User) -> None:
        try:
            agent.forget(user, memory_id)
        except NotFound as exc:
            raise HTTPException(404, "unknown memory") from exc

    @app.delete("/memories")
    def delete_all(user: User) -> dict[str, int]:
        return {"deleted": agent.forget_all(user)}

    @app.get("/audit")
    def audit(user: User) -> list[dict[str, object]]:
        return db.audit_log(user)

    return app
