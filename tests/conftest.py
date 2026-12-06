from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from learnmem.agent import Agent
from learnmem.config import Settings
from learnmem.db import Database
from learnmem.llm import LLMResponse, MockLLM
from learnmem.store import MemoryStore

SECRET = "test-secret-" + "x" * 32


class Scripted:
    """Plays back replies in order; exceptions in the script are raised."""

    model = "scripted"

    def __init__(self, *script: Any) -> None:
        self.script = list(script)
        self.prompts: list[tuple[str, str]] = []

    def complete(self, system: str, user: str, schema: Any) -> LLMResponse:
        self.prompts.append((system, user))
        reply = self.script.pop(0) if self.script else "ok"
        if isinstance(reply, BaseException):
            raise reply
        return LLMResponse(text=reply if isinstance(reply, str) else json.dumps(reply),
                           input_tokens=3, output_tokens=2)  # fmt: skip


def remember(key: str, text: str, evidence: str, category: str = "preference") -> dict[str, Any]:
    return {"op": "remember", "category": category, "key": key, "text": text, "evidence": evidence}


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None, data_dir=tmp_path / "data", embedder="hashing", min_score=0.2,
        jwt_secret=SECRET,
    )  # fmt: skip


@pytest.fixture
def store(settings: Settings):
    memory_store = MemoryStore(settings)
    yield memory_store
    memory_store.close()


@pytest.fixture
def db(settings: Settings) -> Database:
    return Database(settings.data_dir / "app.db", settings.session_ttl_s)


@pytest.fixture
def agent(store: MemoryStore, db: Database, settings: Settings):
    def build(llm: Any = None) -> Agent:
        return Agent(store, db, llm or MockLLM(), settings)

    return build
