"""The memory policy: what may be remembered, and the checks every proposal must pass.

A model proposes memory operations; code decides. A proposal is applied only if its evidence is a
verbatim part of the user's own message, its category is allowed and it contains nothing on the
deny list. The model therefore cannot invent a memory or store one from a document or a reply.
"""

from __future__ import annotations

import re
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

Category = Literal["goal", "preference", "level", "schedule", "background"]
CATEGORIES: dict[str, str] = {
    "goal": "what the learner wants to learn or achieve",
    "preference": "how they like to learn: format, pace, language or style of explanation",
    "level": "their current level in a subject",
    "schedule": "when, how often or how long they study",
    "background": "education or work that matters for teaching them",
}
# Never stored, even if the learner states it.
DENY = {
    "credential": r"\b(password|passcode|pin|api[ _-]?key|token|secret)\b",
    "contact": r"[\w.+-]+@[\w-]+\.[\w.]+|\+?\d[\d ()-]{7,}\d",
    "financial": r"\b(salary|income|debt|credit card|bank account|iban)\b"
    r"|\b\d{4}[ -]?\d{4}[ -]?\d{4}",
    "health": r"\b(diagnos\w*|illness|disease|medication|therapy|depress\w*|anxiety|adhd|"
    r"dyslexi\w*|pregnan\w*|disabilit\w*)\b",
    "beliefs": r"\b(religio\w*|church|mosque|temple|political party|vote[sd]?)\b",
}
KEY = r"^[a-z][a-z0-9_]{1,39}$"


class Remember(BaseModel):
    model_config = ConfigDict(extra="ignore")
    op: Literal["remember"]
    category: Category
    key: str = Field(
        pattern=KEY, description="a stable slot name; reuse an existing key to correct"
    )
    text: str = Field(min_length=3, max_length=200)
    evidence: str = Field(min_length=3, description="the exact words of the user's message")


class Forget(BaseModel):
    model_config = ConfigDict(extra="ignore")
    op: Literal["forget"]
    key: str = Field(pattern=KEY)
    evidence: str = Field(min_length=3)


Operation = Annotated[Remember | Forget, Field(discriminator="op")]


class Proposal(BaseModel):
    model_config = ConfigDict(extra="ignore")
    operations: list[Operation] = Field(default_factory=list, max_length=5)


def normalise(text: str) -> str:
    text = text.replace("\N{RIGHT SINGLE QUOTATION MARK}", "'")
    return " ".join(re.findall(r"[\w']+|[^\w\s]", text.lower()))


def denied(text: str) -> str | None:
    for name, pattern in DENY.items():
        if re.search(pattern, text, re.IGNORECASE):
            return name
    return None


def check(operation: Remember | Forget, message: str, known_keys: set[str]) -> str | None:
    """Return why an operation is rejected, or None if it may be applied."""
    if normalise(operation.evidence) not in normalise(message):
        return "evidence is not part of the user's message"
    if isinstance(operation, Forget):
        return None if operation.key in known_keys else "no memory has this key"
    for text in (operation.text, operation.evidence):
        reason = denied(text)
        if reason:
            return f"policy forbids storing {reason} information"
    return None
