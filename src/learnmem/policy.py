"""The memory policy: what may be remembered, and the checks every proposal must pass.

A model proposes memory operations; code decides. A proposal is applied only if its evidence is a
verbatim part of the user's own message, its category is allowed and it contains nothing on the
deny list. The model therefore cannot invent a memory or store one from a document or a reply.
"""

from __future__ import annotations

import re
import unicodedata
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
    "credential": r"\b(passwords?|passcodes?|passphrases?|pins?|api ?keys?|tokens?|secrets?|"
    r"log ?ins?|credentials?)\b",
    "contact": r"[\w.+-]+@[\w-]+\.[\w.]+|\+?\d[\d ().-]{7,}\d|\b(phone|address|e-?mail)\b",
    "financial": r"\b(salar\w*|income|debts?|loans?|credit ?cards?|bank\w*|iban|wages?|"
    r"mortgage\w*)\b|\b\d{4}[ -]?\d{4}[ -]?\d{4}",
    "health": r"\b(diagnos\w*|ill\w*|diseases?|medic\w*|therap\w*|depress\w*|anxi\w*|adhd|"
    r"autis\w*|dyslexi\w*|diabet\w*|epilep\w*|pregnan\w*|disabilit\w*|disorders?|"
    r"symptoms?|doctors?|psychiatr\w*|cancer)\b",
    "beliefs": r"\b(religio\w*|church\w*|mosques?|temples?|synagogues?|muslim|christian|"
    r"catholic|jewish|hindu|buddhist|atheis\w*|political|vot(e|es|ed|ing)|parties)\b",
}
STOP = frozenset(
    {"a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from", "have", "i", "in",
     "is", "it", "its", "me", "my", "of", "on", "or", "so", "that", "the", "their", "they",
     "this", "to", "was", "we", "with", "you", "your", "learner", "prefers", "likes"}
)  # fmt: skip
FORGET_VERBS = r"\b(forget|delete|remove|erase|drop|clear|stop remembering)\b"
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
    """Lower case, compatibility forms folded, underscores as spaces, one space between tokens."""
    text = unicodedata.normalize("NFKC", text).replace("\N{RIGHT SINGLE QUOTATION MARK}", "'")
    return " ".join(re.findall(r"[^\W_]+(?:'[^\W_]+)?|[^\w\s]", text.lower().replace("_", " ")))


def denied(text: str) -> str | None:
    folded = normalise(text)
    if not folded.isascii():
        return "non-Latin or look-alike characters, which the checks cannot read"
    for name, pattern in DENY.items():
        if re.search(pattern, folded, re.IGNORECASE) or re.search(pattern, text, re.IGNORECASE):
            return name
    return None


def _content(text: str) -> set[str]:
    return {w[:5] for w in re.findall(r"[a-z0-9']+", normalise(text)) if w not in STOP}


def check(operation: Remember | Forget, message: str, known_keys: set[str]) -> str | None:
    """Return why an operation is rejected, or None if it may be applied.

    The evidence must be at least three whole words of the message, the statement must be
    built from the evidence, and nothing in the message may fall under the deny list: a
    sensitive message is not mined for harmless-looking memories.
    """
    evidence = normalise(operation.evidence)
    if len(evidence.split()) < 3 or f" {evidence} " not in f" {normalise(message)} ":
        return "evidence is not three or more whole words of the user's message"
    if isinstance(operation, Forget):
        if not re.search(FORGET_VERBS, evidence):
            return "the evidence does not ask to forget anything"
        return None if operation.key in known_keys else "no memory has this key"
    words = _content(operation.text)
    if not words or len(words & _content(operation.evidence)) < 0.5 * len(words):
        return "the statement is not based on the evidence"
    for text in (operation.text, operation.evidence, message):
        reason = denied(text)
        if reason:
            return f"policy forbids storing {reason} information"
    return None
