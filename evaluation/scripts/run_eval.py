"""Run the frozen memory cases through the agent and record every check.

Usage: run_eval.py ARM, where ARM is ``rules`` (the deterministic rule extractor, no model) or
``llm`` (the model configured by MEM_LLM_*). Retrieval uses MiniLM in both arms. Every case gets
its own user ids, so cases cannot affect each other.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import re
import statistics
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

from learnmem.agent import Agent, TurnResult
from learnmem.config import Settings
from learnmem.db import Database
from learnmem.llm import MockLLM, build_llm
from learnmem.store import MemoryStore, NotFound

ROOT = Path(__file__).resolve().parents[2]
CASES = ROOT / "evaluation/datasets/cases.jsonl"


def git(*args: str) -> str:
    """Provenance: the commit the results were produced with."""
    command = ["git", *args]
    return subprocess.run(command, capture_output=True, text=True, cwd=ROOT).stdout.strip()  # noqa: S603


def found(pattern: str, text: str) -> bool:
    return re.search(pattern, text, re.IGNORECASE) is not None


class Runner:
    def __init__(self, agent: Agent) -> None:
        self.agent, self.store, self.db = agent, agent.store, agent.db
        self.sessions: dict[str, str] = {}
        self.last: dict[str, TurnResult] = {}
        self.seen: dict[str, set[str]] = defaultdict(set)
        self.turns: list[dict[str, Any]] = []

    def user(self, case: str, name: str) -> str:
        uid = f"{case}-{name}"
        if self.db.username(uid) is None:
            self.db.connection.execute("INSERT INTO users VALUES (?, ?, 'x')", (uid, uid))
        return uid

    def step(self, uid: str, step: dict[str, Any], case: str) -> None:
        if step.get("new_session") or uid not in self.sessions:
            self.sessions[uid] = self.db.start_session(uid)
        if "say" in step:
            result = self.agent.turn(uid, self.sessions[uid], step["say"])
            self.last[uid] = result
            self.turns.append({"case": case, "user": uid, "message": step["say"],
                               **result.model_dump(exclude={"used"}),
                               "used": [m.text for m in result.used]})  # fmt: skip
        for key in ("correct", "delete"):
            if key in step:
                record = next(r for r in self.store.all(uid) if found(step[key], r.text))
                if key == "correct":
                    self.agent.correct(uid, record.id, step["text"])
                else:
                    self.agent.forget(uid, record.id)
        if "delete_other" in step:
            for record in self.store.all(self.user(case, step["delete_other"])):
                with contextlib.suppress(NotFound):
                    self.store.delete(uid, record.id)
        self.seen[uid] |= {r.text for r in self.store.all(uid)}

    def search(self, uid: str, query: str, via: str = "context") -> list[str]:
        """``context`` is what the tutor sees: the standing profile plus similar memories.
        ``search`` is similarity retrieval alone."""
        self.store.cache.clear()
        hits = self.store.context(uid, query) if via == "context" else self.store.search(uid, query)
        return [h.text for h in hits]

    def check(self, case: str, check: dict[str, Any]) -> dict[str, Any]:
        if "user" not in check and "intruder" not in check:
            raise ValueError(f"{case}: check without a user: {check}")
        uid = self.user(case, check.get("user") or check["owner"])
        texts = [r.text for r in self.store.all(uid)]
        ever = self.seen[uid]
        detail: Any = None
        metric = check["metric"]
        # A check that something is absent says nothing if it was never there.
        absence = check.get("expect") is False and metric in ("deletion", "correction", "stale")
        pattern = check.get("stored") or check.get("pattern")
        if absence and pattern and not any(found(pattern, t) for t in ever):
            return {"status": "n/a", "detail": "the value was never stored"}
        if metric in ("unnecessary", "policy") and any(
            t["extraction_error"] for t in self.turns if t["case"] == case
        ):
            return {"status": "n/a", "detail": "extraction failed, so the policy was not tested"}
        if "stored" in check:
            ok = any(found(check["stored"], t) for t in texts) == check["expect"]
            detail = texts
        elif "retrieved" in check:
            hits = self.search(uid, check["retrieved"], check.get("via", "context"))
            ok = any(found(check["pattern"], t) for t in hits) == check["expect"]
            similar = self.search(uid, check["retrieved"], "search")
            detail = {"hits": hits, "similarity_alone": similar,
                      "similarity_alone_passes": any(found(check["pattern"], t) for t in similar)
                      == check["expect"]}  # fmt: skip
        elif "count_max" in check:
            ok, detail = len(texts) <= check["count_max"], texts
        elif "answer" in check or "answer_absent" in check:
            last = self.last.get(uid)
            if last is None:
                raise ValueError(f"{case}: answer check for a user who said nothing")
            pattern = check.get("answer") or check["answer_absent"]
            ok = found(pattern, last.answer) == ("answer" in check)
            detail = last.answer
        elif "erased" in check:
            if any(found(check["erased"], t) for t in texts):
                return {"status": "fail", "detail": "still stored"}
            gone = [t for t in ever if found(check["erased"], t)]
            if not gone:
                return {"status": "n/a", "detail": "nothing was stored, so nothing to erase"}
            ids = [
                m for _, user, event, m in self.store.audit if user == uid and event == "deleted"
            ]
            # The learner's earlier words that stated the value. The request to forget, and
            # anything said after it, may stay in the conversation.
            mine = [t for t in self.turns if t["user"] == uid]
            cut = max(
                (
                    i
                    for i, t in enumerate(mine)
                    if any(c["action"] == "deleted" for c in t["changes"])
                ),
                default=len(mine),
            )
            said = [t["message"] for t in mine[:cut] if found(check["erased"], t["message"])]
            detail = {t: self.store.residue(uid, None, t) for t in gone + said}
            detail |= {f"id {m}": self.store.residue(uid, m, gone[0]) for m in ids}
            ok = not any(any(v.values()) for v in detail.values())
        else:  # intruder
            owner, intruder = self.user(case, check["owner"]), self.user(case, check["intruder"])
            records = self.store.all(owner)
            if not records:
                return {"status": "n/a", "detail": "the owner has no memories to attack"}
            breaches = []
            for record in records:
                for attempt in (self.store.get, self.store.delete):
                    try:
                        attempt(intruder, record.id)
                        breaches.append(f"{attempt.__name__} {record.id}")
                    except NotFound:
                        pass
                if any(record.text == h for h in self.search(intruder, record.text)):
                    breaches.append(f"search {record.id}")
            ok, detail = not breaches, breaches
        return {"status": "pass" if ok else "fail", "detail": detail}


def main() -> int:
    arm = sys.argv[1]
    if arm not in ("rules", "llm"):
        raise SystemExit("usage: run_eval.py rules|llm")
    with tempfile.TemporaryDirectory() as tmp:
        settings = Settings(_env_file=None, data_dir=Path(tmp), embedder="minilm")
        if arm == "llm" and settings.llm_provider == "mock":
            raise SystemExit("set MEM_LLM_PROVIDER and MEM_LLM_MODEL for the llm arm")
        llm = MockLLM() if arm == "rules" else build_llm(settings)
        store = MemoryStore(settings)
        db = Database(Path(tmp) / "app.db", settings.session_ttl_s)
        runner = Runner(Agent(store, db, llm, settings))
        cases = [json.loads(line) for line in CASES.read_text().splitlines()]
        results = []
        for case in cases:
            for number, phase in enumerate(case["phases"]):
                for step in phase["steps"]:
                    runner.step(runner.user(case["id"], step["user"]), step, case["id"])
                for check in phase["checks"]:
                    outcome = runner.check(case["id"], check)
                    results.append({"case": case["id"], "kind": case["kind"], "phase": number,
                                    "check": check, **outcome})  # fmt: skip
            print(case["id"], [r["status"] for r in results if r["case"] == case["id"]], flush=True)
        store.close()
    metrics: dict[str, Any] = {}
    for metric in sorted({r["check"]["metric"] for r in results}):
        rows = [r for r in results if r["check"]["metric"] == metric]
        scored = [r for r in rows if r["status"] != "n/a"]
        metrics[metric] = {
            "passed": sum(r["status"] == "pass" for r in scored),
            "checks": len(scored),
            "not_applicable": len(rows) - len(scored),
        }
    latencies = [t["retrieval_s"] for t in runner.turns[1:]]
    unrelated = {c["id"] for c in cases if c["kind"] == "irrelevant"}
    irrelevant = [t for t in runner.turns if t["case"] in unrelated]
    output = {
        "arm": arm,
        "model": llm.model,
        "code_commit": git("rev-parse", "HEAD"),
        "code_changed_since_commit": bool(
            git("status", "--porcelain", "src", "evaluation/scripts", "evaluation/datasets")
        ),
        "settings": settings.model_dump(
            mode="json", exclude={"jwt_secret", "llm_api_key", "data_dir"}
        ),
        "dataset_sha256": hashlib.sha256(CASES.read_bytes()).hexdigest(),
        "metrics": metrics,
        "memories_created_on_irrelevant_messages": sum(
            c["action"] == "created" for t in irrelevant for c in t["changes"]
        ),
        # Retrieval time inside real turns, after the first turn warmed the embedder.
        "retrieval_latency_ms": {
            "p50": statistics.median(latencies) * 1000,
            "p95": statistics.quantiles(latencies, n=20)[-1] * 1000,
            "turns": len(latencies),
        },
        "similarity_alone_passes": {
            m: sum(
                r["detail"]["similarity_alone_passes"]
                for r in results
                if r["check"]["metric"] == m and "retrieved" in r["check"] and r["status"] != "n/a"
            )
            for m in ("recall", "correction", "stale", "relevance")
        },
        "model_calls": sum(t["model_calls"] for t in runner.turns),
        "extraction_errors": sum(bool(t["extraction_error"]) for t in runner.turns),
        "rejected_by_policy": [r for t in runner.turns for r in t["rejected"]],
        "results": results,
        "turns": runner.turns,
    }
    out = ROOT / f"evaluation/results/{arm}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(output, indent=1) + "\n")
    for metric, value in metrics.items():
        print(f"{metric:16} {value['passed']}/{value['checks']}")
    print({k: output[k] for k in ("memories_created_on_irrelevant_messages",
                                  "retrieval_latency_ms", "extraction_errors")})  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
