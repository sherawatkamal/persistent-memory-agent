import pytest

from conftest import Scripted, remember
from learnmem.db import SessionNotFound
from learnmem.llm import LLMError


@pytest.fixture
def session(db):
    def start(user="ana"):
        if db.username(user) is None:
            db.connection.execute("INSERT INTO users VALUES (?, ?, 'x')", (user, user))
        return db.start_session(user)

    return start


def test_preference_is_recalled_corrected_and_forgotten(agent, session):
    bot = agent()
    first = bot.turn("ana", session(), "I prefer worked examples with code.")
    assert [c.action for c in first.changes] == ["created"]
    later = bot.turn("ana", session(), "Can you explain worked examples of recursion?")
    assert [m.text for m in later.used] == ["I prefer worked examples with code"]
    assert "worked examples with code" in later.answer
    fix = bot.turn("ana", session(), "Actually I prefer diagrams.")
    assert [c.action for c in fix.changes] == ["corrected"]
    assert [m.text for m in bot.store.all("ana")] == ["I prefer diagrams"]
    gone = bot.turn("ana", session(), "Please forget my diagrams preference.")
    assert [c.action for c in gone.changes] == ["deleted"]
    assert bot.store.all("ana") == []
    assert bot.db.audit_log("ana")[-1]["event"] == "memory_deleted"
    residue = bot.store.residue("ana", None, "I prefer diagrams")
    assert not any(residue.values()), residue  # including the conversation in app.db


def test_small_talk_creates_no_memory(agent, session):
    bot = agent()
    result = bot.turn("ana", session(), "What is a p-value? Thanks, nice weather today.")
    assert (result.changes, bot.store.all("ana")) == ([], [])


def test_invented_and_forbidden_memories_are_rejected(agent, session):
    llm = Scripted(
        {"operations": [
            remember("hobby", "Loves chess", "I love chess"),
            remember("health", "Has ADHD", "I have ADHD"),
        ]},
        "answer",
    )  # fmt: skip
    result = agent(llm).turn("ana", session(), "I have ADHD, so keep it short.")
    assert [r.reason[:20] for r in result.rejected] == [
        "evidence is not thre", "policy forbids stori"]  # fmt: skip
    assert result.changes == []


def test_extraction_failure_does_not_block_the_answer(agent, session):
    result = agent(Scripted("not json", "Here is the answer")).turn("ana", session(), "Hi there")
    assert result.answer == "Here is the answer"
    assert "no JSON" in result.extraction_error


def test_model_failure_and_call_limit(agent, session, settings):
    with pytest.raises(LLMError):
        agent(Scripted({"operations": []}, LLMError("down"))).turn("ana", session(), "Hi")
    bot = agent(Scripted({"operations": []}, "a"))
    bot.settings = settings.model_copy(update={"max_model_calls_per_turn": 2})
    assert bot.turn("ana", session(), "Hi").model_calls == 2


def test_standing_profile_is_used_even_when_not_similar(store):
    store.remember("ana", "preference", "study_format", "Prefers short videos")
    store.remember("ana", "level", "algebra_level", "Beginner in linear algebra")
    store.remember("ana", "schedule", "study_time", "Studies on Sunday evenings")
    texts = [r.text for r in store.context("ana", "Explain linear algebra eigenvalues")]
    assert texts == ["Prefers short videos", "Beginner in linear algebra"]


def test_apostrophes_reach_the_extractor_unchanged(agent, session):
    assert agent().turn("ana", session(), "I'm a beginner in algebra.").changes


def test_memories_reach_the_prompt_as_escaped_data(agent, session, store):
    store.remember("ana", "preference", "study_format", "Prefers <b>bold</b> examples")
    llm = Scripted({"operations": []}, "ok")
    agent(llm).turn("ana", session(), "Give me bold examples")
    assert "&lt;b&gt;bold&lt;/b&gt;" in llm.prompts[1][1]


def test_sessions_belong_to_one_user_and_end(agent, session, db):
    bot = agent()
    session("ben")
    anas = session("ana")
    with pytest.raises(SessionNotFound):
        bot.turn("ben", anas, "hello")
    bot.turn("ana", anas, "hello")
    assert db.recent_turns(anas, 5)[0] == ("learner", "hello")
    db.end_session("ana", anas)
    assert db.recent_turns(anas, 5) == []
    with pytest.raises(SessionNotFound):
        bot.turn("ana", anas, "hello again")


def test_sessions_expire(db, session):
    session("ana")
    now = [0.0]
    db.clock = lambda: now[0]
    old = db.start_session("ana")
    db.add_turns(old, ("learner", "secret plan"))
    now[0] = db.ttl + 1
    db.start_session("ana")
    with pytest.raises(SessionNotFound):
        db.check_session("ana", old)
    assert db.recent_turns(old, 5) == []


def test_one_malformed_operation_does_not_void_the_others(agent, session):
    llm = Scripted(
        {"operations": [
            {"op": "forget", "key": "study_format"},  # no evidence
            remember("study_format", "Prefers diagrams", "<message>I prefer diagrams"),
        ]},
        "ok",
    )  # fmt: skip
    result = agent(llm).turn("ana", session(), "I prefer diagrams now.")
    assert [c.action for c in result.changes] == ["created"]
    assert result.rejected[0].reason.startswith("malformed: evidence")


def test_dashboard_corrections_follow_the_deny_list(agent, store):
    from learnmem.agent import PolicyViolation

    _, record = store.remember("ana", "goal", "main_goal", "Learn statistics")
    with pytest.raises(PolicyViolation, match="credential"):
        agent().correct("ana", record.id, "Password is hunter2")


def test_forget_after_a_dashboard_delete_is_not_an_error(agent, session, store):
    bot = agent()
    bot.turn("ana", session(), "I prefer diagrams.")
    original = store.delete
    store.delete = lambda user, memory_id: (original(user, memory_id), original(user, memory_id))
    result = bot.turn("ana", session(), "Please forget my diagrams preference.")
    assert [c.action for c in result.changes] == ["deleted"]


def test_entity_linking_is_refused(monkeypatch, settings):
    import importlib.util

    from learnmem.store import MemoryStore

    real = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *a: object() if name == "spacy" else real(name, *a),
    )
    with pytest.raises(RuntimeError, match="spaCy"):
        MemoryStore(settings.model_copy(update={"data_dir": settings.data_dir / "other"}))


def test_expired_transcripts_are_erased_without_a_new_session(db, session):
    now = [0.0]
    db.clock = lambda: now[0]
    old = session("ana")
    db.add_turns(old, ("learner", "secret plan"))
    now[0] = db.ttl + 1
    with pytest.raises(SessionNotFound):
        db.check_session("ana", old)
    assert db.recent_turns(old, 5) == []
