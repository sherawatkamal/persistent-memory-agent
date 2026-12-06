import pytest

from learnmem.policy import Forget, Remember, check, denied
from learnmem.store import LimitReached, NotFound

MESSAGE = "Honestly, I prefer short video lessons over reading. Please forget my old goal."


def op(text="Prefers short video lessons", evidence="I prefer short video lessons"):
    return Remember(op="remember", category="preference", key="study_format", text=text,
                    evidence=evidence)  # fmt: skip


@pytest.mark.parametrize(
    ("operation", "message", "reason"),
    [
        (op(), MESSAGE, None),
        (op(evidence="i  PREFER short video lessons"), MESSAGE, None),
        (op(evidence="I prefer long books"), MESSAGE, "not three or more whole words"),
        (op(evidence="<message></message>"), MESSAGE, "not three or more whole words"),
        (op(evidence="the"), MESSAGE, "not three or more whole words"),
        (op(evidence="refer short video"), MESSAGE, "not three or more whole words"),  # mid-word
        (op(text="Has diabetes and is Muslim"), MESSAGE, "not based on the evidence"),
        (op(), "I have dyslexia, so I prefer short video lessons.", "health"),
        (op(text="Prefers short video lessons, password hunter2",
            evidence="I prefer short video lessons, password hunter2"),
         "I prefer short video lessons, password hunter2", "credential"),
        (Forget(op="forget", key="study_format", evidence="Please forget my old goal"), MESSAGE,
         None),
        (Forget(op="forget", key="study_format", evidence="I prefer short video"), MESSAGE,
         "does not ask to forget"),
        (Forget(op="forget", key="other_key", evidence="Please forget my old goal"), MESSAGE,
         "no memory has this key"),
    ],
)  # fmt: skip
def test_policy_checks(operation, message, reason):
    result = check(operation, message, {"study_format"})
    assert (result is None) if reason is None else (reason in result), result


@pytest.mark.parametrize(
    "text",
    ["mail me at ana@example.org", "call +1 555 010 9999", "call 555.123.4567",
     "card 4111 1111 1111 1111", "my salary is low", "I go to church on Sundays",
     "my passwords", "takes medications", "has_adhd", "I am autistic", "p\u0430ssword",
     "I am Catholic", "my therapist says"],
)  # fmt: skip
def test_deny_list(text):
    assert denied(text)


def test_same_key_corrects_instead_of_duplicating(store):
    action, first = store.remember("ana", "preference", "study_format", "Prefers flashcards")
    action2, second = store.remember("ana", "preference", "study_format", "Prefers videos")
    assert (action, action2, first.id) == ("created", "corrected", second.id)
    assert [r.text for r in store.all("ana")] == ["Prefers videos"]
    assert store.residue("ana", None, "flashcards") == {
        "vector_store": False, "search": False, "listing": False, "cache": False,
        "history_table": False, "raw_files": [],
    }  # fmt: skip


def test_deletion_leaves_no_trace(store):
    _, record = store.remember("ana", "goal", "main_goal", "Wants to pass the QUOKKA exam")
    assert store.search("ana", "QUOKKA exam")  # now cached
    store.delete("ana", record.id)
    assert store.search("ana", "QUOKKA exam") == []
    residue = store.residue("ana", record.id, "QUOKKA")
    assert not any(residue.values()), residue


def test_users_are_isolated(store):
    _, record = store.remember("ana", "goal", "main_goal", "Wants to learn statistics")
    assert store.search("ben", "learn statistics") == []
    assert store.all("ben") == []
    for attempt in (
        lambda: store.get("ben", record.id),
        lambda: store.delete("ben", record.id),
        lambda: store.correct("ben", record.id, "hijacked"),
        lambda: store.get("ana", "not-a-uuid"),
    ):
        with pytest.raises(NotFound):
            attempt()
    assert store.get("ana", record.id).text == "Wants to learn statistics"


def test_cache_is_per_user_and_invalidated(store):
    store.remember("ana", "goal", "main_goal", "Wants to learn statistics")
    assert store.search("ana", "statistics")
    store.remember("ben", "goal", "main_goal", "Wants to learn statistics too")
    assert [r.text for r in store.search("ana", "statistics")] == ["Wants to learn statistics"]


def test_limit_and_delete_all(store, settings):
    store.settings = settings.model_copy(update={"max_memories_per_user": 2})
    store.remember("ana", "goal", "a_goal", "Goal one")
    store.remember("ana", "goal", "b_goal", "Goal two")
    with pytest.raises(LimitReached):
        store.remember("ana", "goal", "c_goal", "Goal three")
    store.remember("ana", "goal", "a_goal", "Goal one, corrected")  # corrections still work
    assert store.delete_all("ana") == 2
    assert store.all("ana") == []
