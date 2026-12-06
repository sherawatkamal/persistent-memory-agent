import time

import jwt
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from conftest import SECRET, Scripted
from learnmem.api import create_app
from learnmem.auth import hash_password, issue_token
from learnmem.cli import main
from learnmem.db import Database
from learnmem.llm import LLMError

PASSWORD = "correct horse battery"


@pytest.fixture
def client(settings, store):
    db = Database(settings.data_dir / "app.db", settings.session_ttl_s)
    ids = {name: db.create_user(name, hash_password(PASSWORD)) for name in ("ana", "ben")}
    with TestClient(create_app(settings, store)) as test_client:
        test_client.ids = ids
        yield test_client


def headers(client, name):
    body = {"username": name, "password": PASSWORD}
    token = client.post("/auth/token", json=body).json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def chat(client, auth, message, session=None):
    session = session or client.post("/sessions", headers=auth).json()["session_id"]
    body = {"session_id": session, "message": message}
    return client.post("/chat", headers=auth, json=body)


def test_memory_lifecycle_over_http(client):
    ana = headers(client, "ana")
    assert (
        chat(client, ana, "I prefer spaced repetition.").json()["changes"][0]["action"] == "created"
    )
    [record] = client.get("/memories", headers=ana).json()
    fixed = client.patch(f"/memories/{record['id']}", headers=ana, json={"text": "Prefers quizzes"})
    assert fixed.json()["text"] == "Prefers quizzes"
    assert client.delete(f"/memories/{record['id']}", headers=ana).status_code == 204
    assert client.get("/memories", headers=ana).json() == []
    events = [e["event"] for e in client.get("/audit", headers=ana).json()]
    assert events == ["login", "memory_created", "memory_corrected", "memory_deleted"]
    assert "quizzes" not in str(client.get("/audit", headers=ana).json())


def test_another_user_cannot_reach_a_memory(client):
    ana, ben = headers(client, "ana"), headers(client, "ben")
    chat(client, ana, "I prefer spaced repetition.")
    memory_id = client.get("/memories", headers=ana).json()[0]["id"]
    assert client.get("/memories", headers=ben).json() == []
    assert (
        client.patch(f"/memories/{memory_id}", headers=ben, json={"text": "xxx"}).status_code == 404
    )
    assert client.delete(f"/memories/{memory_id}", headers=ben).status_code == 404
    assert client.delete("/memories", headers=ben).json() == {"deleted": 0}
    used = chat(client, ben, "Tell me about spaced repetition").json()["used"]
    assert used == []
    assert len(client.get("/memories", headers=ana).json()) == 1


def test_identity_cannot_be_supplied_in_a_request(client):
    ana = headers(client, "ana")
    session = client.post("/sessions", headers=ana).json()["session_id"]
    body = {"session_id": session, "message": "hi", "user_id": client.ids["ben"]}
    assert client.post("/chat", headers=ana, json=body).status_code == 422
    ben = headers(client, "ben")
    assert chat(client, ben, "hi", session).status_code == 404  # ana's session


@pytest.mark.parametrize(
    "token",
    [
        None,
        "not-a-token",
        lambda ids: issue_token(SECRET, ids["ana"], 60, now=time.time() - 120),  # expired
        lambda ids: issue_token("another-secret-" + "y" * 32, ids["ana"], 60),
        lambda ids: jwt.encode({"sub": ids["ana"], "aud": "learnmem"}, SECRET, "HS256"),
        lambda ids: jwt.encode(
            {"sub": ids["ana"], "aud": "learnmem", "iat": 0, "exp": 2**40}, None, "none"
        ),
        lambda ids: issue_token(SECRET, "deleted-user", 60),
    ],
)
def test_invalid_tokens_are_rejected(client, token):
    value = token(client.ids) if callable(token) else token
    auth = {"Authorization": f"Bearer {value}"} if value else {}
    assert client.get("/memories", headers=auth).status_code == 401


def test_login_failures_look_the_same(client):
    wrong = client.post("/auth/token", json={"username": "ana", "password": "nope"})
    unknown = client.post("/auth/token", json={"username": "zed", "password": "nope"})
    assert wrong.status_code == unknown.status_code == 401
    assert wrong.json() == unknown.json()


def test_model_outage_is_503(settings, store):
    db = Database(settings.data_dir / "app.db", settings.session_ttl_s)
    db.create_user("ana", hash_password(PASSWORD))
    llm = Scripted({"operations": []}, LLMError("down"))
    with TestClient(create_app(settings, store, llm)) as client:
        assert chat(client, headers(client, "ana"), "hi").status_code == 503


def test_short_secret_is_refused(settings):
    with pytest.raises(ValueError, match="32 characters"):
        create_app(settings.model_copy(update={"jwt_secret": SecretStr("short")}))


def test_cli_creates_accounts(settings, monkeypatch, capsys):
    import learnmem.cli

    monkeypatch.setattr(learnmem.cli, "Settings", lambda: settings)
    monkeypatch.setattr(learnmem.cli.getpass, "getpass", lambda _: "a long password 1")
    assert main(["add-user", "dana"]) == 0
    assert main(["seed-demo"]) == 0
    assert capsys.readouterr().out.count("\n") == 3
    assert main(["add-user", "ana"]) == 1  # exists
