"""Demonstration interface. It is a client of the HTTP API and holds only an access token."""

from __future__ import annotations

import os
import re
from typing import Any

import httpx
import streamlit as st

API = os.environ.get("MEM_API_URL", "http://127.0.0.1:8000")
st.set_page_config(page_title="Learning Assistant Memory", layout="wide")


def plain(text: str) -> str:
    """Model and user text must not become links, images or formatting."""
    return re.sub(r"([\\`*_{}\[\]()#+!|<>~$:-])", r"\\\1", " ".join(text.split()))


def call(method: str, path: str, **kwargs: Any) -> Any:
    headers = {"Authorization": f"Bearer {st.session_state.get('token', '')}"}
    response = httpx.request(method, API + path, headers=headers, timeout=180, **kwargs)
    if response.status_code == 401 and "token" in st.session_state:
        st.session_state.clear()
        st.rerun()
    if response.is_error:
        st.error(response.json().get("detail", response.text))
        st.stop()
    return response.json() if response.content else None


if "token" not in st.session_state:
    st.title("Learning assistant")
    with st.form("login"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        if st.form_submit_button("Sign in"):
            response = httpx.post(API + "/auth/token", json={"username": username,
                                                             "password": password})  # fmt: skip
            if response.is_success:
                st.session_state.update(token=response.json()["access_token"], user=username)
                st.session_state["session"] = call("POST", "/sessions")["session_id"]
                st.session_state["log"] = []
                st.rerun()
            st.error("Invalid username or password")
    st.stop()

with st.sidebar:
    st.write(f"Signed in as **{plain(st.session_state['user'])}**")
    st.caption(f"Model: {call('GET', '/health')['model']}")
    if st.button("New session"):
        call("DELETE", f"/sessions/{st.session_state['session']}")
        st.session_state.update(session=call("POST", "/sessions")["session_id"], log=[])
        st.rerun()
    if st.button("Switch user"):
        st.session_state.clear()
        st.rerun()

chat, dashboard, audit = st.tabs(["Chat", "Memory dashboard", "Audit log"])
with chat:
    for entry in st.session_state["log"]:
        with st.chat_message("user"):
            st.markdown(plain(entry["message"]))
        with st.chat_message("assistant"):
            st.markdown(plain(entry["answer"]))
            used = ", ".join(plain(m["text"]) for m in entry["used"]) or "none"
            st.caption(f"Memories used: {used}")
            for change in entry["changes"]:
                st.caption(f"Memory {change['action']}: {plain(change['text'] or change['key'])}")
            for item in entry["rejected"]:
                st.caption(f"Not stored ({plain(item['reason'])})")
    message = st.chat_input("Ask a question or tell the assistant about yourself")
    if message:
        body = {"session_id": st.session_state["session"], "message": message}
        st.session_state["log"].append({"message": message, **call("POST", "/chat", json=body)})
        st.rerun()

with dashboard:
    records = call("GET", "/memories")
    st.write(f"{len(records)} memories. Only you can see them.")
    for record in records:
        with st.container(border=True):
            st.markdown(f"**{plain(record['category'])}** · `{record['key']}`")
            text = st.text_input("Text", record["text"], key=f"t{record['id']}")
            left, right = st.columns(2)
            if left.button("Save correction", key=f"c{record['id']}") and text != record["text"]:
                call("PATCH", f"/memories/{record['id']}", json={"text": text})
                st.rerun()
            if right.button("Delete", key=f"d{record['id']}"):
                call("DELETE", f"/memories/{record['id']}")
                st.rerun()
    if records and st.button("Delete all my memories", type="primary"):
        call("DELETE", "/memories")
        st.rerun()

with audit:
    st.dataframe(call("GET", "/audit"), hide_index=True)
