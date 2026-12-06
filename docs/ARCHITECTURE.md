# Architecture

```mermaid
flowchart LR
    UI[Streamlit UI] -->|bearer token| API[FastAPI]
    API --> AG[Agent turn]
    AG -->|1 propose operations| LLM[(LLM)]
    AG -->|2 policy checks| POL[policy.py]
    POL -->|accepted| ST[MemoryStore]
    AG -->|3 standing profile + similar memories| ST
    AG -->|4 answer with memories as data| LLM
    ST --> M0[Mem0 Memory]
    M0 --> Q[(Qdrant, embedded, on disk)]
    M0 --> H[(Mem0 history SQLite)]
    AG --> DB[(app.db: users, sessions, turns, audit)]
```

| Module | Responsibility |
|---|---|
| `policy.py` | Categories, deny list, operation schemas, and the check that evidence is part of the user's message |
| `store.py` | Mem0 configured with embedded Qdrant and MiniLM. Per-user filtering and ownership checks, standing-profile context, cache, history purge, secure delete, residue scan |
| `agent.py` | One turn: extraction under the policy, retrieval, answer, short-term turns; dashboard correction and deletion |
| `db.py` | Accounts, sessions, turns (short-term), audit events without content |
| `auth.py` | Argon2 passwords, JWTs |
| `api.py` | Endpoints; identity only from the token; request bodies reject unknown fields |

## A turn

1. The model sees the learner's existing memory keys and the new message, and proposes `remember` or `forget` operations.
2. Each operation is validated on its own, then checked: the evidence must be in the message, the category allowed, nothing on the deny list. Accepted operations are applied. A `remember` with an existing key corrects that memory.
3. Context: up to four most recent preferences and goals (the standing profile), plus other memories above a cosine similarity of 0.35.
4. The model answers with the memories as escaped data. The turn is stored in the session.

## Deletion path

`Memory.delete` removes the Qdrant point but records the deleted text in Mem0's history table. The store then deletes every history row for that memory id (and Mem0's message buffer), vacuums the history database, clears the user's cached searches, and the agent clears the user's session transcripts. Qdrant's SQLite runs with `secure_delete`, so freed pages are zeroed. `MemoryStore.residue` checks the vector store, search, listing, cache, history table and the raw bytes of every file in the data directory.
