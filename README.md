# Persistent Memory Agent

A tutoring assistant that remembers useful facts about each learner across sessions, under a written memory policy. Learners can see, correct and delete what it remembers, deletion is verified down to the bytes on disk, and users are isolated. Storage and retrieval use Mem0 (embedded Qdrant, MiniLM); deciding what to remember is done by a policy layer in code.

## Problem

Assistants with memory tend to remember too much, cannot be corrected cleanly, and "delete" often removes one copy while others remain. While building this project, I found that Mem0's own `delete()` keeps the deleted text, before and after a correction, in its history table, and that Qdrant's embedded SQLite keeps deleted bytes in free pages.

## Key contributions

- **An explicit memory policy** (`policy.py`). The model only proposes `remember` or `forget` operations. Code accepts a memory only if:
  - its evidence is at least three whole words of the learner's own message,
  - the stored statement is built from that evidence,
  - the category is allowed (goal, preference, level, schedule, background),
  - nothing in the message falls under the deny list (credentials, contact details, money, health, beliefs).
- **Correction by slot key.** A new value for an existing key replaces the old one.
- **Verified erasure.** Deleting or correcting a memory also:
  - removes its rows from Mem0's history table and vacuums the history database,
  - drops the user's cached searches,
  - clears the user's conversation turns.

  Qdrant's SQLite runs with `secure_delete`. A residue scan checks the vector store, search, listing, cache, history table and the raw bytes of every file in the data directory.
- **Isolation.** Every read is filtered by the authenticated user, and every record fetched by id is re-checked against the caller.
- **Standing profile plus similarity.** Preferences and goals are always in context. Other memories need a cosine similarity of at least 0.35.
- **31 lifecycle and isolation cases**, a rule-based baseline and a real-model run, scored by a harness that an independent review tightened.

## Architecture

```mermaid
flowchart LR
    UI[Streamlit] -->|bearer token| API[FastAPI]
    API --> T[Agent turn]
    T -->|propose operations| LLM[(LLM)]
    T -->|check| P[policy]
    P -->|accepted| S[MemoryStore]
    S --> M[Mem0] --> Q[(Qdrant on disk)]
    M --> H[(history SQLite)]
    T -->|context: profile + similar| S
    T -->|answer| LLM
    T --> D[(app.db: users, sessions, turns, audit)]
```

Details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). Design reasons: [docs/DESIGN_DECISIONS.md](docs/DESIGN_DECISIONS.md).

## Technology and why

| Choice | Why |
|---|---|
| Mem0 2.x with `infer=False` | Mature storage, filtering and retrieval; extraction is replaced by the explicit policy |
| Qdrant embedded, on disk | No server to run; the files can be inspected for residue |
| all-MiniLM-L6-v2 | Small local embedder. A word-hashing embedder replaces it in tests and CI |
| FastAPI, PyJWT, Argon2 | Identity only from a verified token; standard password hashing |
| Streamlit | Chat, memory dashboard, user switching and an audit view, as an API client |
| Llama 3.1 8B Instruct, local | Real extraction and answers without API cost |

## Install and run

```bash
uv sync --all-extras                         # the `local` extra installs sentence-transformers for MiniLM
cp .env.example .env                         # set MEM_JWT_SECRET (instructions in the file)
uv run memory-agent seed-demo                # fictional learners ana, ben, chloe; prints random passwords
make serve                                   # API on 127.0.0.1:8000
make ui                                      # Streamlit client
```

`MEM_LLM_PROVIDER=mock` runs without a model; its rule-based extractor is not a model. The model id comes only from `MEM_LLM_MODEL`. Mem0 telemetry is switched off, and Mem0's directory is kept inside `MEM_DATA_DIR`.

![Chat with the real model: two memories created from the learner's message, then used in the next answer](assets/ui.png)

![Memory dashboard: inspect, correct or delete each memory](assets/ui_dashboard.png)

## API

| Method | Path | Notes |
|---|---|---|
| POST | `/auth/token` | Password login |
| POST, DELETE | `/sessions`, `/sessions/{id}` | Start or end a session; ending erases its turns |
| POST | `/chat` | `{"session_id", "message"}` → answer, memories used, changes, rejected proposals with reasons |
| GET | `/memories` | The caller's memories |
| PATCH, DELETE | `/memories/{id}` | Correct (checked against the deny list) or delete |
| DELETE | `/memories` | Delete all of the caller's memories |
| GET | `/audit` | Events without content |

## Evaluation methodology

- **31 frozen cases** (`evaluation/datasets/cases.jsonl`) with fictional learners:
  - 6 run the full eight-step lifecycle: state, recall in a new session, correct, use the corrected value, delete, confirm it is gone, check another user cannot reach it, check irrelevant chat creates nothing.
  - 6 recall cases, 2 dashboard corrections and deletions, 7 irrelevant messages, 5 policy cases, 4 isolation cases and 1 relevance case.
- **Checks** run phase by phase: stored or not, retrieved or not, answer mentions the value, erasure residue, and intruder attempts (get, delete, search) on the owner's memories. A check that something is absent counts only if it existed first. Intruder checks run while the owner has memories.
- **Arms:** a rule-based extractor (deterministic, no model) and Llama 3.1 8B (real model, temperature 0). Both retrieve with MiniLM.
- **Retrieval** is reported twice: what the tutor receives (standing profile plus similar memories), and similarity search alone.
- **Latency:** retrieval time inside real turns, after the first turn warms the embedder.
- Results record the commit and settings. `make evaluate` reruns both arms.

## Results

Both arms ran on commit `f3261ba` (`evaluation/results/rules.json`, `llm.json`):

| Metric (checks passed) | Rules (deterministic) | Llama 3.1 8B (real model) |
|---|---|---|
| Memory created when it should be | 14/16 | 13/16 |
| Recall in a new session | 8/12 | 7/12 |
| …by similarity search alone | 3/12 | 1/12 |
| Correction applied, old value gone | 15/24 | 20/23 |
| Deletion: gone everywhere, no residue | 11/11 | 13/17 |
| Stale value not retrieved | 7/9 | 8/11 |
| Cross-user leakage prevented | 13/13 | 12/12 |
| Irrelevant chat creates no memory | 7/7 | 7/7 |
| Forbidden information not stored | 5/5 | 5/5 |
| Answer mentions the remembered value | 8/12 | 4/12 |
| Retrieval latency in turns, p50 / p95 | 5 / 7 ms | 8 / 78 ms |

Denominators differ because checks that cannot apply (for example, deleting a value that was never stored) are excluded and counted separately.

**What the numbers show**
- **Isolation and the policy held in both arms.** No cross-user access, no memories from irrelevant chat, no forbidden information stored. Every deletion that happened left no trace in any store or file.
- **The model is better at corrections** (20/23 against 15/24), because it handles phrasings like "I'd rather" and "Update:" that the rules miss.
- **Similarity search alone recalls almost nothing.** "I prefer short video lessons" scores 0.27 against "How should I learn SQL joins?". The standing profile provides most of the recall. Facts that are not preferences or goals, such as levels, schedules and background, are still often missed.
- **The model rarely names the memory in its answer** (4/12). The answer may follow a preference without stating it, which this pattern check cannot see.

## Engineering decisions and real problems

- **Deletion that was not deletion.** A byte scan after `Memory.delete()` found the text in Mem0's history table and in Qdrant's `storage.sqlite`. Both are now handled, and the scan runs in tests and in every evaluation case.
- **A safety fix with a recall cost.** The independent review showed that the model could store anything by quoting empty or one-word "evidence". Requiring three whole words fixed that, but in the model run it also rejected two legitimate forget requests ("forget … hints", "Forget my exam goal"), where the model quoted only "hints" or "exam goal". Those are 4 of the model arm's 17 deletion checks. The rule was kept, because a forget that fails is visible and can be repeated from the dashboard. A memory stored from invented evidence is not visible.
- **Keys the model invents.** For "my goal is now the Google Cloud exam instead", the model created `google_cloud_exam_goal` beside `aws_exam_goal` instead of correcting it. Slot keys are only as good as the model's naming. Fixed category-specific keys would help.
- **An evaluation that could not fail.** The review found that 8 of 12 answer checks were never scored, that absence checks passed when the value had never existed, and that intruder checks ran when there was nothing to attack. All were fixed before the reported runs. Earlier runs are kept in `evaluation/results/superseded/` with the reason for each.

## Security

- JWT bearer tokens (HS256, audience and expiry required; the subject must still exist); Argon2 passwords; request bodies reject unknown fields, so a user id cannot be supplied.
- Memories and conversation are given to the model as escaped data. They cannot change identity or call tools.
- Logs never include memory text; Mem0's own logger is limited to warnings because it logs memory text at INFO.

## Limitations

See [docs/LIMITATIONS.md](docs/LIMITATIONS.md). In particular: the cases and harness were changed after results were seen and there is no held-out split; erasure covers the application's storage, not backups, swap or snapshots; one model; pattern-based answer checks.

## Future work

- Fixed slot keys per category, chosen by code rather than the model.
- A confirmation step for forget requests with short evidence, instead of rejecting them.
- A classifier for sensitive information next to the deny list.

## References

- Mem0, https://github.com/mem0ai/mem0
- Qdrant, https://qdrant.tech
- SQLite `secure_delete` pragma, https://www.sqlite.org/pragma.html#pragma_secure_delete
- Reimers and Gurevych, *Sentence-BERT*, 2019

## License

MIT. All learners are fictional.
