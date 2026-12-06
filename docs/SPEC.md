# Specification

**Target user.** A learner using a tutoring assistant over several sessions, who wants it to remember useful facts about them, to see and control what it remembers, and to have deleted facts really gone.

**Problem.** Assistants with memory tend to remember too much, cannot be corrected cleanly, and "delete" often removes a record from one store while copies remain in history tables, caches or transcripts.

## Functional requirements

1. Accounts with passwords; JWT access tokens; identity only from the token.
2. Sessions with short-term conversation state that ends with the session.
3. Persistent memories extracted under an explicit written policy, with relevance filtering on retrieval.
4. Inspection, correction and deletion of memories by the learner, in the chat and in a dashboard.
5. Strict isolation between users.
6. A UI with chat, memory dashboard, user switching, correction, deletion and new sessions.

## Acceptance criteria

The eight lifecycle scenarios (state a preference, recall it in a new session, correct it, use the corrected value, delete it, not retrieve it again, no access by another user, no memory from irrelevant chat) and at least 30 lifecycle and isolation cases, measured for recall, relevance, correction, deletion, stale retrieval, cross-user leakage, unnecessary creation and retrieval latency. Deletion verified in the database, vector index, cache and retrieval path.

## Risks

| Risk | Mitigation |
|---|---|
| The model invents or over-collects memories | Evidence must be a verbatim part of the user's message; category allow-list; deny list |
| Deleted text survives | Mem0 history rows removed; SQLite secure delete; transcripts cleared; residue scan in tests |
| Cross-user access | Every read filtered and every record re-checked against the caller |
| Prompt injection through memories | Memories rendered as escaped data; they cannot call tools or change identity |
