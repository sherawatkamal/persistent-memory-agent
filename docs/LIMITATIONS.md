# Limitations

- **Small, author-written evaluation.** 31 cases over fictional learners. The cases and the evaluation harness were changed after results had been seen: answer checks gained a user field, intruder checks moved to a point where the owner has memories, absence checks require the value to have existed, and one mislabelled relevance check now uses similarity search only. There is no held-out split. Superseded runs are kept in `evaluation/results/superseded/` with the reasons.
- **One model.** Llama 3.1 8B Instruct (4-bit, local) for extraction and answers, temperature 0, one run.
- **Pattern-based checks.** Whether a memory was "used in the answer" is a regular expression on the reply. A reply can use a preference without naming it.
- **Erasure scope.** Verified for the data directory of this application: Qdrant's files, Mem0's history database, the application database, the in-memory cache and the conversation. Not covered: operating-system swap, file-system snapshots, backups, copies a model provider may keep (none with a local model), and terminal or log output outside the application's logging. Erasure is therefore "no trace in the application's storage", not complete erasure.
- **Retention.** Conversation turns are kept until the session ends, expires (24 hours by default) or a memory is corrected or deleted. Memories are kept until the learner deletes them; there is no automatic expiry.
- **Mem0 coupling.** The history purge and the secure-delete setting depend on Mem0 2.x and on Qdrant's embedded storage internals. The store fails loudly if those internals change, and refuses to run with spaCy installed, because Mem0's entity linking would keep fragments of deleted memories.
- **Deny list.** Regular expressions over normalised text. They cover common forms, not every way of stating health, money, beliefs or credentials. A classifier would be the next step.
- **Single process.** The cache, locks and embedded Qdrant assume one API process.
- **The Anthropic adapter** is tested only with a stubbed client.
