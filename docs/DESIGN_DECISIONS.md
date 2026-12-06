# Design decisions

**Mem0 for storage and retrieval, own extraction.** Mem0's built-in extraction decides on its own what to keep. The project needs a written policy and a check that every memory comes from the user's own words, so Mem0 is used with `infer=False` and the policy layer decides.

**Evidence must be verbatim.** A memory is stored only if the model quotes the user's message. This stops invented memories and memories taken from the assistant's own replies.

**Keys for correction.** Each memory has a slot key such as `study_format`. A new value for an existing key replaces the old one, so a correction never leaves two conflicting memories.

**Standing profile plus similarity.** Preferences and goals scored 0.24 to 0.27 against the questions they should shape ("I prefer short video lessons" against "How should I learn SQL joins?"), so similarity search alone missed them. They are few, so the most recent four are always in context. Levels, schedules and background still need similarity.

**Deletion is verified, not assumed.** Mem0's delete keeps the text in its history table, and SQLite keeps deleted bytes in free pages. Both were found by scanning the files, and both are now handled and tested.

**Short-term state is erased on change.** When a memory is corrected or deleted, recent turns are cleared too. Otherwise the model would still see the old value in the conversation.

**Telemetry off.** Mem0 sends usage telemetry by default and writes an id to `~/.mem0`. The package turns telemetry off and keeps Mem0's directory inside the data directory.
