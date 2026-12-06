# Superseded results

Kept for transparency. None of these are reported as results.

| File | Why it was superseded |
|---|---|
| `rules-v1.json` | Before two fixes: apostrophes were escaped before extraction, and preferences and goals were retrieved by similarity only (recall 3/12). |
| `llm-v1.json` | Before operations were validated one at a time: a single malformed `forget` voided whole proposals, including corrections. |
| `llm-v2.json` | Final policy and harness, except that the erasure check also searched for the learner's request to forget, which legitimately stays in the conversation. That flagged two correct deletions (m01, m03) as failures. |

All changes were made after seeing these results on the same 31 cases; there is no held-out split.
