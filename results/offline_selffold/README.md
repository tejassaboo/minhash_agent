# Self-fold: within-output near-duplicate records (offline, not shipped)

Question: the first read of `env/history.jsonl` is ~52 % of C0 input tokens and has no earlier
output to fold against. Can MinHash fold a record against a near-duplicate record *in the same
output*?

Method (`selffold.py`): JSON-object lines of 80+ chars get a MinHash signature (3-word shingles,
LSH 32x4). A line whose nearest earlier line has the same key order, estimated J >= 0.3 and a
gain of 40+ chars is sent as `~j {fields that differ}`, where j is the line number the model sees.
The fold must reproduce the output exactly or the output is sent unchanged. It is applied
on top of the shipped content v2 (`content.py`, MAX_DEPTH=1, EXACT_SLACK=1), only to outputs v2
sends in full, over the same 68 recorded live trajectories and in-trajectory metric as
`results/live_content_v2/`. Cost: $0 (no model calls).

Result (`result.txt`): +1.1 points overall (18.4 % -> 19.5 %); bugs +2.6, code +1.8,
tickets +0.7, revisions +0.3; 0 round-trip failures. A probe of an unreadable token-level diff
gave an upper bound of 12-19 % of context, so the bodies do share text, but not whole fields.

Decision: not shipped. The gain is small, and the model would have to merge records
itself to filter or count by an omitted field, a risk to accuracy we cannot measure offline.
The script reads the private local traces (`.cache/trace_live/traces/`), which are not published
because they contain environment dumps.
