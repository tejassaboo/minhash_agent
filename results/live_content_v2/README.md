# Content reuse v2: traces, replay and same-window screen

Model `gemini-3.5-flash-lite` through OpenRouter (`--model openrouter/google/gemini-3.5-flash-lite`;
the direct Gemini credits were exhausted). The agent's absolute accuracy on this route is lower
than on the direct API used for `results/live`, so compare only rows within this folder.

| file | what |
|---|---|
| `trace_rows_a.jsonl`, `trace_rows_b.jsonl` | the rows of that trace run |
| `replay_traces.py`, `replay_variants.txt` | replays each trace's real tool outputs, in order, through old (a67fbef) and new `content.py`; in-trajectory saving, round trips, chain folds |
| `screen_old_rows.jsonl`, `screen_new_rows.jsonl` | same-window live screen: old vs new content.py (depth-1 cap + containment, before the exact-of-fold rule), C2, revisions + tickets, 30 tasks each, run concurrently |
| `screen_new_rep1_rows.jsonl` | an earlier run of the new arm (different window) |

The 68 recorded traces (full message histories, `A2_TRACE_DIR`) are not published: in some tasks the
agent ran `env`, so the transcripts contain the machine's environment variables. Record new traces
with the command in report §6, then run `python3 -B results/live_content_v2/replay_traces.py`
(it reads `.cache/trace_live/traces/`).
