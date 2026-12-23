# Aider's Polyglot on DeepSeek and Qwen: the runs and their tables

The 225 exercises of Aider's Polyglot benchmark, played against a served engine by `serve/ds41/polyglot_worker.py` (see [ds41-bench.md](ds41-bench.md)), with everything written
down that says where the time went. RESULTS_COME_HERE

## The tables

`serve/ds41/polyglot_metrics.sh RUN POLYDIR OUTDIR PART...` makes them from a run's folders; `polyglot_report.py` makes the report from them. A line is a JSON object. Times are
seconds since 1970 (UTC) or durations in seconds; null: not measured. No text of a prompt or an answer is in them.

**`RUN.requests.jsonl`: a request to the server.** Checked against Aider's own count: an exercise's requests, summaries apart, add up to its tokens exactly.

| Field | |
|---|---|
| `ex`, `try`, `kind` | the exercise; its first or second try; what Aider asked for: `first` (the exercise), `lint` (fix what its lint step reports), `edit` (an edit that did not fit), `tests` (the tests failed: this begins the second try), `summary` (of its own chat history, when that gets long) |
| `start`, `end`, `queue_s`, `first_word_s` | when it came and was over; waiting for a slot; until the first token, reading included |
| `prompt`, `held`, `read`, `read_again`, `read_s` | tokens of the prompt; already in the slot; read; of those, read for a second time (by the messages an earlier request of the exercise shares with it); how long reading took |
| `tokens`, `thinking`, `answer`, `thinking_cut` | written; before and after `</think>`; the server ended the thinking so that the answer has room (at 24,576 of 32,768) |
| `thinking_s`, `write_s`, `decode_s`, `tok_s` | time for the thinking; from the first token to the last, all pauses in it; the engine's own time and speed for its last piece |
| `drafts`, `kept`, `windows` | draft tokens offered and accepted; the engine's steps for this stream |
| `pieces`, `alone_tokens`, `alone_windows`, `alone_kept`, `lookup_windows` | a stream that is left alone moves to the engine's solo path and back: in how many pieces it was written; what was written alone; windows there with drafts looked up in the text |
| `longest_pause_s` | between two tokens that arrived, a second's resolution |
| `beside_writer_s`, `beside_read_s` | seconds of its writing beside another request's writing, and beside another's read |
| `finish`, `messages`, `part`, `id` | how it ended; messages in the prompt; the run's folder; the server's name for it |

**`RUN.exercises.jsonl`: an exercise.** `outcomes` of each try, `passed_first`, `passed`, `place` in the order, `effort`, `build`; `wall_s`, `model_s` (its requests' time; summaries run beside the rest, so
it can be more than `wall_s`), `tests_s` (null in DeepSeek's first part), `else_s`; `requests`, `lint_rounds`, `edit_rounds`, `summaries`; `tokens` (Aider's count, without summaries), `thinking`, `answer`,
`read`, `read_again`; `thinking_cut`, `malformed_edits`, `test_timeouts`, `context_full`, `syntax_errors`; `broken_off`: how often it was begun again because the engine had to stop.

**`RUN.intervals.jsonl`: a stretch between two lines of the engine's busy log** (at most about two minutes; Qwen's engine has none: minutes, and only the cards and the box). `stage0`, `stage1`: percent of the
stretch in `compute`, `wait_cpu`, `draft`, `wait_other_stage`, `idle`; `pool_busy_pct`; `windows`; `pass_ms` of each stage; `cold_a_window` (experts asked of the CPU a window), `moves` (experts moved);
`cards`: each card's highest temperature, mean power, use and clock, and memory; `ram_available_mib`; `cpu_busy`: share of the pool's cores, their siblings, the spare ones and the tests' two.

**`RUN.settings.json`**: build, commit and programs' checksums, model files with sizes, every setting, sampling, client, exercise order, cards and driver.
