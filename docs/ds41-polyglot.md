# Aider's Polyglot on DeepSeek and Qwen: the runs and their tables

The 225 exercises of Aider's Polyglot benchmark, played against a served engine by `serve/ds41/polyglot_worker.py` (see [ds41-bench.md](ds41-bench.md)), with everything written
down that says where the time went.

RESULTS_COME_HERE

## How the runs were made

Aider 5dc9490 in the image of the recorded runs, diff edits, two tries; the second one is given the output of the failed tests. The same client for all runs of 2026-12-23
(`RUN.settings.json` has its checksum and commit). A reply may have 32,768 tokens, and the front end ends the thinking at 24,576, so that the answer has room. A test run may take 180
seconds and has two threads.

| | DeepSeek V4.1 Flash | Qwen Flash-Next | Qwen of November |
|---|---|---|---|
| Quantization, engine | UD-Q4_K_XL, sfnx on six V100s | UD-Q4_K_XL, sfnx on six V100s (#38) | IQ4_XS, Strata on two V100s |
| Effort | high (the template's 75 of 100) | high (the template's default); medium for the first 80 | medium |
| Temperature, top_p, top_k | 1.0, 1.0, none | 1.0, 0.95, 20 | 1.0, 0.95, 20 |
| Exercises at a time | 2 | 6 | 2 |
| Aider's lint step in C++ | off | off | **on** |
| Aider's summaries of its chat history | off from the 26th exercise on | off | on, never used |

**What differs from Aider's own way, and why it does not favour anybody:**

- **No lint step in C++.** Aider checks a file after each edit and asks for repairs, up to three times a try. It parses `.h` files as C, so every C++ namespace and template is an error
  to it. That happened in 25 of the 26 C++ exercises of the recorded Qwen run and in none of the other 199. DeepSeek at high needed 52 minutes for one such exercise. The new runs switch it
  off for C++ alone, by the parameter Aider's benchmark names for it (`auto_lint=False`). What DeepSeek did with it stands beside the run as `ds41-lint`. **For C++ the comparison with
  November is therefore not like for like;** the scores are given with and without C++.
- **No summaries of the chat history.** Aider has the model sum up the history after each edit, waits for it, and then throws it away, because by then two messages have been added and it
  only takes a summary of the very list it has. None of DeepSeek's 48 later requests had one in it. In the recorded Qwen runs 206 of the 210 second tries whose prompt size can tell have
  the size of the whole history; the other four lie within Aider's rounding.
- **The order.** The 199 exercises that are not C++ first, in an order whose every stretch has the languages in the same shares, then C++. All comparisons are made exercise by exercise.

Two exercises cannot be passed in this image (`javascript/affine-cipher`, `javascript/resistor-color-trio`: their tests call a function its Jest no longer has). They stay in the count.

An exercise that was open when the engine or the client had to stop was begun again from its first try and counts once (`broken_off`).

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

**`RUN.exercises.jsonl`: an exercise.** `outcomes` of each try, `tests` (what the tests said after each: `end` is `right`, `compile`, `tests` or `timeout`; `failed` of `of`; `wording`: those that only want
other words in an exception, which a test shows once the right kind is thrown), `passed_first`, `passed`, `place` in the order, `effort`, `build`; `wall_s`, `model_s` (its requests' time; summaries run beside the rest, so
it can be more than `wall_s`), `tests_s` (null in DeepSeek's first part), `else_s`; `requests`, `lint_rounds`, `edit_rounds`, `summaries`; `tokens` (Aider's count, without summaries), `thinking`, `answer`,
`read`, `read_again`; `thinking_cut`, `malformed_edits`, `test_timeouts`, `context_full`, `syntax_errors`; `broken_off`: how often it was begun again because the engine had to stop.

**`RUN.intervals.jsonl`: a stretch between two lines of the engine's busy log** (at most about two minutes; Qwen's engine has none: minutes, and only the cards and the box). `stage0`, `stage1`: percent of the
stretch in `compute`, `wait_cpu`, `draft`, `wait_other_stage`, `idle`; `pool_busy_pct`; `windows`; `pass_ms` of each stage; `cold_a_window` (experts asked of the CPU a window), `moves` (experts moved);
`cards`: each card's highest temperature, mean power, use and clock, and memory; `ram_available_mib`; `cpu_busy`: share of the pool's cores, their siblings, the spare ones and the tests' two.

**`RUN.settings.json`**: build, commit and programs' checksums, model files with sizes, every setting, sampling, client, exercise order, cards and driver.
