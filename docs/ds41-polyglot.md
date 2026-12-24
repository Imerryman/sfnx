# Aider's Polyglot on DeepSeek and Qwen: the runs and their tables

The 225 exercises of Aider's Polyglot benchmark, played against a served engine by `serve/ds41/polyglot_worker.py` (see [ds41-bench.md](ds41-bench.md)), with everything written
down that says where the time went.

## Results

**DeepSeek V4.1 Flash is level with Qwen Flash-Next: 189 of the 225 exercises within two tries (84.0%) against 194 (86.2%),** both at effort high, with the same client on the same six cards and the same
day (2026-12-23). Every comparison is made exercise by exercise; the ranges are 95% intervals.

| | DeepSeek, high | Qwen, high | Difference | Qwen of November, medium |
|---|---|---|---|---|
| All 225: within two tries | **189 (84.0%)** | **194 (86.2%)** | -2.2 points (-7 to +3) | 190 (84.4%) |
| All 225: first try | 104 (46.2%) | 105 (46.7%) | -0.4 (-7 to +6) | 90 (40.0%) |
| 199 without C++: within two | **166 (83.4%)** | **170 (85.4%)** | -2.0 (-7 to +3) | 170 (85.4%) |
| 199 without C++: first try | 87 (43.7%) | 97 (48.7%) | -5.0 (-12 to +2) | 85 (42.7%) |
| 26 in C++: within two | 23 | 24 | -3.8 (-21 to +13) | 20 |
| 26 in C++: first try | 17 | 8 | +35 (+13 to +56) | 5 |
| Tokens an exercise | 8,200 | 20,000 | | 3,200 |

No difference within two tries is proven, in any row. November's run had Aider's faulty lint step on in C++ (below), ran on another engine and a smaller quantization, and at effort medium.

**Thinking longer does not help Qwen here.** The first 80 exercises again at effort medium, with today's client and engine:

| | First try | Within two | Tokens an exercise |
|---|---|---|---|
| Qwen, medium | 38 | 67 | 2,700 |
| Qwen, high | 35 | 65 | 18,100 |
| DeepSeek, high | 29 | 68 | 7,600 |
| **DeepSeek, low** | **31** | **67** | **5,500** |

High against medium: -3.8 points on the first try (-15 to +7), -2.5 within two (-9 to +4), at seven times the tokens. In 75 of its 347 requests at high the server had to end the thinking at the limit
(DeepSeek: 14 of 380).

**DeepSeek at effort low solves as much as at high, for 28% fewer tokens** (2026-12-24, the same 80 in the same order; `low` becomes 50 in the model's template, `high` 75): within two tries -1.2 points (-9 to +6), at the first try
+2.5 (-8 to +13). Four exercises only low solves (JavaScript affine-cipher and go-counting, Java dominoes, Python dot-dsl), five only high (JavaScript sum-of-multiples and parallel-letter-frequency, Python pov, Rust xorcism, Go
forth): as many one way as the other. By language, low against high within two: Go 12 and 13 of 16, Java 15 and 14 of 19, JavaScript 18 and 18 of 20, Python 11 and 11 of 13, Rust 11 and 12 of 12. 80 exercises only rule out a large
loss, so the other 145 follow. The run itself was on eight cards with three exercises at once (125 s an exercise with its tests; high had six cards and two at once, 223 s): those times do not compare the efforts.

**DeepSeek is behind in Java** (31 against 41 of 47) and ahead in JavaScript (46 against 41 of 49, where two cannot be passed); Go 31 and 32 of 39, Python 31 and 31 of 34, Rust 27 and 25 of 30, C++ 23
and 24 of 26. Six of its 16 misses in
Java failed on nothing but the wording of an exception: everything else passed, and the wanted text stood neither in the task nor in the output of the first try, because the test shows it only once
the right kind of exception is thrown. DeepSeek tends to return an empty result first. Of all misses, seven of DeepSeek's 36 are like that and four of Qwen's 31.

**One exercise had one try only:** the compiler's output for `cpp/kindergarten-garden` was 420,000 tokens long and fits no context here. The server refused the request; the exercise counts as wrong.

### Where DeepSeek's time goes

| Of the streams' time | Share | Speed of one stream | Drafts kept a window |
|---|---|---|---|
| thinking | 86% | 36 tokens/s | 1.4 |
| reading, until the first word | 8% | 418 tokens/s | |
| answers | 6% | 65 tokens/s | 3.8 |

An exercise takes 8,250 tokens, nine tenths of them thinking; the longest tenth of the exercises takes a third of the time.

**What the cards did**, percent of the time by the engine's own report (`stage_share.py`), the first stage's four cards and the second stage's two:

| | Computes | Waits for the CPU | Drafts | Waits for the other stage | Idle |
|---|---|---|---|---|---|
| The whole run (8.4 h) | 64, 24 | 25, 14 | 4, 0 | 5, 56 | 3, 6 |
| Two streams, both thinking (3.4 h) | 70, 26 | 25, 15 | 3, 0 | 0, 54 | 2, 5 |

The report asks the first card of each stage, and a card that waits for the others inside a sum across the cards counts as computing. In a trace of 209 windows that was 4% of a pass on the first stage's
first card and 1% on the second's, but 14 to 15% on the first stage's third and fourth card. The CPU pool was busy half of the time, with 90 cold experts a window.

**How much it thinks before its first answer, and what comes of it:**

| Tokens of thinking | Exercises | Right at once | Right within two | Share of all tokens |
|---|---|---|---|---|
| under 2,000 | 72 | 30 | 64 | 13% |
| 2,000 to 4,000 | 45 | 21 | 37 | 10% |
| 4,000 to 8,000 | 54 | 22 | 46 | 27% |
| 8,000 to 16,000 | 35 | 20 | 27 | 25% |
| over 16,000 | 19 | 11 | 15 | 25% |

Long thinking is not lost: those who think long are right at once at least as often. Where the server had to end it (24,576 tokens, 14 exercises, 22% of all tokens), 7 of 14 came out right.

### DeepSeek's ten slowest exercises

All ten are slow for one reason: they thought up to the limit. Four of them came out right in the end.

| Exercise | | Minutes | Tokens |
|---|---|---|---|
| go/robot-simulator | wrong | 23 | 44,257 |
| go/hexadecimal | wrong | 17 | 35,005 |
| rust/alphametics | wrong | 16 | 34,211 |
| java/variable-length-quantity | wrong, two edits did not fit | 15 | 33,587 |
| go/counter | right | 14 | 25,510 |
| rust/scale-generator | wrong | 14 | 27,912 |
| javascript/grep | right, second try | 14 | 27,283 |
| java/bowling | wrong | 13 | 27,460 |
| java/book-store | right | 13 | 25,212 |
| rust/decimal | right | 13 | 27,494 |

### What is worth optimizing for this kind of work

1. **Drafts while it thinks.** If thinking could be drafted as well as answers are, the same work would take about 40% less time. Nothing else comes near, in this kind of work: here nine tenths of the
   tokens are thinking, in the agent benchmark a third. The windows (below) say where it is lost.
2. **The first stage's wait for the CPU** (25% of its time). More experts on the cards, as with eight of them, shorten it.
3. **The cut between the stages:** the second stage idles for more than half of the time.
4. **A lower limit for the thinking is not worth it.** 16,384 tokens would save 8% of all tokens and touch 27 of 380 requests, 8,192 a quarter and 63. Whether the exercises would still come out right is not known;
   those above 16,000 are right about as often as the others (15 of 19 against 174 of 206).
5. **Reading** is 8%, and it is short prompts that cost it.

### Drafts, window by window

From the engine's trace of 518,802 windows (`draft_windows.py`; the exercises after 09:00, 245 of 251 requests):

| | Thinking | Answers |
|---|---|---|
| tokens a window | 2.43 | 5.29 |
| drafts offered, kept | 1.90, 1.43 (76%) | 4.49, 4.29 (95%) |
| windows with none offered | 24% | 3% |
| windows in which every one offered was kept | 48% | 87% |
| first draft kept, where offered | 78% | 98% |
| fifth draft offered at all | 15% | 80% |

**In thinking the engine's chances promise too much, in answers they are right:**

| The engine's chance for a position | Thinking: said, kept | Answers: said, kept |
|---|---|---|
| 0.5 to 0.6 | 55%, 42% | 55%, 55% |
| 0.6 to 0.7 | 65%, 52% | 65%, 63% |
| 0.7 to 0.8 | 75%, 58% | 75%, 71% |
| 0.8 to 0.9 | 84%, 74% | 85%, 82% |
| 0.9 to 1.0 | 98%, 97% | 99%, 99% |

These runs sample at temperature 1.0, and a draft is kept with exactly the probability the model gives that token.

**Tuning the plan does not reach this lever.** The engine offers no draft under a confidence of 0.7 (`FNX_BLOCK_CONF`), and that keeps the doubtful ones out: of the 890,311 positions offered in thinking,
those that were not worth the price of a row (3 to 6.5 ms, against 13.9 ms for a token) cost 0.04 to 0.8% of the time. Right chances would matter only with a lower cut. If the last offered draft of a window
never failed, thinking would gain 6.5%. What is left is a drafter that is better at sampled text, or rows that cost less.

The figures behind this: [ds41-polyglot/](ds41-polyglot/), with a generated report for each run (`RUN.report.md`; `qwen-high`, `qwen-medium`) and the C++ exercise that was played with the lint step (`ds41-lint`).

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

The tests of two exercises (`javascript/affine-cipher`, `javascript/resistor-color-trio`) call `toThrowError`, which this image's Jest no longer has. Only a solution that supplies that function itself passes them. Qwen did so at the
second try, for `resistor-color-trio` at high and for `affine-cipher` at medium; DeepSeek did for neither. So one of Qwen's 194 is of that kind. Both stay in the count.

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

`RUN.intervals.jsonl` lies here compressed. **`RUN.settings.json`**: build, commit and programs' checksums, model files with sizes, every setting, sampling, client, exercise order, cards and driver.
