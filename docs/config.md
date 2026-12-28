# Configuration

Two layers: the front end's JSON config names the engine, its arguments and its files; the engine reads the rest from
its environment. Prod's settings are the code's defaults — an env var exists to try a better one, and a new behaviour
lands off by default until the GPU checks pass ([docs/verification.md](verification.md)).

## Config files

| File | What it is |
| --- | --- |
| `serve/sfnx.json` | prod: Qwen4-35B-A3B Q8_0, for the default build ([Model](#model)): 262,144 context, 6 lanes, int8 K/V and the arena, every expert in VRAM, its own draft layer (`--mtp nextn`), `--spec 6`, `--lookup 15`, conversation cache 131072 MiB, vision on card 2 with 2.5 GiB a card kept from the arena's own pool for it (`FNX_ARENA_RESERVE_MIB`, so the encoder still fits on card 2 if it restarts). The unit runs it on port 8080. `models` must point at the folder holding `Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf` and its `mmproj-F16.gguf` |
| `serve/sfnx-fnx.json` | Qwen3.8-Flash-Next UD-Q4_K_XL, for an engine built with `make FNX_MODEL=fnx`: 262,144 context, 6 lanes, int8 K/V and the arena, conversation cache 131072 MiB, vision on card 2, port 8095. `models` must point at the folder holding Flash-Next's `UD-Q4_K_XL/` and its `mmproj-F16.gguf`. The configs below up to the 27B's are Flash-Next's too, for the same build |
| `serve/sfnx-q8.json` | Flash-Next's Q8_0: 58 GiB of experts in RAM, int8 K/V, a 64 GiB conversation cache ([docs/memory.md](memory.md)) |
| `serve/sfnx-gap.json` | a check config: prod's 262k context with a 440-page own pool (`FNX_ARENA_BASE_PAGES`), so reads and decodes lend |
| `serve/sfnx-pool.json` | a check config: 32k context, `--spec 4`, `--lookup 7`, no env of its own — the arena is on, only the context is small |
| `serve/sfnx-2card.json` | two cards (`"gpu": [0, 1]`), for an engine built with `make FNX_NCARD=2`: prod's settings without vision, a 32 GiB conversation cache, port 8095. The engine puts as many experts in RAM as the cards need at start; fp16 sums between the cards, slightly over the exactness bar (code KL 7.5e-4 against 6.1e-4, edit 7.1e-6 against 5.2e-6; the same top-1 as fp32) on two (`FNX_RING_F32=1`: fp32, within it and ~30% slower; [docs/benchmarks.md](benchmarks.md#two-cards-and-one-card)) |
| `serve/sfnx-4card.json` | four cards (`"gpu": [0, 1, 2, 3]`), for an engine built with `make FNX_NCARD=4`: prod's settings with vision on card 3, a 32 GiB conversation cache, port 8095. Untested on hardware ([Card count](#card-count)) |
| `serve/sfnx-6card.json` | six cards as two processes (`stage`, below): layers 0 to 35 on `"gpu": [0, 1, 2, 3]` (`make FNX_MODEL=fnx FNX_NCARD=4 bin/sfnx`), the rest, the head and the draft layer on 4 and 5 (`make FNX_MODEL=fnx FNX_NCARD=2 bin/sfnx_stage`, copied to `bin/sfnx_stage_f2`); no vision, a 24 GiB conversation cache, port 8095. For 2 x 32 + 2 x 16 GB V100s and 2 x 16 GB ones on the other socket (`stage.cpus` is its cores), measured with [bench/six](../bench/six/README.md) |
| `serve/sfnx-8card.json` | eight cards as two equal stages of four, a socket each: layers 0 to 25 on cards 0 to 3, the rest, the head and the draft layer on 4 to 7 (`make FNX_MODEL=fnx FNX_NCARD=4 bin/sfnx bin/sfnx_stage`, the second copied to `bin/sfnx_stage_f4`) and `FNX_DRAFT_LANES=1`, else as the six cards'. For 2 x 32 + 2 x 16 GB V100s on both sockets; not run yet (its last stage's program has, on six cards) |
| `serve/qwen8-service-opt-in.json` | Opt-in service profile for Qwen3.8-Flash-Next on two stages of four V100s. See [Eight-card Qwen service profile](#eight-card-qwen-service-profile). |
| `serve/qwen8-swe.json` | Eight-card Qwen3.8-Flash-Next SWE benchmark profile with maker form and a 48 GiB conversation cache. [Differences from the service profile](#eight-card-qwen-swe-profile). |
| `serve/sfnx-27b.json` | Qwen3.8-27B (dense) Q8_0, for an engine built with `make FNX_MODEL=27b` ([Model](#model)): 262,144 context, 6 lanes, f16 K/V, its own draft layer (`--mtp nextn`), `--spec 4`, vision on card 2 with 2.5 GiB a card kept from the K/V pool for it (`FNX_KV_RESERVE_MIB`), port 8096. `models` must point at the folder holding `Q8_0/Qwen3.8-27B-Q8_0.gguf` and its `mmproj-F16.gguf` |
| `serve/sfnx-ds41.json` | DeepSeek V4.1 Flash 1214 (UD-Q4_K_XL) on six cards (`make FNX_MODEL=ds41 FNX_NCARD=6`): layers 0 to 26 on cards 0 to 3, the rest on 4 and 5, the drafter on card 0 |
| `serve/sfnx-ds41-8card.json` | DeepSeek V4.1 Flash 1214 (UD-Q4_K_XL), the six-slot example on eight cards, for an engine built with `make FNX_MODEL=ds41 FNX_NCARD=8`: two stages of four, layers 0 to 19 and 20 to 39, a socket each, the drafter on the second stage's first card; 262,144 context, 6 lanes, a 6 GiB conversation cache, port 8097. For 2 x 32 + 2 x 16 GB V100s on both sockets, the 32 GB cards first in each half of `"gpu"` (nvidia-smi's numbers, so with the box's cards 6 and 7 come before 4 and 5); the engine gets their UUIDs (`gpu_uuids`, below). The cards keep 1,179,648 tokens of all conversations together; what happens past that is in [docs/ds41-speed.md](ds41-speed.md#what-a-server-is-safe-for). A read with 256 tokens or more to go shares the cards with whoever writes (`FNX_DS41_BULK_BESIDE_FROM`). Its decode windows have all fourteen settings of [docs/ds41-window.md](ds41-window.md) on, with a narrow card that asks the CPU (`FNX_DS41_ASK_NARROW`) behind one release (`FNX_DS41_ONE_FENCE`, [docs/ds41-one-fence.md](ds41-one-fence.md)), the drafter's `FNX_DS41_DRAFT_AHEAD` and `FNX_DS41_DRAFT_CARDS`, and the kernels in another shape of [the same document](ds41-window.md#kernels-in-another-shape). An expert moves in only when it is clearly hotter than the one it replaces (`FNX_DS41_ADAPT_LEAD=5`). The end of an answer is reported at once (`FNX_DONE_EARLY`), whoever's prompt is read has its first word out of the others' next window, if somebody else writes (`FNX_JOIN_AT_ONCE`), a long read sees at once who comes to wait (`giveway_wake`), and a short read begins while the last one is on the second stage (`FNX_DS41_READ_LINE=2`). What each line brings, and the run behind it: [below](#the-eight-card-deepseek-profile-line-by-line) |
| `serve/sfnx-ds41-8card-q2-vision.json` | DeepSeek V4.1 Flash 1214 (UD-Q2_K_XL) on eight cards with ten slots, vision and picture drafts. [Differences from the six-slot Q4 profile](#eight-card-deepseek-q2-vision-profile). |
| `serve/sfnx.service.in` | the systemd unit's template: `make install` fills in the checkout (`@ROOT@`), the config (`@CONFIG@`: `serve/sfnx.json`, or `make install CONFIG=path`) and whoever runs it (`@USER@`, `@GROUP@`) and writes `/etc/systemd/system/sfnx.service`. It overrides the config's port with `--port 8080` |
| `serve/run.sh [CONFIG]` | the same as a transient unit on the config's own port (8095 for `sfnx.json`), with `LimitMEMLOCK` raised |

Every path in these configs is relative to the checkout — `cwd` is `.`, the engine is `bin/sfnx`, the log is
`serve/sfnx.log` — so a second worktree serves from its own tree. The GGUFs come through a `models` link in the
checkout, pointing at the model's folder (its quants' folders, `Q8_0/` and the others, and its `mmproj-F16.gguf`):
one model a checkout, the one it was built for.

For either DeepSeek Q4 profile, put the model shards under `models/UD-Q4_K_XL/`. Use the same
[Engram and DSpark files](#eight-card-deepseek-q2-vision-profile) as the Q2 profile, under
`models/Engram-Q6_K-1214/` and `models/dspark/`.
For the standalone DeepSeek card checks, set `DS41_MODELS` to the directory with the files in the
layout named by the check. Those tools also accept the bench's `MODELS` environment variable and fall back to `models/`.

**Your own config.** Keep it outside the checkout (`/etc/sfnx/sfnx.json` or `~/sfnx.json`, any path the service's
user can read), starting from a copy of `serve/sfnx.json`: its relative paths still resolve against the checkout,
wherever the file lives, so a pull never conflicts with it. `serve/run.sh /etc/sfnx/sfnx.json` tries it;
`make install CONFIG=/etc/sfnx/sfnx.json` makes it the service's from its next restart
(`sudo systemctl restart sfnx`), after checking it as a start would before touching the cards: its JSON and keys, the
sampling values, and the tokenizer, engine and vision files it names (`python -m front.check_config FILE` runs the same
check alone). A link stays a link, so repointing it switches configs at the next restart. The path may hold letters,
digits and `. _ / + -` only, as the unit's `ExecStart` takes it as is. The repository's configs are this
box's prod and the checks'.

Engine arguments in the JSON: `--native` (the model's first shard), `--mtp` (the draft layer's runtime files),
`--draft-vocab` (the tokens the draft layer may propose: `data/draft_vocab_en.bin`, 40,525 of them, or
`data/draft_vocab_code.bin`, 60,000 token IDs from the original vocabulary and the most-used tokens in public code and text, for some 13 MiB more a card. With a seed a sampled reply can come out with other words under another list, by the same distribution), `--max-context`, `--spec` (draft tokens a round), `--lookup` (the longest n-gram draft), `--batch`
(lanes), `--conversation-cache-mib`, `--vision`.

The front end reads these keys and stops at start on any other, naming it: `exe`, `args`, `cwd`, `env`, `lib_dirs`,
`log`, `gpu` (the cards, as `CUDA_VISIBLE_DEVICES`), `gpu_uuids`, `parallel`, `engine_silence_s`, `stream_silence_s`, `vision`, `stage`, `tokenizer`,
`model_name`, `host`, `port`, `api_key`, `allowed_hosts`, `api_monitor`, `sampling`, `reasoning_effort`,
`kept_texts`, `reads_in_order`,
`reasoning_budget_tokens`, `reasoning_close_retry`, `answer_room`, `fit_max_tokens`, `repeat_stop_tokens`,
`anthropic_thinking`, `keep_past_reasoning`, `maker_form`, `giveway_new_tokens`, `giveway_times`, `giveway_wake`, `capture`. The `vision` section takes `exe`, `cpu_exe`, `mmproj`, `model`, `gpu`, `threads`, `max_tokens`,
`min_tokens`, `cuda_device`, `flash_attn`, `fused_attention`, `overlap_encode`, `batch_crops`, `local_image_dir`, and `allow_private_image_urls`. It needs `--vision` in `args`.
See [image sources](#image-sources) for the default URL and file policy.
Unknown `sampling` keys stop the start too.

`gpu_uuids: true` (default off): the engine gets the cards of `gpu` by their UUIDs, which the front end asks nvidia-smi for at the start, and not by number. DeepSeek's
engine for eight cards takes nothing but eight full UUIDs, in its order: a number can come to mean another board. With `stage`, `true` is refused, for the two
processes get their cards by number; `false` is allowed there. Without `gpu` in the config any engine has
`CUDA_VISIBLE_DEVICES` as the environment gives it, so whoever starts the server can name the cards there instead.

`giveway_new_tokens: true` (default off): a long prompt read gives way to a waiting request (#656) by the tokens each
would read, not their prompts' lengths: the waiter's prompt less the longest start of it the engine holds (a
conversation's next turn), against what is left of the read by its last progress line, or before the first one what it
has to read, counted the same way. The engine holds what a batch slot holds and, with a conversation cache, the last
conversations answered, as many as there are slots, those that ran alone among them; one that its log says was evicted no
longer counts, and none does once part of that log was missed. A read with under 1,024 tokens to go gives way to nobody,
and none to a request that gave way to it. Off, a returning 150k-token conversation with a 100-token turn counts as 150k
and waits out any shorter cold read.

`giveway_times: N` (default 2): how often one read gives way. Beside a read of a minute, agents ask for dozens of short turns, and from the third on
they waited for its end. A request that has seen about eight others go first since it began to wait is the next one, so a long read among short ones comes to its end.

`giveway_wake: true` (default off): a request that comes to wait has the one that reads look at it at once, and one that begins to read looks for who waits already. Else that one looks at the read's progress lines and after every half second
without one, and a read gives way only between two pieces: who came in the last half second of a piece waited for the next one as well, 1.2 s on eight V100s.
There, with one short turn at a time behind a long read and two streams that write, 19 in 20 first words came within 1.90 s and not 2.22, and those sent in a piece's last 0.7 s within
0.95 s in the mean and not 1.50 (24 turns a side).

With `FNX_DS41_READ_LINE` a DeepSeek read that has only its last few tokens to go keeps its turn, whatever the settings here say: all it still waits for is its first token.

A read that gave way leaves its part in its lane, and nobody else's prompt is read there until it is back, or has gone. Only when the K/V pool runs short is such a
lane parked like any idle one: the part then comes back from the conversation cache. With the cache off (`--conversation-cache-mib 0`) the read begins anew.

`reads_in_order: true` (default off): requests that wait get their turn at the engine in the order they came. Without it whoever wakes first has it, which is close to chance, for everybody who
waits lines up anew every half second. Everybody stands in one line, whatever they wait for, and keeps that place when the engine is started again. Nobody has a turn who would find no free slot:
then a read that gave way, which has its slot, goes on. One whose client takes nothing any more is passed over after two seconds, and keeps its place for when it goes on.

A read gives way to such as have at most half as much to read as it has left. They go first, then the read goes on, and only then come the others. So two long reads do not take turns: the second one
begins when the first is through.

A long read that waits can therefore be overtaken by shorter ones that come later, but only while a read before it gives way to them, and within two limits. Each of them has at most half as much to read
as the one that waits, and all of them together read no more before it than it has to read itself. Both are looked at again when their turn comes, for what a prompt has to read can change while it waits:
once somebody else has taken the slot that held its conversation, all of it is to be read. So nobody waits for ever, whoever comes and whatever they turn out to cost. A read that has begun gets on by
at least one piece whenever those it let go first are through, unless the K/V pool has no room for it then, and gives way `giveway_times` times at most.

What there is to read are the new tokens with `giveway_new_tokens`. Without it the lengths of the whole prompts are compared.

With the first form of this setting, which put only those in order who wait for the control lines (whoever waited for a slot stood outside), beside a long read, with two streams that write and
three conversations of short turns (DeepSeek, eight V100s), 19 in 20 first words came within 2.5 s and not 5.8, the mean was 1.8 s and not 2.5, and the long read took 6% more time per prompt
token, for more of the short ones got in. This form has not been measured yet.

A DeepSeek request that reaches its thinking budget stops and goes on with a second prompt: its first one, all it has written, and a closing sentence. Its lane has
everything but that sentence, so there is next to nothing to read. Seldom, a request that waited for a slot takes this one in between. The second prompt is then read
again from its beginning in another lane: slower, never wrong.

Without a conversation cache only what a slot holds is known. A conversation that had the engine to itself ran outside the slots, so its next turn then counts whole:
one waited 67 s for another's read of 120,000 tokens. DeepSeek's `FNX_DS41_SERVER_SLOTS=1` keeps every request in a slot.

`kept_texts: N` (default twice the slots, and 4 at least): how many conversations' prompts the front end keeps as text and tokens. A returning conversation that is among them has only its new turn written and
tokenized, any other all of it again. With more agents than that taking turns it is always the one that comes back which has just been dropped: of the recorded turns of five agents one in
eight, of six one in three. With six conversations of 133,000 tokens on the server's own CPUs, preparing a turn takes 31 ms and not 196 (19 in 20) with 12 kept,
and 7 MiB more for all six. Agents with one long system prompt still take each other's place while it is more than half of each conversation, however many are kept. Then all that follows
the system prompt is done again: with one of 18,609 tokens 6 to 8 ms a turn and 26 at most (calculated from recorded turns).

`engine_silence_s` (seconds; 0: never): an engine that owes a request something and prints nothing for this long is ended, its
requests end with an error, and the next one starts it again, as after a crash (a `stage` pair ends the front end, whose unit
starts both). One stuck inside a CUDA call would hold every request for good: its process lives. With batch slots the default
is 120, and a second more for every 500 tokens of the prompt it is at that no progress line has told of yet: a prompt it holds
in its cache counts whole until then. Every line it prints counts, and nothing does while it is idle or loads. With one
request at a time the default is 300, and the first prompt chunk's time at 50 tokens a second. With batch slots its `log` gets
a report first, in 30 seconds at most: what was open, its threads' states, the stacks where gdb is installed and may attach,
the cards' use. To look at a stuck engine by hand, set this to 0 and take `nvidia-smi` and
`gdb -nx -batch -iex "set print frame-arguments none" -iex "set print entry-values no" -p PID -ex "thread apply all bt 16"`
(without those two settings a stack shows arguments, a prompt's text among them).
A request that is told to stop, for its client has gone, keeps its slot and its turn at the engine until the engine says that it is over, whoever waits for them: else the engine's next words
of it could reach the next request. An engine that doesn't say so within ten minutes is ended too, unless `engine_silence_s` is 0.

`stream_silence_s` (seconds; default 300, 30 at least, 0: never), with batch slots: the same for one request while the engine goes on with others. Behind a stream that writes on, one
that gets nothing more would wait for good, for every line of the engine counts for the limit above. That request ends with an error, the engine is told to stop it, and nobody else
notices. What is no silence: somebody's prompt, a second more for every 500 tokens read since the stream's last word or still to be read, though never more than for one prompt of full
length. And a wait that the engine knows of: with the K/V pool full, or prompts in line one behind the other (`FNX_DS41_READ_LINE`), or a read that goes on behind its answer
(`FNX_READS_IN_ROW`), it says every ten seconds who has to wait or is being read there (`BWAIT`). Once such a line has stood still for thirty seconds it names nobody any more: with the default, a prompt that is stuck in it ends after 330 seconds at most,
and a second for every 500 tokens still to be read. The value must not be shorter than one visit of such a prompt to a stage's cards, for nothing is said before that ends, and the
thirty seconds don't cover a slow one. So with an engine that has either of the two on (`INFO line=1`) it counts as 300 at least, and the log says so at the start; 0 stays never. (On eight
V100s the longest of 1,709 reads in line took 2.9 seconds for both stages.) That line counts for those requests only, not as a sign that the engine goes on. An older engine that doesn't
announce this (`INFO waits=1`) is not looked at request by request. In 8,479 turns that were recorded no stream stood still for more than 1.6 s.

When the K/V pool is full and everybody in it writes, the one that was let in last is paused: its conversation goes to the host's memory, and it waits for pages. Nobody new is let in until it has
gone on, for whoever came in before it would take the pages it waits for. (That is said of requests for a slot. A `GEN` of the engine's own protocol, which a client of its own may send, takes an idle lane
all the same.) With `FNX_DS41_POOL_POSITIONS=983040` that takes six conversations of 164,000 tokens on average that all write at once.
Flash-Next's on four cards grows to 2.5 million positions, more than six full contexts, and never gets there.

A client that takes not one byte for two minutes while there is something for it is treated as gone, though its connection stands: its request ends, and its slot is free. One that takes a
long answer slowly keeps it.

`capture: {"dir": "/abs/dir", "max_gib": 8}` (default off): each finished request's prompt and output token ids, with
the figures the server keeps for it (finish, reused tokens, prompt and decode times, drafts offered and accepted, the
sampling and how many requests were running), go to `dir` as JSON lines (`front/capture.py`), for offline work on a
deployment's own traffic (drafter training and replay). A writer thread does the writing, so a request only queues
its record (a full queue drops it, counted); a new file starts each UTC hour, a finished one is compressed with zstd
with long-distance matching (an agent conversation resends its history every turn), and the oldest files go once the
total passes `max_gib`. The directory is the server user's only (0700, files 0600): prompts hold what clients sent.
Needs Python 3.14 (`compression.zstd`). A malformed `capture` stops the start.

`stage` starts and supervises a Flash-Next 4+2 or 4+4 pair. It takes `exe` (`bin/sfnx_stage`, built for its cards), disjoint
`gpu` numbers, `split` (1..47), `args` (`--native MODEL [--mtp DIR [--draft-vocab FILE]]`), its own `env`, and optional
`cpus` (for example `18-26,54-62`). Both processes must name the same model. The front starts the stage first,
translates its arguments to the worker's positional form, and sets matching fresh `FNX_PIPE_ID` and
`/dev/shm/sfnx-pipe-PORT` paths. It sets `FNX_LAYERS=0,split` / `split,48` and the effective context and lane count
on both loaders; each retains its own GPU list and environment. Health requires both children and engine READY.
An unexpected child exit ends the pair and front; the unit supervisor restarts it. Request capture works through
the same front hooks. Without `stage`, the engine command and environment follow the existing path.

Staged K/V pages contain only local attention layers (and the last process's draft layer). `FNX_ARENA=1` in both `env`s
gives each process the arena ([docs/memory.md](memory.md#the-arena)): its own layers' experts all in VRAM, its pool
sized by what is left, and more pages lent from their slots as conversations grow. The two count a lane's pages alike,
and the first's pool takes no more than the last's could, lent ones included. Unset, both pools are fixed: the
position count the larger stage layout allows (~781K positions at split 34, 262144 context and six lanes, ~130K a lane at
equal lengths), reserved before the experts are placed, whatever VRAM is left beside it; `FNX_KV_MIN_POSITIONS` cannot
lower that. The host conversation cache does not increase live GPU room.

`split` decides more than the balance of the two stages: an expert the last stage's cards cannot hold is copied over
PCIe in every window that picks it, and read in place by prompts under `FNX_PF_STAGE_ROWS`. On 2 x 32 + 2 x 16 GB and
2 x 16 GB V100s with UD-Q4_K_XL, split 34 leaves 1,600 of the last stage's 7,168 experts in RAM; 36 with `FNX_ARENA=1`
leaves none, with room for 982K positions of K/V before the first lend and 4.0M with every lend: a code edit 316 against
368 tok/s, the first token after a 1,024-token prompt 1,400 against 502 ms. A stage leaves no experts in RAM by default
(`FNX_EXPERT_RAM_GIB` 0 there, 3 in one process).

`max_tokens` caps the whole completion, including thinking, the wrap-up, and the answer. The server may shorten
the cap to the remaining context (see `fit_max_tokens`). `reasoning_budget_tokens` (also `thinking_budget_tokens`)
caps model-generated thinking. Anthropic's `thinking.budget_tokens` also sets a thinking budget. A request can
override the configured budget, and a nonpositive request budget clears it. Thinking may finish on its own sooner.

The eight-card Qwen service profile sets `"answer_room": "capped_quarter"`. With no thinking budget, at completion
caps of 1,024 tokens or more the server reserves a quarter of the cap, up to 8,192 tokens, for the wrap-up and answer.
A positive thinking budget applies up to that cutoff. Every token written before thinking ends counts toward the
cutoff, including tools drafted inside the thinking. At the cutoff the wrap-up closes the thinking, and an open
drafted call stays in the reasoning as text. An explicit nonpositive request budget disables the automatic cutoff
in this mode.

Existing configs, including the DeepSeek profiles, keep the previous policy when they omit `answer_room` or set
it to `true`. They reserve a quarter of the completion cap, with a minimum of 512 and a maximum of half the cap.
That policy applies automatically at caps of 1,024 tokens or more and also limits explicit thinking budgets that
would leave less room. `"answer_room": false` disables the automatic cutoff and keeps the legacy limit on explicit
budgets. Set `"answer_room": true` in the eight-card Qwen profile to retain its previous policy.

`/slots` and `/metrics` share the `is_processing` admission count. Solo and queued requests occupy available places
in this count. The `/metrics` slot's `state` describes the engine's batch lane, and `outside_slots` counts active
requests outside those lanes.

`"maker_form": true` enables Qwen's `{"type": "function", "function": {...}}` tool definitions. The setting is
off by default and only supported with Qwen templates. Chat Completions renders each client's tool object as sent,
including key order and extra fields. Bare definitions are wrapped. Messages uses a function with `name`,
`description`, and `parameters` (from `input_schema`) in that order. Chat Completions and Messages keep each
tool list in the order the server first saw those names, so a reorder between turns does not invalidate the
cached prompt prefix. The Responses API wraps its function definitions in request order.

For Qwen, Messages token counts include each picture's template marker. Generation expands it into the
projector's image rows. Counting can finish while another answer is running and requires no picture encoder.

Quoted control markers deliberately encode as plain text, even in a tool definition. Text keeps its original Unicode
spelling for exact edits. Applying NFC would change decomposed text and can affect control markers after an image.
Completed empty assistant turns still follow the existing history rule. The maker template renders them, but presenting
empty replies as examples can lead Qwen to repeat them.

`keep_past_reasoning: true` (default off; DeepSeek only, the other templates always do): the reasoning of earlier turns
stays in a request without tools as well. DeepSeek's own encoder leaves out what comes before the last question then
(`drop_thinking`), and keeps all of it once tools are declared. A request can say it for itself on every API, and wins:
`"chat_template_kwargs": {"drop_thinking": false}`, or `true`; `null` is the same as not saying it, as for an effort or
a sampling field, and anything else is a 400. Kept, a turn's reasoning stays in the context for good,
and the next prompt begins with everything the engine holds; dropped, it parts from that at the last question. What
became of it is in each request's record (`/api/requests`, the monitor's "Earlier reasoning"), as counts: `replies`
in the request, those that `came` with reasoning, those `written` into the prompt, and `ours_without`: replies of ours
that were sent with reasoning and are here without it. They are told by the ids of their tool calls, so a reply that was
only text is not seen there, and the count does not say who lost it: another client may have had the conversation in
between. Blanks alone count as no reasoning. The journal says `ours_without` once a client, in requests with tools, and
once each form of reasoning that holds no text to read.

The front end's own environment (names kept from Strata): `STRATA_API_KEY` and `STRATA_ALLOWED_HOSTS` (as the config's
keys), `STRATA_DEBUG=1` (each reply's raw text in the journal; the unit sets it), `STRATA_LITERAL_STOP=0` (a stop token
quoted in a code span ends the reply after all), `STRATA_PARALLEL_SOLO=0` (a lane left alone stays in its batch slot),
`STRATA_KEEP_EMPTY_TURNS=1` (keep empty assistant turns in the prompt), `STRATA_ENGINE_READY_S`,
`STRATA_ENGINE_STALL_S`, `STRATA_VISION_READY_S`, `STRATA_VISION_ENCODE_S` (watchdogs, 0 = off),
`STRATA_MAX_BODY_MIB` (default 256), `STRATA_HTTP_BACKLOG` (default 256), `STRATA_BATCH_TRACE=1` (batch-slot trace).

### Image sources

Local files and private HTTP(S) image URLs are disabled by default for every model, including Qwen and DeepSeek.
Send data URLs or public HTTP(S) URLs. Each file read from disk or an HTTP(S) URL is limited to 32 MiB.
The URL limit is 60 seconds total per request, including DNS, redirects, and time waiting for a download slot.

To enable local files, set `vision.local_image_dir` to one directory. Files must be inside it, and symlinks are refused.
Set `vision.allow_private_image_urls` to `true` to opt into private URLs. The default checks the resolved addresses at
every redirect and refuses private, loopback and link-local addresses.

### DeepSeek image input

The eight-card profile can opt into a separate DeepSeek vision worker. [Build it, enable it and check image sizes](ds41-vision.md).

### Eight-card DeepSeek Q2 vision profile

Use `serve/sfnx-ds41-8card-q2-vision.json` with `make ARCH=70 FNX_MODEL=ds41 FNX_NCARD=8 bin/sfnx`
and the [Volta and CPU vision workers](ds41-vision.md).
The two four-card stages, mixed 32/16 GB card ordering, draft length, 262,144-token context and 6 GiB
parked-conversation cache carry over from the six-slot Q4 example. There are ten slots, with best per-agent
speed at about six active conversations.

For `FNX_DS41_ENGRAM`, use shards 4 and 5 of the
[Maya-XS GGUF](https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF/tree/main/Maya-XS).
Those shards hold the Q6_K Engram tables. Place them in `models/Engram-Q6_K-1214/`. For `FNX_DSPARK`, use the
[Unsloth BF16 DSpark GGUF](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/tree/main/dspark)
in `models/dspark/`.

| Setting | Difference from `sfnx-ds41-8card.json` |
| --- | --- |
| `--native` | First of the seven UD-Q2_K_XL shards under `models/UD-Q2_K_XL/`. |
| `--batch 10` | Ten slots on the same eight cards, up from six. |
| `FNX_DS41_POOL_POSITIONS=1966080` | Shared card K/V pool, up from 1,179,648 positions. |
| `--vision` | Enables image rows in the engine. |
| `FNX_DS41_VISION_RESERVE_MIB=2560` | Reserves VRAM for the worker on logical card 2. |
| `FNX_DS41_VISION_DRAFTS=1` | Enables text drafting for conversations that contain images. |
| `FNX_DS41_VISION_BULK=1` | Reads eligible image spans in bulk with vision routing and Engram bypassed. |
| `FNX_DS41_VISION_RESUME_BULK=1` | Resumes eligible text spans of an interrupted prompt with pictures on the bulk path. |
| `vision.exe`, `vision.cpu_exe` | Volta encoder and CPU fallback in `bin/`. |
| `vision.mmproj`, `vision.model` | Matching projector at `models/mmproj-F16.gguf` and the Q2 model path. |
| `vision.gpu: true`, `vision.flash_attn: "off"` | Uses the CUDA encoder with flash attention off. |
| `vision.fused_attention: true` | Opts DeepSeek into compensated CUDA attention. Use with `flash_attn` set to `"off"`. CPU uses blocked FP32 attention. |
| `vision.overlap_encode: true` | Gives DeepSeek a separate image queue and overlaps image decoding with the next image fetch. |
| `vision.batch_crops: true` | Encodes adjacent uncached DeepSeek crops in pairs when their fitted canvases match and each has at most 256 rows. Use with `flash_attn` off. |
| `keep_past_reasoning: true` | Keeps older reasoning on requests without tools as well. |
| `reasoning_effort: "high"` | Default when the client leaves effort unset. |
| `sampling` | Temperature 1.0 and top_p 1.0 unless the request overrides them. |
| `model_name`, `log`, `host`, `port` | Q2 model name and its own log, listening on localhost port 18097. Supply authorization separately when deploying. |
| `api_monitor: false` | Matches the deployed request-monitor setting. |

The two bulk settings were checked together in `1227-153102-join8d-retest`.

The deployment caps the container at 244 GiB (`--memory=244g --memory-swap=244g --ulimit memlock=-1`). This includes room
for the Engram page cache and the picture worker. Set `vm.compaction_proactiveness=0` on the host to avoid
proactive compaction around pinned engine memory. The JSON does not set container or host limits.

### Publisher FP8 Engram tables

Set `FNX_DS41_ENGRAM=/path/to/model.safetensors.index.json` to use the original FP8 Engram
tables from DeepSeek-V4.1-Flash-1214. When using a serving profile, replace the value of
`FNX_DS41_ENGRAM` in its JSON `env` object with the index path. Relative paths are resolved
from the profile's `cwd`. The lab scripts take the same setting through `hold.sh`.

Use the publisher index or an index with the four Engram weight and scale entries for layers
1 and 14. Keep shards 47 and 48 next to the index under the filenames it lists. Symlinks
are fine when their targets are visible to the engine. The other Safetensors shards are
unneeded. For Unsloth UD-Q2_K_XL, keep shards 1–6 of 7 and omit shard 7. For the Unsloth
UD-Q4_K_XL MXFP4 core, omit shard 8 of 9. Those omitted shards hold the combined GGUF
Engram table. The core supplies the token map and hash parameters. The engine checks
the pinned map fingerprint and both table shapes, then reads rows on demand.

Before serving, run `bin/ds41_engram_check --scan /path/to/model.safetensors.index.json` on the
model host. The scan reads all 768,022,850 rows and reports invalid FP8 codes, products
that overflow float32, and rows with all-zero weight and scale bytes. For all-zero
findings, compare the shard's SHA-256 with the publisher's. The GGUF-only
`serve/ds41/load_check.sh` refuses an FP8 index. See
[FP8 Engram verification](ds41-engram.md) for hashes and sampled row and metadata comparisons.

The stock profiles use their Q6_K GGUF donors. A comma-separated GGUF donor list also accepts
Q8_0. Reader counts, read-ahead and tracing apply to both sources. `FNX_DS41_ENGRAM_RANDOM=1`
requires per-layer tables and refuses a combined Q8_0 table.

### The eight-card DeepSeek profile, line by line

What `serve/sfnx-ds41-8card.json` has on beyond the basic settings of [ds41-speed.md](ds41-speed.md), and the run that stands behind each line. Eight cards, 24 and 25 December 2026. "The same": as without the
line, bit for bit, with experts that stay where they are.

| Line | What it brings | The answers | Run |
|---|---|---|---|
| `FNX_DS41_RING=3`, `FNX_DS41_WINDOW_FAST=1` | a decode window 4 to 11% shorter | the same | `1224-130741-rest` |
| `FNX_DS41_WITNESS_APART`, `_SHARED_PLANES`, `_LOADS_FIRST`, `_WEIGHTS_ONCE`, `_SHARE_ONE`, `_LEAN_ATTENTION` | another 2 to 4% | the same | `1224-130741-rest` |
| `FNX_DS41_DRAFT_AHEAD` | a draft a fifth to a third shorter | the same drafts | `1224-054340-rest`, `1224-130741-rest` |
| `FNX_DS41_ASK_NARROW`, `FNX_DS41_ONE_FENCE` | 0.22 and 0.13 ms less a window | the same | `1224-130741-rest`, `1224-142417-ask`; the times: `1224-084353-store`, `1224-090153-ask` |
| `FNX_DS41_ADAPT_LEAD=5` | 0.86 ms less a window with two writers, half as many experts moved | as moved experts leave them | `1224-070056-placement-own2lead5` |
| `FNX_DONE_EARLY` | the end of an answer 18 ms sooner | the same | `1224-055522-w30-astra`, `1224-115637-arm8-one-astra` |
| `FNX_JOIN_AT_ONCE=500` | the first word 28, 53 and 69 ms sooner beside one, two and four who write | 96 of 96 as when asked alone | `1224-081629-w32-third`, `1224-203800-mixed98` |
| `giveway_wake` | the first word of a short turn beside a long read 0.3 s sooner in 19 of 20 cases | last bits may differ, as with every read that gives way | `1224-081629-w32-third` |
| `FNX_DS41_H_INSIDE`, `_GRID_CARRY`, `_QUERY_ONCE`, `_DRAFT_CARDS` | a window 1.1 to 2.7 ms shorter in five sets of one to three writers, of 15 to 35 ms | the same tokens, bits and scores | `1224-223537-closing-win1` |
| `FNX_DS41_SHORT_JOBS`, `_BULK_UNPACK` | reads of 48 to 1,100 tokens 2 to 10% shorter (twelve lengths, once each) | the same | `1224-223537-closing-win1` |
| `FNX_DS41_TILE_BY_KEY=2048` | does something in chunks of 2,048 rows and more alone: with the two above 118,000 tokens took 38.9 s and not 39.1 (once each) | the same | `1224-223537-closing-win1` |
| `FNX_DS41_BULK_CPU_US=0,80,10,8192` | with nobody beside them, against the first profile's `141,65,22.5`: reads of 513 to 1,024 tokens 11.5% shorter (55 of 55), of 1,025 to 2,048 9.5% (22 of 22), of fewer 1% at most. Beside three writers, against `141,65,22.5,1024`, which has prices for chunks of up to 1,024 rows as well: the first word of prompts of 1,100 to 2,000 tokens 3.4% sooner (±1.1, 15 of 15), that of 300 to 900 as soon, the same work in 1.1% less of the streams' time (±0.6). Every second prompt was that long there, of agents' prompts 8% are: worth 0.3% at most in daily use | as near to those before as moved experts leave them: 0.92 and 1.03 times as far, 1.25 allowed | `1224-224633-gate-both`; beside writers the lab `1225-070620-r2-prices-beside` |
| `FNX_DS41_POOL_POSITIONS=1179648` | six conversations of up to 196,000 tokens fit beside each other, not of 164,000. Past that one is put away and another fetched back at nearly every reply: a fifth fewer turns with six agents | the same | `1224-164528-arm8-best`; short of room with 983,040: `1224-095506-arm8-line-six` |
| `FNX_DS41_READ_LINE=2` | the next short read begins on the first stage while the last one is on the second. On and off in turn within each run: 8.5% more turns an hour with four agents (+3.2 to +15.0), 5.7% with six (+3.5 to +8.6), 0.1% with two (-2.9 to +3.4); 19 in 20 first words 32% earlier with four and 48% with six. A writer's longest pause was 0.86 s, but pauses over half a second come more often: 19 and not 12 with four agents, 85 and not 49 with six | the same as one after the other | the lab `1224-234106-line-lab-3`; `1224-234634-arm8-line-four3`; `1225-000814-arm8-line-six3` and `1225-003120-arm8-line-six4`; `1225-004643-arm8-line-two3`; streams side by side `1224-232906-mixed-line` |

**What it costs.** The larger pool takes 100 MiB more of each card of the first stage and 67 of the second's, the drafter's part 52 MiB of three cards: 8,231 experts in VRAM and not 8,263.

**Together.** The first eight rows have been served as the first profile (`1224-203800-mixed98`, `1224-205026-profile8`, `1224-213325-hour`). All rows have been served together but for the read prices, which were
`141,65,22.5,1024` (`1224-164528-arm8-best`, `1224-170244-arm8-best-omni`), on a build from before these parts came into `main`, with an older form of prompts in line. The runs of today's form had the
first profile's settings and prices, without the kernels and the drafter's part above; together with those they leave the same bits as prompts one after the other (a lab with other prices,
`1225-021334-r2-reads-alone`). With every line as it stands here the whole has passed the run of streams side by side (`1225-044741-mixed-served2`: no word of another stream in 194,971 characters, 96 of 96
answers as when alone, 136 prompts right behind another one); for its hour with four agents see #109. A server gets the kernels only with all the rest as it is here: the engine compares what it really has, not the
settings' names (`not_as_served` in `src/ds41_sets.hpp`). Three things may differ: the prices of those served runs, no prompts in line, and a smaller pool, down to 983,040.

## Card count

`FNX_NCARD` is a build setting: `make FNX_NCARD=n` builds for n cards (default 3, prod), and the engine refuses to start
unless exactly n cards are visible (the config's `"gpu"`). `build/ncard` records the count `build/` was made for; a
make with another count rebuilds everything. The Makefile and `src/card_split.hpp` accept 2, 3, 4, 6 and 8: the
counts that divide the 24 query heads and 48 recurrent value heads evenly, leave every card at least one 32-value block
of each expert's FF width, and need at most eight CUDA peers a card. Every layer splits by one rule
(`src/card_split.hpp`), which a static check holds to the two- and three-card splits the bases were made with:

| Cards | Recurrent heads a card (value / key) | Experts' FF slices | Query heads a card | Status |
| --- | --- | --- | --- | --- |
| 2 | 24 / 8 | 320 each | 12 | measured ([docs/benchmarks.md](benchmarks.md#two-cards-and-one-card)) |
| 3 | 16 / 6 (key heads 5 and 10 on two cards) | 224, 224, 192 | 8 | prod |
| 4 | 12 / 4 | 160 each | 6 | builds; untested on hardware |
| 6 | 8 / 3 or 4 (key heads 2, 5, 10 and 13 on two cards) | 128, 128, 96 x 4 | 4 | builds; untested on hardware |
| 8 | 6 / 2 | 96 x 4, 64 x 4 | 3 | builds; untested on hardware |

K/V is dealt by position (blocks of 4 positions, card j % n) and the vocabulary in ranges of ceil(vocab / n) tokens, the last card's
shorter, on every count.

**The experts' FF split** (cards of unequal VRAM) is chosen at load, in 32-value blocks a card (Flash-Next: 20 in all;
a card's count is also its share of the experts' compute). The heads, K/V and vocabulary stay even. One line at load
says which split and why (`fnx: FF split ...`).

| Setting | Effect |
| --- | --- |
| `FNX_FF_BLOCKS=a,b,...` (env) | this split, one count a card, each 1 to the build's maximum, summing to FF / 32 (`7,7,3,3`, `8,8,2,2`) |
| `FNX_FF_BLOCKS=auto` (env) | chosen from each card's free VRAM before the load ([src/ff_split.hpp](../src/ff_split.hpp)): if some split holds every expert in VRAM beside `FNX_KV_MIN_POSITIONS` of K/V and the reserve, the one with the smallest largest count (then the most K/V room on the tightest card); else counts in proportion to each card's room, and each card puts its own share of the coldest experts in RAM for that K/V. 2 x 32 GB + 2 x 16 GB V100s: 7,7,3,3 for UD-IQ4_XS (fits) and UD-Q4_K_XL (does not). `bin/split_plan MODEL.gguf FREE_MIB,...` prints it on the CPU |
| `FNX_KV_MIN_POSITIONS=N` | auto: the K/V pool's smallest own pool, in positions (plus the lanes' blocks). Default the context |
| `FNX_SPLIT_OVERHEAD_MIB=N`, `FNX_SPLIT_BLOCK_MIB=N` | auto's estimates: a card's VRAM past its dense weights (default 2800, calibrated on V100s), and a block's buffers past its weights (default: the prompt path's, ~14 MiB) |
| `make FNX_FF_BLOCKS=a,b,...` | the build's default split (unset: even) |
| `make FNX_FF_AUTO=1` | auto the default (not with `FNX_FF_BLOCKS`) |
| `make FNX_FF_MAX_BLOCKS=n` | the widest slice a card may take, what the down kernels' buffers are sized for: default 12 (clamped to the even slice and FF / 32 - (n - 1)) |
| `make FNX_STREAM_WEIGHTS=1` | a window's wide weight reads marked as read once, so that they leave L2 before the next kernels' code does ([src/weight_load.cuh](../src/weight_load.cuh)); unset, the default: read as anything else. The same bits. One stream on six V100s: +1.8 to 1.9% on code, +0.4% on prose |

A lab holder slices the experts by its split: `FNX_FF_BLOCKS=... tools/lab.sh start`; a worker refuses another split.
Validating a count: [docs/verification.md](verification.md#other-card-counts).

## Eight-card Qwen service profile

Select `serve/qwen8-service-opt-in.json` explicitly. Build both stage executables with
`make ARCH=70 FNX_MODEL=fnx FNX_NCARD=4 bin/sfnx bin/sfnx_stage`. The first stage uses cards 0–3 and layers
0–25. The last stage uses cards 4–7 and holds the head and draft layer. Both stages use the UD-Q4_K_XL model,
Q4_0 draft experts, the RAM n-gram table and the bundled `data/draft_vocab_code.bin`. Supply the draft runtime
at `data/mtp-rt`. The profile binds to 127.0.0.1 on port 18290.

- Both stages enable `FNX_GRAPH_BY_ROWS=1`, `FNX_HC_SHARE=1` and `FNX_QSA_PICK=1` for decode.
- Both stages use `FNX_PF_SUM=256` and `FNX_PF_BRIEF=600` for short prompt reads, and
  `FNX_PF_HC_ROWS=2` and `FNX_QSA_SPLIT=1` to distribute prompt work across cards.
  Longer reads use the default 4,096-row chunk size with `FNX_PF_PASS=2`.
- The first stage sets `FNX_JOIN_AT_ONCE=1` and `FNX_READS_IN_ROW=2` so it can hand a completed read
  to decode or start another read while the last stage finishes the first one.

### Eight-card Qwen SWE profile

`serve/qwen8-swe.json` uses the same two-stage build, six slots, 262,144-token context, expert ranking
and engine tuning as `qwen8-service-opt-in.json`. Both stages take the Q4_0 draft runtime, including
`experts-q4_0.bin`, from `data/mtp-rt`. Adjust `gpu` and `stage.cpus` to the host's NUMA layout.

| Setting | Difference from `qwen8-service-opt-in.json` |
| --- | --- |
| `--conversation-cache-mib 49152` | 48 GiB of parked conversations, up from 24 GiB. |
| `maker_form: true` | Uses the maker's Qwen tool-call form. |
| `reasoning_effort: "medium"` | Default effort when the client leaves it unset. |
| `sampling` | Temperature 1.0, top_p 0.95, top_k 20 by default. |
| `answer_room: false` | Disables the automatic answer-room cutoff, matching the effective benchmark config. |
| `log`, `api_monitor: false` | Its own log and the benchmark's request-monitor setting. |

At 48 GiB of conversation cache the benchmark used a 184 GiB container limit
(`--memory=184g --memory-swap=184g --shm-size 6g --ulimit memlock=-1`), with room for temporary
allocations when parking a conversation. The two stages use about 0.7 GB of shared-memory rings, which
exceeds Docker's default 64 MiB `/dev/shm`. Set `vm.compaction_proactiveness=0` on the host for this profile too.

## Model

`FNX_MODEL` is a build setting like `FNX_NCARD`: `make` (`FNX_MODEL=35b`, the default, prod) builds for
Qwen4-35B-A3B (below), `make FNX_MODEL=fnx` for Qwen3.8-Flash-Next, `make FNX_MODEL=27b` for Qwen3.8-27B, the dense model of the same family (64 layers, 48 recurrent and 16 attention,
width 5120, a 17,408-wide FFN, Q8_0 only). `build/model` records which `build/` was made for; another rebuilds
everything. Every model runs on one Engine (`src/engine_common.cu` for what they share, `src/engine_parts.hpp` for what
each brings); the 27B's layers and prompt path are `src/s27_engine.cu` and `src/s27_prefill.cu`, and its differences
in other shared files sit in `#if FNX_27B` blocks. So `bin/sfnx`, the front end, `bin/batch_test`, `bin/sample_test`
and `bin/fnx_run` serve and check it unchanged; the lab holds Flash-Next or the 35B (the 27B loads plain, ~30 s).

How the 27B splits, on two, three or four cards (`FNX_NCARD`; the Makefile refuses another count for it, as a card's
query heads would read unequal numbers of KV heads). Two and three are measured, four builds and has never run:

| What | How |
| --- | --- |
| Recurrent layers | by heads, as Flash-Next (same 16 key / 48 value heads) |
| Attention | by heads: 12, 8 or 6 query heads a card and the 2, 2 or 1 KV heads they read, K/V for every position on the card that reads them; no exchange until the output projection's sum |
| FFN | by FF width, in 32-value blocks (272 a card on two, 182 / 181 / 181 on three, 136 on four) |
| Output head | its share of the vocabulary per card |
| Draft layer | the GGUF's own nextn block (`--mtp nextn`), split as a trunk layer; its head the draft vocabulary's rows |
| Sums | three fp16 values a word around the ring (`src/s27_ring3.cuh`) |

Its settings: `FNX_KV_RESERVE_MIB` (default 1024: VRAM kept from the K/V pool for graphs, cuBLAS and the lanes' tables;
the pool takes the rest, ~490k positions at 1024), `FNX_KV_PAGES` (a pool of that many 256-position pages instead),
`FNX_PF_ROWS` (prompt chunk rows, as Flash-Next), `FNX_PF_SCORE_MIB` (the prompt attention's scores' room a card,
default 256), `FNX_PF_SCORES` (those scores as `f16`, the default, or `f32`: [docs/benchmarks.md](benchmarks.md#qwen38-27b)),
`FNX_RING_F32=1` (decode's sums as fp32 through Flash-Next's ring; it measured no closer to llama.cpp,
[docs/verification.md](verification.md#the-27b)), `FNX_PF_WINDOWS=1` (a check: a prompt through decode windows). Its
K/V is f16 (llama.cpp's default): `FNX_KV8=1` is refused, as is any of Flash-Next's settings for what the 27B has
not (experts, the arena, hyper-connections, QSA, that prompt path's knobs).

**The 35B** (`make`, `serve/sfnx.json`; prod) is Qwen4-35B-A3B at Q8_0: Flash-Next's layers at
smaller shapes (40 layers, width 2048, 256 experts a layer of FF 512, top 8; 32 value heads in the recurrent layers,
16 query heads in attention). It is Flash-Next's engine and lab, with its differences behind `#if FNX_35B`; every
Flash-Next setting applies. What differs:

- **Its draft layer is the GGUF's own** (`blk.40`, `--mtp nextn`), with Flash-Next's draft vocabulary. Its hidden input
  is normalized one hyper-connection stream at a time, as llama.cpp does for this model.
- **Its splits are uneven on three cards**: value heads 11 / 11 / 10, query heads 6 / 5 / 5 for the attention's merge
  and output projection, the experts' FF width in 32-value blocks (6 / 5 / 5). Two and three cards are measured; four,
  six and eight build and have never run.
- **Its quants**: Q8_0 (the config's: within its exactness bar on every prompt, and within 11% of UD-Q4_K_XL's
  decode), UD-Q6_K_XL and UD-Q4_K_XL (point `--native` and the vision `model` at the other's GGUF, e.g.
  `models/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf`), each with its own exactness bar. On two cards
  only UD-Q4_K_XL has run: Q8_0's 56 GB would leave ~2 GB a card for K/V and scratch with every expert in
  VRAM (an estimate), so it likely needs some in RAM (`FNX_EXPERT_RAM_GIB`) or a shorter context; unmeasured.
  A GGUF that stores its dense matrices (the hc reads, the mixers' projections, the shared expert, the head) in 16 bits,
  such as Unsloth's UD-Q8_K_XL, runs them as stored: F16 as is, BF16 held as F16 (exact for every value in F16's normal
  range; a value past 65504 refuses the file, values under 2^-14 round to F16's subnormals and the load line counts
  them), read on f32 activations in decode and on f16 in prompt reading (as llama.cpp's cuBLAS path); each matrix by its
  own type, so a Q8_0 hc down beside a BF16 hc up (as in the UD-Q8_K_XL) runs too. Those matrices are read in full every
  token, so such a file decodes slower than Q8_0 (the UD-Q8_K_XL: 356 / 167 / 138 tok/s on the edit, code and prose,
  against Q8_0's 487 / 244 / 187). Its draft layer's experts, if 16-bit, are rounded to Q8_0 (the draft only picks which
  tokens are tried; the main layers check them). F32 dense matrices are refused. Other types are refused as they load,
  naming what they hold that the engine cannot run (`src/moe_types.hpp` lists the experts' types). The 27B runs Q8_0
  only.
- **Its experts' down matrices** (Q5_K and Q6_K in the UD-Q4_K_XL) are repacked at load into split-friendly layouts of
  the same values (`tools/ks_check.cpp` checks the repack against the GGUF's own dequantization).
- **Every expert sits in VRAM by default** (`FNX_EXPERT_RAM_GIB` defaults to 0 here: Q8_0 takes ~11 GiB of experts a card
  on three, UD-Q4_K_XL ~7). A box with less VRAM can put the coldest in RAM, ranked by
  `data/expert-routes-35b.bin`: the 35B's routing tallied while it served 61 changesets of the code-review panel
  behind Flash-Next's profile, each as a review request (their patch and reviews read, a 1,536-token reply).
- **Its references** come from llama.cpp a274a3948 or later, the first with its fused tensors and its `qwen4`
  pre-tokenizer: the reference tools and the picture encoder link `llama.cpp-qwen4/` (`make LLAMA_REF=path` for
  elsewhere), while the engine's kernels keep a37cc46's headers. The front end's tokenizer is `data/tokenizer-35b`,
  packed from the GGUF (`tools/tokenizer_pack.py`).
- **The front end** knows the 35B's chat template (its tool-call ids, its `xhigh` reasoning effort) and refuses a
  template it does not know.

**Mistral 5 Nano** (`make FNX_MODEL=nano`, `serve/sfnx-nano.json`; NemoChonk-Nano-95B-A7B, GGUF architecture
`nemochonk`) runs on the shared engine with layers of its own (`src/nano_*`). Its shapes and how it divides over the
cards are `src/nano_model.hpp`: 40 blocks, 32 of them GDP (a gated delta rule of 3 updates a token, 24 heads, split by
heads) and 8 MQA (16 query heads over one K/V head of 256, no rope, an indexer keeping 2,048 positions; query heads
split, the K/V on every card), 28 with 512 experts (top 10, MXFP4, in a 768-wide latent; each expert's FF width split)
and 4 with a dense FFN, three residual streams of 3072. The build makes `bin/sfnx`, `bin/sfnx-vision`, `bin/fnx_run`,
its contract's programs and tests, and refuses every other program by name.

- **What it runs**: Unsloth's UD-Q4_K_XL (dense matrices Q8_0, experts MXFP4) with its draft block from
  `mtp-…-Q8_0.gguf` (`--mtp`), f16 K/V (`FNX_KV8` refused), fp16 sums. Two and three cards are measured; 4, 6 and 8
  build and have never run. A file whose dense matrices are not Q8_0, or whose experts are not MXFP4, is refused as it
  loads, naming the tensor.
- **Its prompt path** reads passes of two 2,048-row chunks, the second on buffers of its own, each layer's sums on the
  copy engines so one chunk's sum runs beside the other's compute. `FNX_NANO_STAGES=1` times a window's or a chunk's
  stages on card 0 (chunks then run one at a time).
- **Experts in RAM**: `FNX_EXPERT_RAM_GIB=G` (default 0: every expert in VRAM) keeps the coldest G GiB in page-locked RAM,
  ranked by `FNX_EXPERT_PROFILE` (default `data/expert-routes-nano.bin`: Nano's picks over 45 code-review requests of this
  repository's own files). A window copies the experts it picks into VRAM slots first (the shared CLOCK cache); a prompt
  chunk reads them in place. A card whose weights do not fit says so and names this setting. `FNX_ARENA` is refused (the
  K/V pool does not borrow expert slots).
- **Pictures**: `--vision` with a `vision` section naming `mmproj-F16.gguf` (pixtral): each picture is a run of `[IMG]`
  cells, the encoder's rows with an `[IMG_BREAK]` row between rows, then `[IMG_END]`. `serve/sfnx-nano.json` runs the
  encoder on card 2 and keeps 2 GiB a card beside the K/V pool (`FNX_KV_RESERVE_MIB`).
- **The front end** knows Nano's chat template (mistral_common v15): no way to turn thinking off (a client's "none" gets
  its low level), the effort in `[MODEL_SETTINGS]`, its `[TOOL_CALLS]name[ARGS]{…}` calls, and the GGUF's sampling
  (temperature 1.0, min_p 0.005) when nothing else sets one.
- `bin/nano_probe MODEL.gguf [DRAFT.gguf]` holds a file to the contract on the CPU (every tensor's type and shape,
  every key the engine reads, a tensor it does not know refused) and prints the blocks and each card's share. Unsloth
  ships the draft block as a GGUF of its own: its output head and embeddings must be the main file's byte for byte.
  ggml-org's MXFP4 GGUF carries the draft block inside. `bin/nano_contract_test` runs the contract on the layouts of
  those files (`data/nano-layout/*.txt`, written by `tools/gguf_layout.py`) on every card count, and on copies broken
  one way at a time.
- Its references come from llama.cpp 3ea58b12 or later (Nano's support and its draft block in the GGUF): the
  reference tools link `llama.cpp-nano/`. Its tokenizer is llama.cpp's, so a prompt is `llama-tokenize -m MODEL
  --ids -p TEXT` through `tools/ids_prompt.py`: `ref/nano1.bin` (21 tokens of plain text, no chat template),
  `ref/nano_edit1.bin` (a code edit in its chat template, 641 tokens) and `ref/nano_long6k.bin` (5,999 tokens). The checks: [docs/verification.md](verification.md#mistral-5-nano).
- **Pipeline stages** (`src/pipe.hpp`, `src/engine_stages.cu`; Nano's engine, and ds41's to come; off by default, not
  yet run on the box's six cards): `FNX_STAGES=0-3:0-30,4-5:30-40` (stage by stage, cards `a-b` : blocks `lo-hi`, hi not
  included) runs one process's cards as stages, each stage's blocks split over its own cards with its own ring, a
  window's rows (its three streams, the last block's pending write folded in) handed from one stage to the next
  through page-locked host memory both map (no peer access crosses the box's sockets), each sending card its share of
  the rows. The first stage embeds the tokens, the last runs the head and the draft block. Batched windows launch and
  finish apart (`Engine::launch_rows` / `finish` / `commit_rows(ticket)`; `BatchDecoder::launch` / `settle`), so one
  lane group's window runs on the later stage while the next group's runs on the stage before: `FNX_STAGE_SLOTS=1..4`
  windows in flight (default 2 with stages; each slot holds a window's snapshots, logits and head read on every card),
  `fnx_run lanes_decode` with `FNX_PIPE_GROUPS=G` lane groups (default 2 with stages). Prompt chunks run stage by
  stage, the first stage on the next chunk while the later ones read this one. A Nano stage takes two cards or more
  (its attention holds eight query heads a card). `FNX_GRAPH_SLOTS=1..4` keeps that many graphs a window size (default
  one more than the windows in flight with stages, 1 without) so alternating groups do not capture again. `FNX_NANO_TWINS=0` drops the prompt path's twin
  buffers (~1 GiB a card: the whole model on four cards with two of 16 GB; with stages there are none).
  `FNX_PROBE_STAGES=k,..` makes `bin/nano_probe` print each split's weights a card. The two-process prototype's replay
  driver `tools/fnx_pipe.cpp` stays on branch nano-pipe and still replays runs recorded here with `FNX_REC=FILE`.
- **Two processes** (ds41 WP5b; `src/pipe.hpp`, `src/pipe_chan.hpp`, `tools/sfnx_stage.cpp`; Flash-Next's engine, the
  35B's too; off by default): Flash-Next's kernels take the card count at compile
  time, so its 4+2 runs as two processes, each a build of its own card count running one stage on all its cards.
  `FNX_LAYERS=0,34` on the first (sfnx or fnx_run as always: it embeds, and its engine carries every call over) and
  `FNX_LAYERS=34,48` on the last (`bin/sfnx_stage MODEL [DRAFT_DIR]`, built with its own `FNX_NCARD`: the head and
  the draft layer), the same `FNX_PIPE_SHM=PATH` (the file both map: the windows' and prompt chunks' rows, the command
  and result rings; ~0.7 GB at prompt chunks of 4,096 rows, so a container needs `--shm-size`) and `FNX_PIPE_ID`. The
  first's engine sends each window's rows (the last layer's pending write folded in) through the file, its calls in
  order (lanes, windows, commits, prompt reads in its chunks, saved states kept under ids, images' cells), and waits
  for what only the last has (the head's tokens, `top_tokens`, `last_logits`, the draft layer's tokens). Two lane groups
  interleave as with `FNX_STAGES` (`FNX_STAGE_SLOTS`, default 2 on the first, 1 on the last); a window is committed before
  the next is finished. The server keeps both groups in flight across decode steps, draining before prompt chunks,
  parking, cancellation and shutdown. Saved states report the last process's bytes back to the first, so
  `--conversation-cache-mib` counts both halves, including the memory held on node1. A conversation brought back decodes
  on once both halves are in; one that fails stops the pair, and the front end starts it again.
  A picture's rows go into the first stage alone. The last stage has its cells, for the positions, and its draft layer
  reads the model's image token there in place of the picture: drafts right behind a picture may be worse for it, the
  reply is not, since every draft is judged by the model.
  Each process can use `FNX_FF_BLOCKS=auto`, which budgets its owned layers and the head and draft experts only on
  the last process. The arena is off unless `FNX_ARENA=1` on both (above, `stage`), `FNX_PF_ROWS` the same
  on both. `FNX_PIPE_WAIT_S` (default 1800) bounds the waits for the other process to load, `FNX_PIPE_REPLY_S` (default
  60) every other one: an answer, a free slot in the links, the other half of a saved state. That time does not run while
  the other process reads a prompt under a watch of its own (`FNX_PF_WAIT_S`), and at a fifth of its pace while a signal or
  a debugger holds that process still; and no second counts in which this one was held still itself. A process that hangs, or
  that ended without its parent noticing, ends the pair with a message in place of a wait without end; only the last
  stage waits for its next call as long as it takes. Once either gives up on the other, both are done: each ends at its
  next wait, whatever is ready for it, so a process that hung and runs again carries out nothing of what it was sent, and
  a server that decodes nothing looks every 5 s. A prompt goes to the last
  stage a pass at a time; while other lanes decode beside it, each pass is told after the windows of its progress calls,
  which then wait only for what the last stage has left of the pass before (`FNX_PIPE_TELL=0`: before them, and the two
  stages take turns). Unset, a build is the one it always was.
  **Windows ahead** (`FNX_AHEAD=1` on the first; default 0): a lane that decodes alone leaves the first stage idle while
  the last has its window. The first then starts the lane's next window on a guess: that every draft of this one stands,
  that the draft layer (or a lookup) has the token after them right, and drafts from there on. If so, that window is the
  next one, part of it done already; if not, the lane goes back to the rows that stood. The reply is the model's either
  way: the guess's first token is judged as a draft in its place would be. The pages a wrong guess took go back to the
  pool in both processes, and nothing reads what it wrote in the ones the lane keeps before that is written over. A
  guess's layers go to the cards `FNX_AHEAD_CUT` (default 2; 0: all at once) at a time, and once it is wrong no more of
  them do, so it costs the next window next to nothing; `FNX_AHEAD_MIN` (default 0.1) is the least chance of holding a
  guess is run for (2: none is). With two lanes or more decoding the stages already work on two windows, and no guess is
  made. `bin/fnx_run MODEL ahead` checks the rows' logits against plain windows', byte for byte.
- **The CPU expert tier** (ds41 WP6, `src/nano_tier.hpp`; off unless `FNX_CPU_POOL=1`, which needs `FNX_EXPERT_RAM_GIB`):
  the experts placed in RAM are computed by the CPU pool where they sit (a block-major NUMA arena, one part a node),
  not copied into VRAM on a miss. Placement ranks experts by smoothed decode share per byte (Maya's queue,
  `src/expert_tier.hpp`); each window's cold experts go to the pool as one entry each with every row that picked them;
  card 0 adds the pool's part before the block's sum, and a block with no cold pick never waits; between windows heat
  admission swaps a hot cold expert in for its block's coldest resident. Prompts read through windows (no prompt path),
  and there are no per-card host copies. `FNX_CPU_POOL_THREADS` (a part's threads; default its node's cores less one), `FNX_CPU_POOL_SPARE` (so many of its last cores it leaves alone; with
  twice the other cores for `_THREADS` both threads of each compute),
  `FNX_CPU_POOL_NODES=a,b` (the arena's parts; default every node the process may use), `FNX_CPU_POOL_WAIT_MS` (card 0's
  wait for an answer, default 1000), `FNX_CPU_POOL_CALIB=0` (skip the load-time calibration), `FNX_TIER_ADMIT=0` (no
  swaps), `FNX_TIER_INFLIGHT` (swaps at once and spare slots a card, default 8), `FNX_TIER_MARGIN` / `_PLUS` / `_DECAY`
  / `_DECAY_ROWS` (the rule: in when heat > 1.25 x out's + 1, heat x 0.9 every 256 rows), `FNX_TIER_COPY_IDLE=1` (swap
  copies only between windows). The `sfnx: slot N: cpu tier: ...` line after each request gives the hit rate, the calls
  to the pool and the CPU-exposed ms a window by block. `data/expert-routes-ds41.bin` is ds41's profile in the same
  format, made of our own recordings (`data/ds41-start/README.md`).

## Engine settings

The ones that change results or are worth knowing. The rest are kernel-level tuning knobs — `grep -rn 'FNX_' src tools`
— and each throws on a value outside its range rather than clamping it.

**Experts and the arena**

| Setting | Effect |
| --- | --- |
| `FNX_ARENA=0` | turn the arena off: the pool is fixed and conversations park instead of borrowing expert memory. On unless set — prod sets nothing for it, `serve/sfnx-q8.json` sets 0 |
| `FNX_ARENA_RESERVE_MIB=N` | VRAM held back for what is allocated after the arena: the window graphs captured at first use, cuBLAS's workspaces, the lanes' page tables. The engine's own kernels (38 MiB) are loaded at its start and come off it, as they were a part of it. The decode and prompt buffers and the draft layer are allocated before the arena is sized, so they need no share of it. Default 512: those took ~270 MiB a card on three cards and ~340 on two, through one to six lanes with batched drafts and a 114k prompt; 768 on a first stage with `FNX_AHEAD=1`, which captures a lone lane's windows twice. The default stays 512 even though it also sets the ceiling `FNX_ARENA_OWN_CAP=vram` (the default) fills the own pool's tightest card to — prod already runs it. A config whose `vision` section shares a card with the arena (`serve/sfnx.json`, `-fnx`, `-gap`, `-4card`) needs more: with only 512 free, the picture encoder fits once at startup but not if it restarts later (the arena has since grown to fill the gap), and pictures move to the CPU for good — `serve/sfnx-q8.json` also has a `vision` section but is not exposed this way, since it sets `FNX_ARENA=0`. `serve/sfnx.json` raises it to 2560, as `serve/sfnx-27b.json` and `serve/sfnx-nano.json` raise their own `FNX_KV_RESERVE_MIB` to 2560 and 2048 for the same reason; `-fnx`, `-gap` and `-4card` have not been changed |
| `FNX_ARENA_BASE_PAGES=N` | the pool's own pages, fixed — for the checks |
| `FNX_ARENA_OWN_CAP=ctx` | cap the pool's own pages at the context's and the lanes' blocks, as before; default `vram`: every page the tightest card holds past its slots and the reserve |
| `FNX_EXPERT_RAM_GIB=N` | keep the coldest N GiB of experts in page-locked RAM. Needs `FNX_EXPERT_PROFILE` |
| `FNX_EXPERT_PROFILE=FILE` | the routing profile ranking expert coldness (`data/expert-routes.bin`; the 35B's `-35b`, Nano's `-nano`) |
| `FNX_ROUTE_COUNT=1`, `FNX_ROUTE_FILE=FILE` | tally routing to write a profile: decode and prompt picks weighted equally per byte |

**The n-gram table** (`per_layer_token_embd`: 28.8 GB in Q4_K_XL, 54.4 GB in Q8_0 builds; [docs/memory.md](memory.md#the-n-gram-table-on-disk))

| Setting | Effect |
| --- | --- |
| `FNX_NGRAM=ram` or `disk` | `ram` (default, prod): the table locked in RAM. `disk`: left on the disk and its rows read as windows need them, for a box whose RAM is short: 26.8 GiB less locked with Q4_K_XL, 50.7 with Q8_0, for ~1% of decode and ~7% of a cold prompt read on this box's NVMe, the logits byte for byte RAM mode's ([docs/memory.md](memory.md#the-n-gram-table-on-disk)). Refused on a rotational disk; the start-up log measures the disk's random reads |
| `FNX_NGRAM_CACHE_MIB=N` | `disk`: the row cache, default 256 (2.98M rows of Q4_K_XL's 90 bytes, 1.58M of Q8_0's 170). 0 turns it off, and decode's read-ahead with it (the read-ahead reads into the cache). A new prompt's rows are ~45% new to it; text that continues earlier text finds 40–50% of its new rows there |
| `FNX_NGRAM_THREADS=N` | `disk`: reads in flight, default 32 (1 to 256). On this box's NVMe a prompt's reads reached 76k/s at 32 against 66k at 16 and 83k at 128; a decode round wakes only as many as it has reads (waking all 32 for its handful cost prose ~2.5%) |

**K/V, drafts and batching**

| Setting | Effect |
| --- | --- |
| `FNX_KV8=1` | K/V rows as int8 (q8_0 groups; pooled QSA keys stay f16): ~450k positions in the f16 pool's bytes |
| `FNX_BATCH_DRAFTS=0\|lookup\|1` | what a batched window carries besides each lane's next token: one row a lane, lookup drafts only, or lookup plus the draft layer (default). The plan is `src/batch_plan.hpp` |
| `FNX_BLOCK_CONF=0.7` | Minimum confidence for a DSpark draft proposal. The served profile uses 0.7. In two Q2 laboratory runs, 0.6 reduced time per word by about 5%, 3% and 1% at two, four and six conversations, respectively. |
| `FNX_DS41_VISION_DRAFTS=1` | Enable DSpark text drafts for DeepSeek conversations that hold pictures. Requires `--vision` and DSpark for block proposals. Lookup uses text after the last picture. Default 0. The server reports the opt-in at startup. [Picture draft checks](ds41-vision-drafts.md) |
| `FNX_DS41_VISION_RESUME_BULK=1` | Allow the normal bulk path for text spans when resuming a stopped DeepSeek prompt with pictures. Each bulk span ends by the next picture edge or the original end of the stopped read. Picture rows use windows unless `FNX_DS41_VISION_BULK=1` admits the image span. Spans below the bulk minimum use windows. Checkpoints and generation still wait for the original end. Bulk kernels may round differently from windows. Default 0. |
| `FNX_DS41_VISION_BULK=1` | Read homogeneous DeepSeek picture spans using the configured bulk path and ordinary admission limits. Each picture chunk goes through every layer with the vision router bias and no Engram. Picture draft seeds require `FNX_DS41_VISION_DRAFTS=1`. Default 0. |
| `FNX_MTP_EXPERTS=q2_0` | the draft layer's experts as Strata's Q2_0 build instead of the Q4_0 made from the BF16 checkpoint: 59% of new code's drafts accepted against 63% |
| `FNX_DRAFT_GRAPHS=0` or `1` | the draft layer's graphs one per lane and size (1), each captured the first time its lane drafts at that size, or one per size (0, the default), captured again whenever another lane drafts at that size, as a batched window's drafts do lane after lane. On two V100-PCIE-32GB (code1, every lane decoding) 1 cut the drafting a window by 11-14% at 2, 4 and 6 lanes (6 lanes: 4.69 to 4.02 ms) for 2 MiB more a card at six lanes, out of `FNX_ARENA_RESERVE_MIB`; the drafts are byte for byte the same |

**The prompt path**

| Setting | Effect |
| --- | --- |
| `FNX_PF_ROWS=N` | a prompt's rows per chunk: a multiple of 16 up to 8,192, default 4,096 (prod). ~20% faster than 1,024 past 1k tokens, for ~1.1 GiB more a card |
| `FNX_PAR_LAUNCH=0` or `1` | batched windows (`step`, `verify_rows`: two lanes or more) upload, launch and download on every card at once (1), as one request's windows always do, the graph captured before the uploads when its layout has none; or one card after another (0, the default), which started the last card ~2.3 ms after the first on three cards while the rest waited at their first ring sum. The same graphs and inputs: byte for byte the same windows. Measured (code1, every lane decoding): +2.3, +4.5 and +2.4% at 2, 4 and 6 lanes on four V100s (2x32 + 2x16 GB, PCIe gen3); within run-to-run noise on two V100-PCIE-32GB, where one card follows another by less |
| `FNX_PAR_CAPTURE=0` or `1` | a window's graph captured on every card at once, a thread a card (1), or one card after another (0, the default). A window whose size, lanes or rows a lane have no graph held waits for its capture, ~10 ms on four V100s; six lanes with drafts capture one every few windows (4 + 2 V100s: 419 → 446 tok/s, two and four lanes within 4% either way). The same graphs either way. Flash-Next's engine only |
| `FNX_GRAPH_BY_ROWS=1` | with pipeline stages: one graph a row count for the windows of several lanes, whatever lanes they have and however their rows are split between them (0, the default: one for each such split of each set of lanes, recorded when it first comes and again whenever others took its place, 6 ms a window of which the cards see nothing). The graph finds the lanes by a table that goes up with the window, and the recurrent layers take lanes of different row counts in one launch. Not for a window with an image's lane in it. The row plan takes such a graph for free, so with a seed a sampled reply can come out with other words than without the switch (other drafts, other draws, the same distribution); greedy replies are the same. On both processes or on one. With four and six recorded agents on eight V100s 0.7% of the windows had to be recorded and not 12%, 0.7 s and not 2.7 s of 190 |
| `FNX_DRAFT_LANES=1` | after a batched window its lanes draft together: one draft-layer call for every lane's first draft, one for every lane's second, and so on, in place of a lane's calls one after another (0, the default). The same drafts; a chain's draft then costs its share of a call, and the row plan prices it so. Flash-Next's engine only; set on the process the server drives |
| `FNX_DONE_EARLY=1` | (default 0) with two groups of streams, a stream's end is reported once its own last window has settled, and not after the other group's as well: 18 ms sooner in the median on eight V100s with DeepSeek. The slot is taken back as before. With a second process (`FNX_LAYERS`, Flash-Next's engine) that one may still fail at the window's commit after the end has been reported |
| `FNX_HC_SHARE=N` | a window of N rows or more has its hyper-connection reads done in parts, a card its share of each, the parts swapped (0, the default: every card reads all of it). The same bits; on four cards 27 → 19 us a read at four rows. Needs two cards or more of 80 SMs, and a model whose hyper-connection matrices are Q8_0: with a 16-bit GGUF the start ends |
| `FNX_QSA_PICK=0` or `1` | how a row's 512 blocks are picked past 2,048 positions: four radix passes over its scores (0, the default), or a sample that says about where the last of them lies, one pass that keeps those from there on, and the choice among them (1). The same blocks in the same order either way, so the same bits; a row whose scores tie by the thousand goes the long way |
| `FNX_QSA_SPLIT=0` or `1` | the prompt path's block selection dealt to a stage's cards, each scoring and picking for its share of a chunk's rows and telling the others which 512 blocks, 1 KB a row in one copy (1), or every card for every row (0, the default). The same lists. Past 262,147 positions (`FNX_ROPE_SCALE`) it is every card for every row all the same. Not with `FNX_PF_ATTN_DEC=1`. Behind 130,000 tokens on eight V100s first words behind 850 to 2,800 tokens come 5 to 8% sooner, and 130,000 tokens are read 6% faster |
| `FNX_PF_PASS=N` | chunks of 1,024 rows through each layer before the next: default 4 with an expert cache, 2 without, at most 8 |
| `FNX_PF_EVEN=N` | a pass of N rows or more (0, the default: none) has two chunks at least, of one size: the cards compute one while the other's sums cross between them; in a pass of one chunk they wait for each. With `FNX_PF_PASS` 2 or more. A number that no pass here can reach ends the start |
| `FNX_PF_TAIL=N` | two processes, from N rows left on (0, the default: never): a pass of a prompt takes seven tenths of the rows left at most. The last stage has all of the last pass still to read when the first is done with it. With one process, or with passes that small already, the start ends. With experts in RAM a read of `FNX_PF_STAGE_ROWS` tokens or more goes without it, and the log says so |
| `FNX_PF_BRIEF=N` | with `FNX_PF_SUM=S`: a prompt of N rows or fewer (0, the default: never) goes in chunks of S rows at most, a pass each. Their sums go straight to every card, and with two processes the last stage reads one while the first reads the next. Behind 20,000 tokens on eight V100s, S 256: 400 tokens 226 ms to the first word instead of 255, 600 tokens 310 instead of 318, 800 the same, 1,024 slower (486 instead of 458) |
| `FNX_PF_HC_ROWS=1` or `2` | Off by default (0). With `FNX_PF_SUM=S`, mode 1 deals the hyper-connection reads and the router across cards for chunks of S rows or fewer that are alone in their pass. With `FNX_PF_ROWS=256 FNX_PF_SUM=256 FNX_PF_PASS=2`, a 512-row pass deals neither chunk. With 2, a longer chunk alone in its pass is dealt too: the first half of the ring finishes each part on the same card and in the same add order as the full ring. Partial sums still have to fit in fp16. Dealt reads take the completed sum in fp32, where the base rounds it to fp16. Products over fewer rows can change the last bits, and the recurrent layers' decay and the indexer take rows rounded to fp16. Behind 130,000 tokens on eight V100s, two stages of four, mode 2 brought first words 15–16% sooner for prompts of 850 to 2,800 new tokens in the original measurements. Those runs also stayed as close to the unquantized model as the base (`fnx_run kld`) |
| `FNX_PF_SUM=N` | prompt chunks of N rows or fewer cross between the cards in as few steps as there are (0, the default: none; to 256): their sums straight to every card, as a window's with `FNX_RING_DIRECT=1`, not around the ring on the copy engines, which waits some 30 us at each of its 2 (n - 1) steps however few the rows; their attention partials in one piece. fp16 either way. Not with `FNX_PF_RING_SM=1` |
| `FNX_PF_WAIT_S=N` | (Flash-Next and the 35B) seconds, 1 to 3600 (default 60): so long may the read of a prompt stand still before its process ends. Not how long it takes: another thread looks on from the read's start to its end, and as long as a launch returns, a card gets through a layer or a row of the n-gram table comes from the disk, it goes on. Without any of that a flag between two cards is taken for lost, or the disk for gone. The process says where it stands and how many layers each card is through, to the other process too if there are two, and ends without waiting for anything, for nobody can wait for such a card or release its memory. Other lanes' windows between two passes do not count, nor does a wait for the other process, which has a limit of its own (`FNX_PIPE_REPLY_S`). It looks at nothing but reads: not at the start, the warm-up, windows, or the engine's end |
| `FNX_PF_STAGE_MIB=N` | each of the two VRAM stages that hold a layer's experts not in a slot while the layer before computes (default 384) |
| `FNX_PF_STAGE_ROWS=N` | reads shorter than this take the experts in place instead of staging them (default 2,048). The last of two processes goes by each pass's rows and not the whole prompt's; it matters only with experts of its own in RAM |
| `FNX_JOIN_AT_ONCE=MS` | (default 0: off; DeepSeek with `FNX_DS41_SERVER_PIPE=1` and drafts, Flash-Next with `FNX_READS_IN_ROW`: the server does not start with it otherwise) once all of a prompt is read the others get no window of their own any more, and its first token is next, unless they have had no window for so many milliseconds. That window and the wait until nothing is on its way took DeepSeek on eight V100s 53 ms with one other writing and 83 to 116 with two to four. The new stream is one row of the others' next window then, and has no window of its own. Its first token comes by the slot. Not together with `FNX_DS41_DRAFT_FIRST=1`: the server refuses both. With `FNX_PROMPT_CHECKPOINT=1` the others wait longer by the copy of that checkpoint, 5 to 7 ms at 130,000 tokens. With 500, beside one, two and four who write (120 answers of 16 tokens): 32, 34 and 45 ms from a read's end to its first word and not 60, 87 and 114, and the others' longest pause the same in the median |
| `FNX_READS_IN_ROW=N` | (default 0: off; to 8. Flash-Next in two processes (`FNX_LAYERS`), with drafts and `FNX_JOIN_AT_ONCE`; DeepSeek has `FNX_DS41_READ_LINE`) With 1 a new stream joins the others' next window at once, as DeepSeek's do: its prompt's last token goes there, and before it what the read left for the first window (`FNX_READ_TAIL`). Where those rows do not fit beside one for every slot it has its own window as before. Nobody waits for the last stage's half of a checkpoint either: it is saved in its turn, behind the read and ahead of whatever comes next. Flash-Next's reads are one pass mostly, and the others' window between its two stages is worth keeping: `FNX_JOIN_AT_ONCE=1` does. With 2 and more a request beside other streams has its answer (`DONE`, `BADM`) as soon as the first stage is through with its prompt, ahead of that window. Nothing of the read can be refused or given up any more then. The front end sends the next request, and if that one is there when the read is over in the first process, its own read begins at once, while the last stage goes on with the one before: up to N one behind the other. The others have a window in each of them. `INFO line=1` says so (`stream_silence_s` counts as 300 at least then), and `BDONE` has the rest of the read's time. However a read ends here, its lane is somebody else's only when the last stage is through with it too: whoever takes it waits for that, up to `FNX_PIPE_REPLY_S` (60) seconds, and nobody else does. With a seed a stream may go on in other words than with 0: the two ways draft differently behind the prompt, and a draft that is accepted takes other random numbers than a word that is drawn. What it is drawn from is the same. On eight V100s 2 brought six recorded agents 16% and 12% more turns than 1, and four nothing |
| `FNX_READ_DECODE_SHARE=S` | 0 to 0.5 (default 0): while a long prompt is read, the lanes that decode get about this share of the time: windows after each prompt pass (`FNX_PF_PASS` chunks) but the last, at least one; the read takes longer by about as much. After the last pass, and with 0 after every pass, one window a chunk |
| `FNX_READ_TAIL=N` | (not DeepSeek; with `FNX_PROMPT_CHECKPOINT=1` the tail is read all the same, for the state behind it, where the request uses the conversation cache: one is set, and the request does not say `strata_checkpoint: false`) the last N tokens of a prompt at most (0 to 15; default 0) go in its first window, before its last token, when they would be a prompt pass of their own: a chat turn's end past the checkpoint at its last message (the assistant's opening, 3 to 9 tokens) |

**Sums between the cards**

| Setting | Effect |
| --- | --- |
| `FNX_RING_F32=0` or `1` | decode's sums between cards as fp16 pairs (0) or fp32 (1); the prompt path's stay fp16. Default 0 on every count: fp32 costs ~30% of one request's decode on two cards (lab: new code 141 → 98 tok/s, prose 113 → 90). fp32 is the more exact: on three cards it takes the code prompt's KL from 5.75e-4 to 4.38e-4, both within the bar; on two, fp16 pairs leave code and edit slightly over the exactness bar (code KL 7.5e-4 against 6.1e-4, fp32 5.7e-4; edit 7.1e-6 against 5.2e-6, fp32 3.1e-6), with the same top-1 as fp32 on every prompt, so `exact base` there passes only with 1. Four, six and eight are unmeasured; each hop rounds a partial sum to f16 again, so their KL with 0 is the first thing to check |
| `FNX_RING_DIRECT=1` | a window's sums go straight to the cards that need them, not around the ring (default 0; [src/sum_direct.hpp](../src/sum_direct.hpp)): every card stores its part of a chunk on the chunk's card, and that one the finished sum on every card. Two hops one after the other on any count of cards, where the ring takes 2 (n - 1), and half the ring's bytes: four fp16 values a word, no tag. `bin/xfer_bench` times both on a box's cards: on four V100s of one socket 5.5 us a sum against 10.1 for one row, 7.3 against 11.8 for three, 19.6 against 34.9 for twelve; on two 5.0 against 6.4 and 8.1 against 17.0 for three and twelve. fp16 only. The rounding is another than the ring's, so the logits differ in their last bits: over nine texts they are as near to fp32 sums' as the ring's are ([docs/verification.md](verification.md#two-processes-4--2-v100s)). The prompt path's sums stay on the copy engines |

**Measuring**

| Setting | Effect |
| --- | --- |
| `FNX_DECODE_TIMING=1` | after each request decoded alone, a line on where its rounds went: the verify windows (wall, cards, launch), the draft layer's calls, commits, the rest |
| `FNX_PF_TIMING=1` | a line a prompt pass: its rows and time, the host's enqueueing, the experts copied in or read in place; before a prompt's first pass how long its rows took on the host, the n-gram table's reads among them |

**Context past the trained 262,144**

| Setting | Effect |
| --- | --- |
| `FNX_ROPE_SCALE=S` (`--rope-scale S` in a config's args) | YaRN over the trained length, as llama.cpp's: `--max-context` may reach the GGUF's `context_length` (262,144) × S, and the engine refuses more — and more than 262,144 unscaled. Off by default (1 is off too). It changes the rotary at every position, so it costs some quality on every request, short ones included ([docs/verification.md](verification.md#rope-scaling)): set it only when the length is needed. The K/V pool does not grow with it ([docs/memory.md](memory.md)) |
| `FNX_YARN_ORIG_CTX=N` | the trained length YaRN scales from in place of the GGUF's `context_length`; only with `FNX_ROPE_SCALE` |
| (the GGUF's own YaRN) | a model whose GGUF sets `rope.scaling.type` yarn runs scaled by its `factor` from its `original_context_length` with no setting, as llama.cpp runs it; `FNX_ROPE_SCALE` and `FNX_YARN_ORIG_CTX` may repeat those values and are refused if they differ (`FNX_YARN_ORIG_CTX` past the trained length is refused too). A rotary sFNX cannot follow is refused at load (`src/rope_gguf.hpp`, tested by `bin/gguf_test`): another scaling type with a factor that scales — a factor with no type included, which llama.cpp takes as linear — llama.cpp's other rope keys at values that are not its defaults, a section order other than tyxz, a `rope_freqs` table |

**The lab**

| Setting | Effect |
| --- | --- |
| `FNX_LAB_TIMEOUT=N` | a command's watchdog in seconds (default 600) |
| `FNX_LAB_GDB=1` | run the worker under gdb |

**Start-up checks**

| Setting | Effect |
| --- | --- |
| `FNX_SKIP_BAR1_CHECK=1` | do not refuse a card whose BAR1 is smaller than its memory ([Boot requirement](#boot-requirement)): for a card whose peer access needs no BAR1 that large |

## Boot requirement

The engine checks every card as it loads, before it places anything on one (`src/card_check.hpp`, tested by
`bin/card_check_test` against real cards' numbers and sysfs), so a card it cannot use stops the load in seconds,
naming the card, rather than after the weights are on the cards.

The ring writes between cards, so every card's IOMMU group must be an identity domain. The engine refuses to run
otherwise: *`the ring's writes between cards need identity domains; boot with iommu=pt`*.

Every card must also be a CUDA peer of every other, not only of its ring neighbours: the prompt path's attention
exchange copies into every card and sets flags there. The engine enables peer access for every pair at start and stops
with `peer access` if one is refused (`nvidia-smi topo -p2p r` shows which pairs can). On this box (two sockets, the
cards on separate root ports) every pair can, with `iommu=pt`.

CUDA allowing peer access does not prove a link carries data, so before the first window the engine writes 512 KiB
from each card into a buffer on every other card, by a kernel's stores as the ring makes them (timed) and once by the
copy engines as the prompt path copies (not timed), and watches for every word on the receiving card
(`src/peer_probe.cu`; first it checks on each card that its watcher can fail, against words nobody wrote). A pair whose
words do not all arrive within a second (lost, misplaced, or under 0.5 MB/s) stops the engine with a line naming the
pair and how it was written, and how to leave the card out. A link that wedges a card can still leave it hung or, as
one did at a tester's, reset the host; when the probe sees a card still running or faulted it prints that and ends
the process at once, as nothing on the card can be freed safely. Otherwise the engine prints one line with the kernel
stores' rates (*`fnx: kernel stores between the cards: N pairs, A to B GB/s (512 KiB a pair)`*) and a warning for each
pair under 1 GB/s: the engine still runs, the tokens the same but slower, and the warning names the link to check.
On prod's V100s (PCIe Gen3) the probe measures 5.4 to 7.7 GB/s a pair, 68–97 µs per 512 KiB: 31 lab starts on
2026-10-28, the same band before its waits were bounded (16, 5.4–7.7) and after (15, 5.7–7.7), and 6.8 to 7.3 at
prod's first start on the probe's build (`c486d82`). On a tester's RTX 3090s (Gen4) `tools/p2p_store.cu` measured
~47 µs, ~11 GB/s. What the probe proves is that the words arrive, at its own buffers: not the flag-after-data
ordering the ring also relies on, and not the ring's addresses, so a fault that depends on either can still pass.

Every card's BAR1 must cover all its memory: the ring's stores into a card go through it. The engine reads each card's
BAR1 from `/sys/bus/pci/devices/<bdf>/resource` (readable by anyone on a standard kernel; one that hides it stops the
load at that path) and refuses a smaller one, naming the card and both sizes. A V100-32GB's BAR1 is 32 GiB, all of
it, so prod's cards pass. `FNX_SKIP_BAR1_CHECK=1` skips this check alone, and the engine says so as it loads.

## Other GPUs

`ARCH` is a build setting like `FNX_NCARD`: the compute capability the kernels are built for, default 70 for prod's
V100s, and `build/arch` records the one `build/` was made for (another rebuilds everything).

| `ARCH` | Cards | Status |
| --- | --- | --- |
| 70 | V100 | prod |
| 86 | RTX 3090, A6000, A40 | run on RTX 3090s at a tester's; logits not yet checked ([docs/verification.md](verification.md#rtx-3090s)) |
| 80, 89, 90, 100, 120 | A100; RTX 4090, L40S, RTX 6000 Ada; H100; B200; RTX 5090, RTX PRO 6000 Blackwell | every object compiles (nvcc 12.9); never run |
| 75 | Turing | refused: the prompt path's recurrent kernel takes ~73 KB of shared memory a block, Turing gives 64 |

What a card must be beyond its arch is checked when the engine starts, not at build. As the model loads, the engine
refuses a card that is not the build's arch exactly (the driver would otherwise compile the kernels' PTX for it at
load, unchecked); before the first window it tries every link ([Boot
requirement](#boot-requirement)). On the arches that never ran, the one Volta-tuned instruction the experts use
(`mma.sync.m8n8k4`, `src/moe_mma.cuh`) compiles, and NVIDIA's PTX documentation says it runs on later arches,
possibly much slower: speed there is unknown until measured. llama.cpp's libraries are built for the same arch, and a
make of the encoder or the reference tools stops if `llama.cpp/build/bin/libggml-cuda.so` holds kernels for another
arch or llama.cpp was configured with another nvcc version. `CUDA=/opt/cuda-12.9` takes nvcc, CUPTI and llama.cpp's compiler from a toolkit
somewhere other than `/usr/local/cuda`; `build/cuda` records the nvcc and its version, so another rebuilds everything.

RTX 3090s have run sFNX at a tester's (four cards, PCIe Gen4, AMD EPYC; [docs/verification.md](verification.md#rtx-3090s)).
What they needed:

- **Peer access.** GeForce drivers refuse it between cards; the tester ran the open kernel modules with the community
  P2P patch (aikitoria's fork of open-gpu-kernel-modules, driver 595.84).
- **Resizable BAR at full size on every card.** The patch maps a pair only when both cards' BAR1 covers their memory.
  With a smaller one `cudaDeviceCanAccessPeer` still says 1 and `nvidia-smi topo -p2p` still says OK, but stores
  between the cards are lost: the ring hung, and a probe through such a mapping reset the tester's host. The engine's
  BAR1 check (above) refuses such a card. `nvidia-smi -q | grep -A3 "BAR1 Memory"` shows the size; if
  `lspci -vvv -s <bus>`'s Resizable BAR lists nothing as large as the memory, no BIOS setting fixes it: the card
  needs a ReBAR VBIOS from its maker (one of the tester's four did).
- **CUDA 12.9.** With 12.8 and driver 595 the engine hung in `cudaGraphInstantiate` at start.
- **Fewer experts in VRAM.** 24 GB cards hold less than 32 GB ones: `FNX_EXPERT_RAM_GIB` with
  `FNX_EXPERT_PROFILE` ([docs/memory.md](memory.md)); 28 GiB on three cards, 12 GiB on four at 262,144 context with
  `FNX_KV8=1`. More is not always better: a card needs at least 2 x 16 x 10 = 320 resident slots a pool, so 42 GiB in
  RAM on three cards was refused. At 131,072 context on three cards a window graph ran out of memory at its first
  capture; the tester fixed the K/V pool's own pages instead (`FNX_ARENA_BASE_PAGES=366`). The setting for that is a
  larger `FNX_ARENA_RESERVE_MIB` (512 was measured on V100s, not on 3090s); `FNX_ARENA_BASE_PAGES` is for the checks.

Such a box's config belongs outside the checkout (above: *Your own config*), with its `"gpu"` list and, for a
toolkit outside the library path, `"lib_dirs"`.

## Where this API differs from Strata's

- `logit_bias` is refused — the engine does not offer it, so the front end refuses the request.
- Not there: disk sessions (`POST /slots/0?action=save|restore`), `POST /v1/vram`, image generation, the MCP
  endpoint, Prometheus metrics, load/unload and idle unloading, model aliases, CORS, the settings view (`/config`).
  `GET /metrics` is the Monitor tab's JSON.
- What a request reports of its prompt: `cached_tokens` is what the engine held of it when its read began, and `timings.prompt_ms` how long the engine was at it from there until all
  was read, by the engine's clock. The windows it ran meanwhile for others are in that time, whether between the read's pieces or beside them. The time in line is not, neither before
  the read nor after it gave way. A read that gave way and then finished counts all its parts. If it was cancelled or refused before its end, there is no figure for it.
- A request's `strata_prefix`, `strata_tune` and `experimental_speed_projection` are not read.
- An engine that crashes is started again by the next request; there is no other loading or unloading.

<!-- ds41 WP6b: pool adapter -->
DeepSeek's CPU tier (`src/ds41_tier.cu`) is enabled with `FNX_CPU_POOL=1` and
`FNX_DS41_COLD=pool` (or with the latter unset). `FNX_DS41_COLD=copy` always selects
the copy fallback. The loader ranks residency from `data/expert-routes-ds41.bin`
(`FNX_EXPERT_ROUTES` overrides that path), using smoothed decode share per byte.
Most of what it ranks first stays in VRAM until the next load: only the last `FNX_DS41_ADAPT_BACKED` residents of a layer
(32) may leave. So the file has to know the kinds of text the engine is used for. A kind that is missing from its
recordings has many more cold experts a window than it needs to: code 30% more on six cards and 44% on eight, an agent's
replies 43 and 71%, prose 8 and 14% (replayed; `data/ds41-start/README.md`, which also says how to add a kind).
Cold experts fill one NUMA arena from the read-only GGUF; its default parts are
all allowed CPU/memory nodes, or `FNX_CPU_POOL_NODES=0,1`. All stage mailboxes use
one service and one pool. `FNX_CPU_POOL_WAIT_MS` defaults to 2000 (range 1–2000).
The batch planner caps each window's total lanes and drafts at 16 rows; larger
plans use later windows. The ds41 loop and WP7 publisher both check this bound.
`FNX_TIER_ADMIT=1` moves experts by heat between windows (ds41 defaults `FNX_TIER_MARGIN=2` and
`FNX_TIER_PLUS=4`). Off unless asked for: every copy completes before the next window starts,
and `FNX_DS41_ADAPT`, which moves them while windows run, refuses to run beside it, as the
experts in planes and the bulk reads do.
Request completion logs per-layer hit percentage and CPU-exposed milliseconds
since the previous log. Concurrent requests share those window counters.
<!-- ds41 WP6b end -->

`FNX_DS41_OMIT_DEVICE_STAGING=1` releases the 512 MiB staging region per
card for the full DS41 CPU pool with ordinary prefill. The default is 0.
The loader rejects the option in copy mode, fast prefill and prefix diagnostics.
The plan applies the released bytes after DSpark's FF partition is fixed.

DeepSeek's speed settings, what they need and what they measured: [ds41-speed.md](ds41-speed.md); trying them on the cards:
[ds41-gpu-test-plan.md](ds41-gpu-test-plan.md). All but `FNX_DS41_GRAPH_BY_ROWS` are off by default: `FNX_DS41_RING`, `_ATTN_FAST`, `_ATTN_MMA`, `_TOP_FAST`, `_DENSE_FAST`,
`_MX_SPLIT`, `_DRAFT_FAST`, `_DRAFT_CARDS`, `_SUM_FIRST`, `_WARM`, `_HINT`, `_COMPACT`, `_HEADROOM_MIB`, `_ENGRAM_AHEAD`, `_ARENA_BIND`, `_LOAD_THREADS`; experts that move
`_ADAPT` (`_SWAPS`, `_LEAD`, `_BACKED`, `_THREADS`, `_IDLE`, `_RESET`, `_CHECK`), `_PIN`; prompts read in bulk `_BULK_ROWS` (`_LEAST`, `_COPY`, `_SKIP`, `_UNPACK`, `_SHARED`,
`_SHARED_PCT`, `_AT_ONCE`, `_BESIDE`, `_BESIDE_FROM`), `_SHORT_JOBS`, `_TILE_BY_KEY`; `_POOL_POSITIONS`; several streams `_SERVER_PIPE`, `_SERVER_SLOTS`, `_GRAPH_BY_ROWS`, `_NEXT_FIRST`, `_FETCH`;
`_HOST_CPUS`; `_RESERVE_MIB`. For measuring and testing: `_BUSY`, `_GRAPH_LIMIT`, `_RING_TAGS`, `_BULK_TIMING`, `_BULK_AGAINST`, `_BULK_SUM32`, `_BULK_ATTN`,
the requests to the CPU `_REQUEST_LOG=FILE`, and the lab's: `FNX_BDECODE_LEAVE_MIB=N`, a run on cards with N MiB left; `FNX_BDECODE_TIMES=1`, every window's rows and
time (`serve/ds41/row_prices.py`); `FNX_BDECODE_BITS=1`, a number for all that a lane's prompt left on the cards: equal numbers are equal bits
(`serve/ds41/same_tokens.py`).
For an agent's turns: `_BULK_QUICK`, `_BULK_CPU_US`, `_READ_LINE` (`_ROWS`, `_STAND_MS`; `_IN_TURN`, for measuring), `_PROMPT_KEPT`, `_DRAFT_FIRST`; `_BULK_PICKS` writes a read's picks to a file. And for
any model `FNX_PROMPT_CHECKPOINT=1`, with which the log says for every prompt how much of it the conversation cache held (`FNX_CACHE_TRACE=1`: that alone),
and `FNX_SHARED_CHECKPOINT=1` (`docs/ds41-speed.md`).

See [DS41 CPU service timing](ds41-cpu-service.md) for the optional
`FNX_DS41_CPU_TRACE_CALLS` mailbox trace.

The card time of a decode window: `FNX_DS41_WINDOW_FAST`, the eight settings it turns on and which of them run together, [ds41-window.md](ds41-window.md).

For the optional DeepSeek block draft, see [DS41 DSpark placement](ds41-opt-dspark-placement.md) for `FNX_DSPARK`, `FNX_DSPARK_DEVICE` and the six-card memory budget.

### DS41 batched draft experiments

- `FNX_DS41_BATCH_VERIFY_MS` accepts 16 comma-separated decimal numbers for total warm target verification
  wall time in milliseconds, ordered by window width 1 through 16. A width counts every lane's anchor and
  all proposed rows. `serve/ds41/row_prices.py` makes the list from a lab log. Use values from 0.001 to 60000 ms inclusive. A missing width or invalid value fails
  decoder setup. Unset the variable for the existing planner. `FNX_BATCH_FIXED` bypasses dynamic planning.
- `FNX_DS41_BATCH_CLIP_OUTPUT=1` bounds greedy block and lookup offers by the lane's remaining output after
  reserving an anchor row. The grouped lab driver supplies each active lane's own remaining output at launch.
  A launch with unknown limits keeps its original proposals until settlement. Leave the variable unset to
  use the original offer lengths.
  With clipping and `FNX_BDECODE_TEMP=0`, `lanes_decode block` caps of one or two tokens are anchor-only
  controls. Their completion reports that DSpark had no eligible proposal budget.

Build a verify table for the actual DS41 checkpoint and quantization, stage split, expert residency, context
range, and representative lane layouts and ticket overlap. Use warm capture hits. The planner assumes that
layouts with the same total width have the same target verification cost. It still prices the observed block
draft wall time and amortized target capture separately. This profile omits the borrowed recurrent-layout surcharge
and has no separate planning, commit, or queue-delay terms. Width-one and width-six proxies alone leave this table
incomplete. Keep the calibration conditions and measurements with the table when replaying it.
