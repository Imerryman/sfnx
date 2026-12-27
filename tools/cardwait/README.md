# tools/cardwait — offline card-wait scorecard

Standalone Python 3 tool (stdlib only) that turns the engine's already-logged
card-wait signals and a CUPTI trace into comparable JSON/Markdown scorecards.
It does not run the engine, touch a GPU, or require the live host after the
inputs are copied locally.

## Quick commands

```sh
# Score one run directory: writes OUT/scorecard.json and OUT/scorecard.md
python3 tools/cardwait/score.py all RUN_DIR --out OUT

# A/B an offline baseline build against a candidate build
python3 tools/cardwait/score.py compare baseline/scorecard.json candidate/scorecard.json \
    --labels baseline candidate

# Individual parsers
python3 tools/cardwait/score.py busy engine.log [engine2.log ...] [--json]
python3 tools/cardwait/score.py lines engine.log [engine2.log ...] [--json]
python3 tools/cardwait/score.py slots engine.log [engine2.log ...] [--json]
python3 tools/cardwait/score.py requests metrics.json [--json]
python3 tools/cardwait/score.py trace trace.csv [--start S --end S] [--json]

# The GitHub CI front job runs these CPU-only tests.
python -m pytest -q tools/cardwait/tests
```

`all` discovers `engine.log` (or `state/engine.log`), `trace*.csv`, and
`*metrics*.json` under `RUN_DIR`; any of them can also be given explicitly with
`--engine-log`, `--trace`, or `--metrics`.  `trace` defaults to the full CSV
span; `--start/--end` are seconds relative to the first event.  `--stage0` and
`--stage1` override the default device split (the first half of the devices is
stage 0, the second half stage 1; for 8 cards that is 0-3 and 4-7).

### Scoring a candidate build (reviewer/codex command line)

For an engine started with `FNX_DS41_BUSY=1` and `FNX_BATCH_TRACE=1`, collect a
run directory containing the engine stderr log, the `GET /metrics?requests=all`
JSON snapshot, and (if tracing) the CUPTI CSV, then run:

```sh
# On the machine holding the captured files (offline analysis):
python3 tools/cardwait/score.py all /path/to/candidate-run --out /path/to/candidate-score
python3 tools/cardwait/score.py compare /path/to/baseline-score/scorecard.json \
    /path/to/candidate-score/scorecard.json --labels baseline candidate
```

The metrics snapshot can be taken read-only from a running engine with:

```sh
curl -fsS "${SFNX_URL}/metrics?requests=all" > /path/to/candidate-run/metrics.json
```

The baseline/candidate inputs must come from comparable traffic/load; compare
the `busy.total.load_buckets` rows at similar windows/s rather than only the
overall total, because idle-covered time moves the overall shares strongly.

## What each subcommand prints

- **`busy`**: splits one or several logs at each `[sfnx] ... engine started:`
  banner; parses `sfnx busy FROM to TO s: ...` lines, skipping intervals shorter
  than 1 s (`--min-interval`).  Per session and for `TOTAL` it prints:
  time-weighted stage shares (`shares_time_weighted_pct` for compute, wait-cpu,
  draft, wait-other-stage, idle), per-line p50/p90/p99/max of each share,
  absolute wait-other-stage seconds per interval, pool busy time-weighted and
  per-line, window count and windows/s, window-weighted mean pass ms and
  per-line pass percentiles per stage, drains, and a load-bucket table by
  windows/s (`<1`, `1-2`, `2-4`, `4-8`, `8-16`, `>=16`) with covered time and
  the same stage shares per bucket.
- **`lines`**: parses `sfnx line: ...` rows (`FNX_BATCH_TRACE=1`); prints the
  window count, held-back count, and count/mean/p50/p90/p99/max for waited,
  let-in, booked, own time, and time-after-last (ms).
- **`slots`**: parses `sfnx: slot N (lane L) admitted: ...` and
  `sfnx: slot N done: ...` rows; prints admitted read tokens/read ms (plus
  prompt/reused/decoding counts), finish-reason counts, done ms/tokens/ms per
  token, and cumulative graph-capture counters (last and max).
- **`requests`**: parses `/metrics?requests=all`; prints a metric table with
  count/mean/p50/p90/p99/max for `duration_s`, `first_engine_token_s`,
  `prompt_ms`, `decode_ms`, admission wait, `prompt_tokens`, `reused`, new
  tokens, `output_tokens`, and `decode_tok_s`.
- **`trace`**: reads a CUPTI trace CSV over the chosen window; prints per-card
  wall shares for pure compute, copy+memset, wait-spin kernels and idle; the
  stage-level split into both-active / stage0-only / stage1-only / neither
  (wait-spin excluded); a gap histogram (<10 us, <50 us, <200 us, <1 ms, <5 ms,
  >5 ms); and the top kernels by gap-after time.
- **`all`**: runs every analysis for which an input exists and writes
  `OUT/scorecard.json` plus `OUT/scorecard.md` (and prints the Markdown).
- **`compare`**: flattens the numeric scalar metrics of two scorecard JSONs
  (session/row lists are skipped) and prints baseline, candidate, absolute
  delta, and % delta for every metric present in both; missing metrics are
  listed separately.  `--labels` optionally names the two columns.

## Metric definitions and sources

### Busy log (`src/ds41_busy.hpp`, `src/ds41_busy_clock.hpp`, `tools/sfnx.cpp`)

- `src/ds41_busy.hpp:64-80` (`BusyLog::share`) defines the shares printed at
  `src/ds41_busy.hpp:82-94`: `compute = mine - cpu`, where `mine` is the stage's
  window/read span, `cpu = min(window_wait, windows) + waits` (window CPU wait
  and reads with no work), `draft = drafting` (only on `draft_stage`),
  `other = wait-other-stage` (other stage has window/read while this stage has
  none, outside `had`), and `still/idle = 1 - had - other`.  Times come from
  per-stage CUDA events against the host clock (`src/ds41_busy_clock.hpp:12-27`).
  `pass` is mean window duration per stage (`src/ds41_busy.hpp:91`); pool busy
  is `pool_ms / (to - from)` (`:92`); window count is stage 0's windows (`:92`).
- The line is printed only from `busy_line()` (`tools/sfnx.cpp:775-783`), which
  returns while work is in flight/bulk reading and enforces >=5 s since the
  last print; it is called at slot finish (`tools/sfnx.cpp:811-812`) and slot
  admission (`tools/sfnx.cpp:1761-1763`).
- `score.py` uses the printed integer percentages directly.  Time-weighted
  share = `sum(share_pct * interval_s) / sum(interval_s)`; per-line percentile
  uses `sorted[min(n-1, floor(q*n))]`; absolute wait-other seconds per interval
  = `wait_other_pct/100 * (to - from)`; window-weighted mean pass =
  `sum(pass_ms * windows) / sum(windows)`; windows/s = `windows / interval_s`.
  Bucket edges are on that per-line windows/s.  (The recon's `s1 ... draft
  ~17 by subtraction` is read directly from the line's `draft` field here.)

### Batch-trace lines (`tools/sfnx.cpp`)

- `FNX_BATCH_TRACE=1` (`tools/sfnx.cpp:1505-1510`) prints one `sfnx line:` row
  per window beside reads in line at `tools/sfnx.cpp:1526-1529`: `waited`,
  `let_in`, `booked` are milliseconds accumulated in between windows, own time
  is wall time of `decode_step`/`drain_pipe`, and the optional
  `, the reads held back` marks `Held{on}` (`:1516`).

### Slot admission and done (`tools/sfnx.cpp`)

- Admitted (`tools/sfnx.cpp:1761-1763`): `prompt P = R reused + N read in M ms;
  K slots decoding`; `read_tok = prompt - reused` (also the printed `N`),
  `read_ms = M`.
- Done (`tools/sfnx.cpp:827-831`): `%d tokens in %.0f ms (%s)` where the finish
  name is `stop`/`length`/`cancel` (`src/session.cpp:146`, `src/session.hpp:27`),
  optional `drafts A of O`, and cumulative `graph captures so far ... solo,
  ... batched, ... draft, ... ms`.

### Requests (`front/server.py`)

- History fields are recorded at `front/server.py:4792-4807`: `duration_s`,
  `finish`, `prompt_tokens` (seen; may be < prompt_total on cancel,
  `:4791`), `reused`, `output_tokens`, `first_engine_token_s`, `prompt_ms`,
  `decode_ms`, `decode_tok_s`.
- `first_engine_token_s` starts when the request enters the engine queue and
  includes queue/prefill wait (`front/server.py:4507, 4598-4599`).  Therefore
  **admission/queue wait = `first_engine_token_s - prompt_ms / 1000`** (the
  engine's `DONE`/`prompt_ms` read time is subtracted; `DONE` fields are parsed
  in `front/server.py:647-666`).  `new_tokens = prompt_tokens - reused`.
  Percentiles use the same `sorted[min(n-1, floor(q*n))]` rule.

### CUPTI trace (`tools/trace/cupti_trace.cpp`, `src/pipe.cuh`, `src/tier_kernels.cuh`)

- `tools/trace/cupti_trace.cpp:35-48` writes
  `device,start_ns,end_ns,graph_node:stream,name` (the supplied CSVs add the
  `extra` launch-shape column); `graph_node == 0` is an eager/host launch,
  nonzero is a captured graph node.
- Classification: wait-spin kernels are names containing `wait` (and `spin`),
  covering `k_pipe_wait` (`src/pipe.cuh:99,147`) and `k_tier_wait_add`
  (`src/tier_kernels.cuh:142,196`); copy+memset are CUPTI `[memcpy*]` /
  `[memset]` rows; everything else is pure compute.  Each category's intervals
  are merged per card; idle is wall time with no kernel at all (categories can
  overlap on a card, so `overlap_pct` is reported and the four shares can sum
  slightly above 100%).  The stage split merges non-wait-spin intervals per
  stage (default devices 0-3 = stage 0, 4-7 = stage 1) and partitions the
  window into both/s0-only/s1-only/neither.
- Gaps follow the algorithm in `tools/trace/pf_gaps.py:23-49`: per card, sort
  kernel intervals by start, merge overlaps, and attribute each idle gap
  (`next_start - current_end`) to the kernel that ended before it.  Buckets
  use microseconds (`<10`, `<50`, `<200`, `<1000`, `<5000`, else >5 ms);
  top-kernel gap time is summed per shortened kernel name.

## Known limits

- Busy lines print only at idle moments (`in_flight`/`bulk_reading` false) and
  at most every ~5 s; they are snapshots biased toward the intervals that
  happen to have quiet boundaries, not a continuous sampler.  All busy shares
  are rounded to whole percent in the line, so reconstructed absolute seconds
  and averages inherit +-0.5 pp per interval.
- A single `engine.log` mixes builds across restarts; `busy` splits at the
  `engine started:` banners, but `compare` still requires comparable sessions/
  traffic (filter or copy the relevant log portion if builds are mixed).
- CUPTI inflates host launch time (~10x; see `work.sh` in the short run), so do
  not read launch cost or small-gap meaning from the trace alone; it shows
  kernel occupancy/share, not CPU pool work outside GPU kernels.
- Busy lines include `cpu pool busy` but not per-pool-kind work; `/metrics`
  only keeps the front end's retained history (`requests_kept`), and
  `prompt_tokens` is seen tokens (may be below `prompt_total` on cancel).
- Trace CSVs from older builds may omit the `extra` column (the parser only
  needs the first five columns) and are one process/run; stage split assumes
  sorted devices split in half unless `--stage0/--stage1` are supplied.
- `compare` compares scalar numeric metrics only; session/per-request/top-kernel
  lists in the scorecard JSON are informational and intentionally skipped.
