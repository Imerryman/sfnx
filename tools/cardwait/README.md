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

## Collecting comparable inputs

Start the engine with `FNX_DS41_BUSY=1` and `FNX_BATCH_TRACE=1` to log the busy and batch counters.
Collect its stderr log and any CUPTI trace in the run directory. Save the request metrics from the
front end there as well, with `SFNX_URL` set to its base URL.

```sh
curl -fsS "${SFNX_URL}/metrics?requests=all" > RUN_DIR/metrics.json
```

Compare runs with similar traffic. The `busy.total.load_buckets` rows group intervals by windows
per second, so you can compare card time at similar loads.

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

### Busy log

`BusyLog::share` calculates compute as stage window/read time minus CPU wait. Draft time is
assigned to the draft stage. Wait-other-stage is time the other stage has work while this
stage has none. Remaining time is idle. [Busy log](../../src/ds41_busy.hpp) and
[CUDA event timing](../../src/ds41_busy_clock.hpp).

The scorecard weights shares by interval duration and mean pass time by window count.
Load buckets use each interval's window count divided by its duration. Per-line percentiles
select index `min(n-1, floor(q*n))` from the sorted values.

### Batch trace and slots

The `sfnx line:` record gives wall time in a window and milliseconds spent waiting, admitting
and booking reads between windows. It also records whether reads were held back. Slot
admission logs give prompt tokens, reused tokens and prefill milliseconds. Slot completion
logs give generated tokens, elapsed time, finish reason and graph capture counts.
[Engine server](../../tools/sfnx.cpp).

### Requests

The scorecard estimates admission wait as `first_engine_token_s - prompt_ms / 1000`. The first
engine token's timestamp includes queuing and prefill. New prompt tokens are `prompt_tokens - reused`.
[Front end](../../front/server.py).

### CUPTI trace

CUPTI writes `device,start_ns,end_ns,graph_node:stream,name`. Captures can include an `extra` column. The parser groups wait or spin kernels, copies and memsets, and compute. It merges
intervals per card and reports overlaps. For the stage split it excludes wait and spin intervals.
An idle gap is attributed to the preceding kernel after merging overlapping intervals.
[Trace writer](../../tools/trace/cupti_trace.cpp) and [idle gap analysis](../../tools/trace/pf_gaps.py).

## Known limits

- Busy lines print only at idle moments (`in_flight`/`bulk_reading` false) and
  at most every ~5 s; they are snapshots biased toward the intervals that
  happen to have quiet boundaries, not a continuous sampler.  All busy shares
  are rounded to whole percent in the line, so reconstructed absolute seconds
  and averages inherit +-0.5 pp per interval.
- A single `engine.log` mixes builds across restarts; `busy` splits at the
  `engine started:` banners, but `compare` still requires comparable sessions/
  traffic (filter or copy the relevant log portion if builds are mixed).
- CUPTI can increase host launch time. The trace measures GPU kernel occupancy and gaps. CPU pool work needs the engine logs.
- Busy lines include `cpu pool busy` but not per-pool-kind work; `/metrics`
  only keeps the front end's retained history (`requests_kept`), and
  `prompt_tokens` is seen tokens (may be below `prompt_total` on cancel).
- Trace CSVs from older builds may omit the `extra` column (the parser only
  needs the first five columns) and are one process/run; stage split assumes
  sorted devices split in half unless `--stage0/--stage1` are supplied.
- `compare` compares scalar numeric metrics only; session/per-request/top-kernel
  lists in the scorecard JSON are informational and intentionally skipped.
