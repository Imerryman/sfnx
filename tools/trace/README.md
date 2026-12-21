# Correlated CUDA capture

Use a dedicated diagnostic process and keep uninstrumented throughput controls
separate. The original `make trace` kernel CSV remains the entry point for
`lab.sh trace`. The correlated recorder is a separate CUDA injection library
with an explicit post-READY interval.

Nsight Systems 2025.3.1 can launch a Volta process and start tracing later.
Its interactive session requires launcher and lifecycle integration and its
duration does not provide a hard report byte cap. The bounded recorder uses
the existing CUDA injection entry point and leaves process management to the
caller. Use only one CUPTI collector in the process.

The capture uses CUPTI activity timestamps. The analysis joins clock anchors
to host protocol and resource records, and reports shared work as shared
where an explicit batch membership record is available. Temporal overlap is
shown separately from ownership.

## Build and seal

Use CUDA 12.9.1 development headers and the CUPTI library from the same
toolkit. This target compiles one host C++ file and neither builds SFNX
nor opens a CUDA device.

```sh
make -C tools/trace capture SOURCE_SHA="$(git rev-parse HEAD)" OUT=/absolute/stage/libcupti_capture.so
cp -L /usr/local/cuda/targets/x86_64-linux/lib/libcupti.so.12 /absolute/stage/libcupti.so.12
readelf -d /absolute/stage/libcupti_capture.so
ldd -r /absolute/stage/libcupti_capture.so
```

Use absolute `CUPTI_INCLUDE` and `CUPTI_LIB` overrides to select a different
12.9 toolkit location. Package the two shared libraries side by side. The
injection library searches its own directory first for the CUPTI SONAME.
Record and verify the SHA-256 of both files, the source head, runtime image,
native binary, workload and CUDA ordinal-to-UUID order. Keep the toolchain
library and capture evidence in the private handoff. The tracer checks the
runtime CUPTI Activity API version against the header version.

### Verify the sealed library in the exact runtime image

After the next GPU owner clears a CPU slot, use the staged payload directory
as the working directory and the already installed runtime image. This
CPU-only check grants no GPU device access and pulls no image.

```sh
sha256sum -c SHA256SUMS
trace_runtime=sha256:08191631914678879d05f1951e050226d05f172ad5ef955cf669947c552414a7
docker image inspect "$trace_runtime" --format '{{.Id}}'
docker run --pull=never --rm --runtime=runc --network=none --cap-drop=ALL \
  --security-opt=no-new-privileges --memory=192m --memory-swap=192m --cpus=1 \
  --user "$(id -u):$(id -g)" -e NVIDIA_VISIBLE_DEVICES=void \
  --mount "type=bind,src=$PWD,dst=/sealed-trace,readonly" --entrypoint /bin/sh \
  "$trace_runtime" -ec '
    test ! -e /dev/nvidiactl
    linkage=$(timeout -k 2s 15s ldd -r /sealed-trace/libcupti_capture.so 2>&1)
    printf "%s\n" "$linkage"
    printf "%s\n" "$linkage" | grep -F "libcupti.so.12 => /sealed-trace/libcupti.so.12"
    if printf "%s\n" "$linkage" | grep -E "not found|undefined symbol"; then exit 1; fi
  '
```

## Capture interface

The controller owns readiness, process identity, the benchmark and teardown.
For one fresh diagnostic native process, add exactly these three values to
the existing sealed native exec contract.

```text
CUDA_INJECTION64_PATH=/sealed-trace/libcupti_capture.so
SFNX_CUDA_TRACE_DIR=/trace-output
SFNX_CUDA_TRACE_MS=6000
```

Bind the sealed library directory read-only. Bind a fresh output directory
owned by the native UID with mode `0700` at `/trace-output`. Keep every
component of the in-container output path free of symlinks. Budget 128 MiB
for raw activity plus room for controller receipts and offline exports.
The library checks the native executable basename `sfnx` before creating
evidence. The controller supplies the actual guard. Scope the three
profile variables to its exact native exec and verify the executable
hash, mapped library paths and hashes, effective environment and CUDA
ordinal order. Use the existing runtime GPU and driver mounts and the
existing capabilities. Keep the benchmark control and probe processes
trace-off.

1. Use the pinned launch receipt with the actual native PID, start ticks
   and executable identity. Wait for native READY and the ordinary warmup.
   Require the schema-3 header and `armed` record in `cuda.<pid>.jsonl`.
   Match PID and start ticks against the receipt in the same PID namespace.
2. Atomically publish the regular file `start` with mode `0600`, owned by
   the native UID, in the private output directory. Its exact ASCII content
   is `SFNX-CUDA-TRACE/2 start PID START_TICKS\n`. Substitute the decimal
   native PID and start ticks, including the final newline. Stage content
   outside the fresh directory on the same filesystem and rename it into
   place. Wait for `kind=start_ack` in the verified trace. Match its
   `deadline_mono_ns` to the capture budget. Immediately before sending
   the profile request, read `CLOCK_MONOTONIC` in the native time namespace
   and require `published_mono_ns <= now < deadline_mono_ns`. A delayed write
   can make an acknowledgement visible after expiry. Treat that as a missed
   capture interval and skip dispatch. Let the normal request path finish
   if it was dispatched in time.
3. After client DONE and the existing native drain, publish the same form
   of file at `stop`, with `stop` in the body. Keep both markers in place
   until the capture terminal acknowledgement is available. A visible raw
   footer alone does not authorize teardown. The recorder rejects stale,
   unknown, oversized, mistimed or mismatched markers, including a stop
   before start. `ARM_TIMEOUT`, `CAPTURE_TIMEOUT`, `INVALID_MARKER` and
   `SETUP_FAILED` are distinct terminal reasons.

Start with 6 seconds. The budget begins at the first activity enable and
has a 15-second maximum. The analyzer clips display and coverage at that
deadline. The recorder waits at most 15 minutes for start. A CUDA call
already in progress can return after its deadline. Client buffers are
sixteen 1 MiB slots, with at most eight slots held by the asynchronous
writer handoff. CUPTI buffer callbacks use bounded atomic bookkeeping.
The writer owns decoding and file output. Saturation reports dropped
buffers and bytes as well as CUPTI's available drop count. The configured
CUDA device pool is eight 1 MiB buffers per context, with two
preallocated. This is the pool setting. CUDA and CUPTI may allocate other
internal memory.

The raw JSONL hard cap is 128 MiB. The control path waits at most two
seconds for CUPTI disable and forced flush, then up to two seconds for
the writer. The controller waits for the atomically published
`terminal.<pid>.json`. Match its schema, native PID and start ticks,
source, capture ID and trace basename to the raw header and launch
receipt. A `FINALIZED` acknowledgement has the final trace byte count
and follows successful trace descriptor close. A `PARTIAL`
acknowledgement reports the bounded terminal failure. Preserve the
terminal file alongside the raw trace at its original basename.
The recorder remains resident until the process exits and leaves CUDA
synchronization and engine lifecycle to the caller. A stalled driver
or filesystem can prevent terminal evidence from reaching disk.
The outer deadline then governs the parent’s PARTIAL receipt and existing
teardown path. Any loss, truncation or missing expected coverage is partial.

The graph view comes from graph and node IDs on kernel, regular copy,
peer-copy and memset activities, plus runtime/driver calls such as
`cudaGraphLaunch` and capture API calls in the observed interval. These IDs
are local to the native process and describe CUPTI's reported graph
provenance. Zero IDs are shown as unavailable. Captures created before the
interval can replay inside it without an observed creation call. Cross-check
capture totals with native counters and keep the exact binary/source
reference with the evidence. The source paths for solo/batched graph replay,
staged target windows and DSpark capture are `src/engine_common.cu`,
`src/engine_stages.cu` and `src/ds41_block.cu`, respectively.

## Offline analysis

The host directory is the existing overnight harness arm directory with
`native-start.json`, `protocol-events.jsonl`, `phase-events.jsonl` and
`samples.jsonl`. `--case` accepts the harness's `*.analysis.json` for SSE
timings, admission counters and shared CPU service totals. Repeat the flag
for multiple cases. Alternatively, `--sse` takes result records one per
JSONL line with `id`, `started`, `first_content`, `last_content`, and
`ended` in host monotonic seconds. Only selected timing, identity and
numeric fields are exported. Supply the source SHA embedded in the sealed
recorder to `--source`. Compatible analyzer revisions can ship separately.

```sh
python3 tools/trace/correlate.py \
  --capture /evidence/arm/cuda.NATIVE_PID.jsonl --host-dir /evidence/arm \
  --case /evidence/arm/CAPTURE_CASE.analysis.json \
  --run RUN_ID --arm ARM_ID --source TRACE_SOURCE_SHA \
  --device-uuid GPU-UUID-0 --device-uuid GPU-UUID-1 --out /evidence/timeline
```

Supply every expected GPU UUID in verified CUDA ordinal order, including
all six for the DS41 arm. Coverage requires an in-window kernel on each
expected GPU, at least one regular or peer copy, and both runtime and
driver API activity. Additional classes can be required with
`--expect-activity`; optional classes appear in the observed counts.
Whole activities inside the verified interval qualify for coverage.
Clipped events can still appear in the timeline. The summary reports
filtered and clipped counts and missing classes and device ordinals.
Raw recorder lines are capped at 2 KiB before JSON parsing. Only defined
metadata fields enter the health report. Launch receipts, per-case input
and aggregate host inputs also have bounds. Host expansion stops at 16,384 records or 256 request
series. Resource exports are limited to the expected GPU list of up to
eight cards, 2,400 observer samples, 256 observer errors, 128 series and
260,000 points. Unexpected GPU UUIDs and novel resource labels are counted
without creating tracks. Perfetto has up to 512 tracks and the streamed
CSV, JSONL and Perfetto bodies share a 512 MiB output cap. A fixed 256 KiB
trailer budget leaves room for final health and file closure. Expansion
limits report partial evidence with explicit loss metadata.

The new output directory contains `timeline.jsonl`, `timeline.csv`,
`resources.csv`, `perfetto.json`, a summary and standalone waterfall,
GPU, resource and counter SVGs. Each view carries receipt health.
GPU SVG bins show recorded intervals. Duration sums can overlap.
Resource samples are displayed as points with explicit unavailable status
and source resolutions where provided. The host track covers the
observed process span. CUDA coverage is limited to the captured interval.
Per-expert job timings and precise mailbox spans are unavailable.

The recorder configures CUPTI to use nanoseconds from `CLOCK_MONOTONIC`
and verifies system thread IDs. Linux IDs are in the native PID namespace.
The analyzer validates CUPTI against the host clock brackets and uses the
raw monotonic timestamps for clipping and ownership. Wall clock anchors
use `CLOCK_REALTIME` independently.
Segments with detected UTC steps are left unmapped. GPU buffer delivery
order can differ from activity timestamps.

The optional `--frames` JSONL sidecar accepts timed `frame`, `sse`,
`window` and `counter` records. Every row includes `run`, `arm`,
`native_pid`, `native_start_ticks`, and `launch_receipt_sha256` of the
exact `native-start.json` file. Use `monotonic_ns`, optional
`end_monotonic_ns`, and a short opaque `name`. Carry the actual
`request_id`, `lane`, `lane_generation`, `window_id`, `ticket`,
`stage` and `phase` where observed. A shared `window` includes a
`window_id`, an interval and `request_ids`. Supply independently
observed CUPTI `correlation`, `device`, `context` and `stream` to
bind GPU work. The original activity interval must fit one unique
window, with no other overlapping window for that binding. Work with
ambiguous ownership stays unassigned. Reaching the host row cap with a
frame sidecar disables window ownership for the capture, since a dropped
binding may conflict with one that was retained. Precise attribution can use
engine-owner launch and settle records with this tuple. The first
hardware capture can proceed with the existing host evidence.

A `counter` row can include explicit per-pass `accepted_length`,
`committed` and `cycle_ns`. Aggregate accepts and offers come from
framed native completions. The accepted-length histogram uses actual
per-pass samples. Exit 2 returns available evidence with a partial
capture status.

## Measure overhead separately

Use matched fresh processes and the same sealed binary, admission/draft
settings, GPU layout, warmup, request bytes, seeds and output limit. Turn
injection fully off for the control. Use a short request that fits the
entire measured interval in the on arm. Keep the matching process observer
and client instrumentation enabled in both arms. Compare exact target/output
digests, completion tokens and offered/accepted counters before measuring
overhead. A short first pair measures diagnostic cost. Repeat in alternating
order if the assigned lease permits. Keep throughput qualification in
trace-off runs.

For `overhead.py`, supply one JSON receipt per arm. Each has
`workload_sha256`, `native_sha256`, `layout_sha256`, `image_sha256`, a
`collector` of `off` or `cupti_node` and an ordered `lanes` array. Each
lane has `output_sha256`, `completion_tokens`, `accepted`, `offered`,
and client `started_ns`, `first_content_ns`, `last_content_ns`, and
`ended_ns`. Both receipts require `native_drain_complete: true` and
`native_drained_ns` after the client window. Include the on arm's
`native_pid` and `native_start_ticks`.

```sh
python3 tools/trace/overhead.py --off off.json --on on.json \
  --trace-summary /evidence/timeline/summary.json --out /evidence/overhead
```

The comparison reports per-lane TTFT, wall time and streamed throughput,
the mean per-lane rate and common-span aggregate rate. A truncated or lossy
profile exits 2 and cannot be used as a full-request profiler cost
measurement. No diagnostic report is marked performance eligible.
