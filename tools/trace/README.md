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

## Capture interface

The controller owns readiness, process identity, the benchmark and teardown.
For one fresh diagnostic native process, add exactly these three values to
the existing sealed native exec contract.

```text
CUDA_INJECTION64_PATH=/sealed-trace/libcupti_capture.so
SFNX_CUDA_TRACE_DIR=/trace-output
SFNX_CUDA_TRACE_MS=6000
```

Bind the sealed library directory read-only into the existing runtime
container. Bind a fresh private writable output directory owned by the
native UID, with space for 128 MiB of trace plus downstream exports. The
native process and controller need a matching view of the output directory
and clock. Use the normal runtime GPU and driver mounts and the existing
runtime capabilities. No new perf, ptrace, GPU counter, seccomp or privilege
settings are expected. Do not add `LD_PRELOAD` or change `LD_LIBRARY_PATH`.
Use the stock guarded native exec and compare the exact resolved environment
and actual native process as usual. Check the two file hashes against the
manifest and confirm the native PID maps the sealed binaries.

1. Wait for native READY and complete the ordinary warmup for this arm.
   Require the `armed` record in `cuda.<pid>.jsonl`. Verify header PID
   and Linux process start ticks against the actual native launch receipt in
   the same PID namespace. Use a fresh output directory for every process.
2. Create the empty regular file `start.<pid>` as the native UID. Wait for
   the clock record with `point=start` before dispatching the capture request.
   Failed setup finishes with a footer and never acknowledges a start.
3. Let the normal request path complete. Create the empty file `stop.<pid>`
   after client DONE and the ordinary native drain. If the recorder reaches
   its duration or byte cap first, the harness still owns the request,
   error handling and process lifecycle. Collect the footer before ordinary
   teardown. A missing footer, cap, parse error, invalid clock, unsupported
   kind or reported loss makes the capture partial.

Start with 6 seconds, with 15 seconds the in-process limit. The recorder
waits at most 15 minutes for the marker and does not collect activity during
cold load. CUDA-side buffer settings are 1 MiB per device buffer, two
preallocated buffers and eight buffers per context. There are at most
sixteen 1 MiB client buffers per process. The raw JSONL has a hard 128 MiB
file cap including space for footer data. Reported losses include CUPTI
drop counts, exhausted client buffers, forced-flush incomplete records,
invalid buffers, unknown record types and events discarded at the byte cap.
CUPTI disable and final flush are synchronous host operations. The recorder
does not call a CUDA synchronization API or signal the engine. The outer
lease remains responsible for its deadline if a driver call stalls.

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
numeric fields are exported.

```sh
python3 tools/trace/correlate.py \
  --capture /evidence/arm/cuda.NATIVE_PID.jsonl --host-dir /evidence/arm \
  --case /evidence/arm/CAPTURE_CASE.analysis.json \
  --run RUN_ID --arm ARM_ID --source TRACE_SOURCE_SHA --out /evidence/timeline
```

Repeat `--device-uuid` for each GPU in verified CUDA ordinal order to join
NVML and CUPTI device labels. The script writes a new output directory with
`timeline.jsonl`, `timeline.csv`, `resources.csv`, `perfetto.json`, a
summary and standalone waterfall, GPU, resource and counter SVGs. GPU SVG
bins show the presence of recorded activity. Duration sums can overlap.
CPU expert job timings, precise mailbox spans and unsampled or unsupported
resource metrics are unavailable. Request and phase tracks use the same
host monotonic time axis as activity. Start, periodic and stop CUPTI clocks
are bracketed around host monotonic reads. UTC uses separate bracketed
realtime reads and is unavailable across a detected realtime step. Preserve
the anchors and reported bracket width in comparisons. Exit 2 indicates
a partial activity capture; the available evidence is still exported.

An optional `--frames` JSONL sidecar can provide existing timed `frame`,
`sse`, `window` and `counter` records. It uses `native_pid`,
`monotonic_ns`, optional `end_monotonic_ns`, and a short opaque `name`.
Carry the actual `request_id`, `lane`, `lane_generation`, `window_id`,
`ticket`, `stage` and `phase` where observed. A shared `window` has a
`window_id`, an interval and a `request_ids` list. To bind GPU activity
to a window, supply its independently observed CUPTI `correlation`,
`device`, `context` and `stream`. The analyzer joins only a unique binding
that contains the activity. Host traffic overlap by itself leaves GPU
ownership unset. A `counter` can include explicit per-pass
`accepted_length`, `committed` and `cycle_ns`. Aggregate accepts/offers are
available from framed completions, while the histogram requires actual
per-pass samples. If deeper attribution is required, the engine owner can
export the existing window/ticket boundary and membership at launch/settle
with the correlation tuple. No native changes are needed for the first
capture.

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
`ended_ns`. Include the on arm's `native_pid` and `native_start_ticks`.

```sh
python3 tools/trace/overhead.py --off off.json --on on.json \
  --trace-summary /evidence/timeline/summary.json --out /evidence/overhead
```

The comparison reports per-lane TTFT, wall time and streamed throughput,
the mean per-lane rate and common-span aggregate rate. A truncated or lossy
profile exits 2 and cannot be used as a full-request profiler cost
measurement. No diagnostic report is marked performance eligible.
