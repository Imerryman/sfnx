# DS41 CPU expert service timing

Set `FNX_DS41_CPU_TRACE_CALLS=N` before loading a DS41 CPU-pool Model, with
`1 <= N <= 4096`. The default is 0. Both stage mailboxes share one CPU
service and one buffer holding the most recent N successful nonempty calls.
The reports use the existing tier output on stderr after a lab run or at a
serving completion boundary. Reports can include warmup, prefill, and decode.
Serving deltas describe the shared pool between reports and can cover several
slots or windows.

During `lanes_decode_sequence`, each successful arm emits a cumulative
snapshot of its current mailbox service epoch and Engine after the arm drains.
The CPU report can include activity before the timed decode. Admission
totals cover the loaded Model and may include earlier arms. The arm marker
identifies these scopes. The trace report time is outside the arm's decode
and Engine teardown times.

Each versioned line has space-delimited `key=value` fields. Times are
nonnegative elapsed intervals. CPU times use `std::chrono::steady_clock`
and print decimal microseconds with three places.

| Line | Fields and scope |
| --- | --- |
| `ds41_cpu_pool_v1` | `epoch` identifies the mailbox service lifetime within a loaded Model. The successful dispatch indices in the requested interval span `[begin,end)`. `retained` is the number printed and `omitted` the number overwritten in that interval. `answered` counts successful mailbox replies, including an empty host request if any. `aborted` counts host refusal or abort replies. Their sum counts host-handled publications. The GPU handles all-resident calls locally. `cold_entries`, `expert_rows` and `mailbox_us` cover all successful replies in the interval, including overwritten records. `queue_us=unavailable` indicates the absence of a host-clock timestamp at publication. |
| `ds41_cpu_pool_call_v1` | A retained record belongs to the preceding CPU header. Identity consists of `index`, zero-based `stage`, `seq`, physical mailbox `slot` and model `layer`. DS41 uses `seq = window_tag * 64 + layer` and `slot = seq % 64`. `width` is the descriptor's target row count. The mailbox describes target rows across lanes and drafts. Lane count, scheduler slot, and prefill/decode phase require external context. |
| `ds41_cpu_pool_gpu_v1` | Existing per-stage device counters. `calls` counts routed MoE layer invocations and `cold_picks` counts cold expert-row selections. `pending` counts cold calls whose first response poll found the mailbox pending. `poll_ns` sums the stage lead wait kernel's block-0 intervals measured with the device's `%globaltimer`. It includes initial response loads, successful and failed waits, and a small interval when the first response load is already terminal. It ends before the reduction of the CPU partials. The lifetime is the current Engine or, for deltas, since the previous tier delta read. |

`cold_entries` counts distinct cold experts per request. `expert_rows` is
the sum of rows across those experts. `jobs` counts worker tickets across
all NUMA parts, including prep, gate/up and down. `dispatch_us` spans the
pool's worker dispatch through completion of every part, after batch planning.
`mailbox_us` spans the host service handler through response publication
and includes mailbox copy, validation and planning. For a mean dispatch
duration over retained records, divide their sum by `retained`. For the
mean mailbox duration over the report interval, divide aggregate
`mailbox_us` by `answered`. An empty denominator has no mean.
`poll_ns` covers more polls than `pending` counts. The report has no
count of all timed cold polls for a mean. A failed tier report leaves the
previous successful delta baselines available for a retry.

GPU polling can overlap work on another stage. Its aggregate and the CPU
durations have separate clock domains and scopes. Summing them or
subtracting one from the other cannot give pipeline critical-path time
or publication-to-dispatch delay. A host can miss an overwritten publication
it never polled, so losses in `omitted` count only overwritten trace records
for completed dispatches.

The trace reuses the pool's and mailbox service's existing clock reads. It
adds one bounded record per successful dispatch and takes the existing
stats lock just before response publication when enabled, so a report
after a drained workload sees the recorded reply. The ring holds at most
192 KiB on x86-64. It is allocated at service startup and copied and
formatted at report time. The existing device readback also carries the
stage totals when tracing is enabled. Use a quiescent report boundary for
matched CPU and GPU intervals. A mailbox restart drops the old ring and
increments `epoch`, which scopes tag reuse. Record any restart, omitted
calls and trace-on overhead when interpreting native results.

## Prefill and verification phase timing

Set `FNX_DS41_PHASE_TIMING=1` alongside `FNX_DS41_CPU_TRACE_CALLS=1..4096`
and the DS41 CPU pool. This lab diagnostic applies to `lanes_decode` and
`lanes_decode_sequence`. It defaults to 0. The phase report uses the completed
prefill windows and the existing end-of-run drain as counter boundaries.
The existing cumulative tier reports still provide the current Engine's
GPU totals, the current service epoch's CPU totals and the Model's
cumulative admission activity.

Verification timing covers the target rows window in synchronous and grouped
decode. It separates host launch, settlement and time between those calls.
A grouped ticket can wait while the host processes other tickets. Settlement
can submit later stages and wait for results. Capture misses have their own
totals. Device intervals come from the existing per-card work-stream events,
from before uploads through result and error downloads. They include in-stream
waits and use the longest card interval on each stage for each window. Stage
intervals can overlap. CPU mailbox time, GPU poll time and the device intervals
describe different observations and cannot be combined into a critical-path
partition. Publication-to-service queue delay and active kernel-only time
are unavailable.

A `ds41_phase_v1` block belongs to one Engine, with a one-based run or
sequence arm ordinal. `ds41_phase_cpu_v1` gives service counters over each
phase and trace retention at its closing boundary. `retention=zero` denotes
an empty successful-dispatch range. `retention=overwritten` identifies loss
of call records while the cumulative mailbox counters still cover the
interval. `status=epoch_changed` or `status=counter_overflow` leaves the
affected deltas unavailable. `ds41_phase_gpu_v1` reports the Engine's
per-stage routing, cold picks and poll deltas. Phase snapshots leave
the legacy tier report baselines untouched. `ds41_phase_end_v1` closes the block.

`ds41_verify_host_v1` reports host-clock microseconds. `submit_us` includes
host preparation and the first launch. `ticket_gap_us` spans launch return
to finish entry for staged paths. `settle_us` includes both
`later_submit_us` (the scheduler's due-stage submissions) and
`completion_us` (the existing completion waits and event reads).
`capture_us` is inside submission. The two graph buckets count windows
and verified rows, including their anchors. `ds41_verify_device_v1`
reports sums of per-window stage stream spans in device-clock milliseconds.
On the serial single-stage path, input uploads can precede a cold capture,
so the corresponding event span can include a host submission gap.
