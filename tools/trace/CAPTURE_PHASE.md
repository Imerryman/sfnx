# Run one private capture phase

The phase uses the reviewed R5 guard, original native session, HTTP client,
frame reader, resource observer and owner handshake. It starts one ordinary
prefill target Model from the existing `184353b` six-card publication with
the R5 `admit-0` control. The parent supplies the lease and its deadlines,
handles candidate GPU assignment, owns production drain and restore, and
handles the root ownership acknowledgment. The helper has no root path or
lease-management commands. It uses the same guarded STOP, QUIT and idle
proof for its own frontend and native process.

## Parent integration

Use the pinned runtime image
`sha256:08191631914678879d05f1951e050226d05f172ad5ef955cf669947c552414a7`,
native UID, and the R5 private cgroup namespace. Set `DS41_GPU_UUIDS`
and `CUDA_VISIBLE_DEVICES` to the verified six-card R5 order and set
`CUDA_DEVICE_ORDER=PCI_BUS_ID`. The phase uses these mounts:

| Destination | Binding |
| --- | --- |
| `/benchmark/<name>` | One exact read-only file bind for each name in `capture_phase.py`'s `R5_FILES`, including `migration-pins.txt`. These are the original R5 files. |
| `/publication` | Read-only R5 native v2 outer publication, including its inner manifests |
| R5 `optimized-ds6` tree path | Read-only sealed tree at its original absolute compiled path |
| R5 model and venv paths, `/matched-baseline` | Existing read-only R5 inputs and retained comparison inputs |
| `/ownership` | Fresh root-owned read-only directory, mode `0755`, for admission and subsequent owner ACK |
| `/trace-runner` | Read-only helper and cleared analyzer from this packet |
| `/sealed-trace` | Read-only cleared `libcupti_capture.so` and `libcupti.so.12` |
| `/evidence` | Fresh writable evidence directory, native UID, mode `0700` |
| `/trace-output` | Writable alias of the same host directory visible as `/evidence/trace-output` |

Keep the `/benchmark` file binds separate, as in R5. The helper checks
each exact mount and digest before importing the R5 code. Provision
`/evidence/trace-output` empty, native UID, mode `0700`. Its evidence
path must remain on the `/evidence` mount so marker publication is an
atomic sibling rename. The helper checks that the trace alias resolves
to the same inode.

### Parent admission receipt

The parent verifies the actual candidate image, mounts, publication
and compute assignment. Obtain the actual six-device CUDA ordinal order
using the reviewed R5 device probe in the candidate’s namespace, with
profiling absent. Let that probe exit, then obtain the R5 all-six-idle
observation. Atomically publish `/ownership/trace-admission.json` as
root UID 0, mode `0644`, after both observations and before invoking the
phase. Populate these fields from the actual candidate and watchdogs:

| Field | Required value |
| --- | --- |
| `schema`, `run`, `arm` | `1`, the phase's run ID, and `"admit-0"` |
| `image`, `native_source` | Actual inspected pinned image ID above and `184353bf63f5728b66dc9a2d4d824c15a34a5f25` |
| `publication_sha256` | SHA-256 of the sealed outer R5 manifest, `a6b31f0da258d6f6be5e99116a4e1c0bf9739c7c7d8e03c14ead5d6ef452ccb9` |
| `native_manifest_sha256` | Actual pinned inner manifest digest for `optimized-ds6` from the outer publication |
| `runner_sha256`, `profiler_libraries` | Digest of the mounted `capture_phase.py` and the object mapping the two exact `/sealed-trace/` file paths to their sealed SHA-256 digests |
| `boot_id`, `namespaces` | Candidate boot ID and the three `readlink /proc/<candidate-init>/ns/{pid,time,cgroup}` strings as keys `pid`, `time`, `cgroup` |
| `cuda_uuid_order` | Actual observed CUDA UUID array in logical ordinal order, equal to the six sealed R5 UUIDs |
| `idle` | The R5 observation object. `idle: true`, `memory` with six `GPU-uuid, 0` rows, and an empty `compute_apps` string. |
| `issued_monotonic_ns` | Monotonic timestamp after the parent’s checks |
| `host_term_monotonic_ns`, `payload_term_monotonic_ns` | Actual absolute TERM times for the armed host and in-container watchdogs in the shared monotonic clock domain |
| `cutoff_monotonic_ns` | Actual independent restore cutoff monotonic time |

The parent retains the original root receipt and owner ACK with the run
evidence. The helper rejects missing, stale or inconsistent admission. It compares
the receipt to its namespace, environment and sealed inputs, reuses R5’s
publication validator and verifies the actual optimized tree contents.
It then re-runs the R5 zero-memory, zero-compute-app check before spawning
the frontend. The receipt stays fresh for at most 60 seconds, including
these checks. The internal frontend entry also verifies its original
parent and the accepted admission digest.

Both TERM times must leave the R5 360-second restore reserve before cutoff.
The earlier TERM time minus six seconds is the teardown deadline. The
teardown deadline minus 60 seconds is the work deadline. Leave at least
900 seconds of work time at frontend spawn for one startup, ownership and
the short request phases, plus the time required for prelaunch proof.
The parent retains its actual watchdogs and restore path.

Run inside the parent-assigned container with the pinned Python:

```sh
python -IB /trace-runner/capture_phase.py run --run "$RUN_ID"
```

The recorder’s requested tracing interval is six seconds with the sealed
15-second ceiling and 128 MiB raw cap. Its terminal wait is at most
11 seconds or the remaining work budget. The request and drain bounds
reuse the loopback client and R5 fence. Reserve evidence space for the raw
trace and use a CPU environment for offline export.

The helper publishes the real R5 readiness challenge at
`/evidence/admit-0/ready.json` after the native READY frame, health and
native fence agree. It records original PID and start ticks, executable
and library bindings, namespace links, ordered card UUIDs and sealed
profile digests. Each profiler map's `device_inode` is a JSON array of
three integers (device major, device minor, inode). The R5 waiter compares
the complete persisted challenge with the in-memory challenge before
checking the parent ACK. `capture-phase.json` records the ownership ACK
outcome separately from recorder finalization and teardown.

Use the existing R5 ownership publisher for attempt
`admit-0`. It validates the host PID and native namespace PID against
the original start ticks, host cgroup, candidate container and GPU
inventory. The phase waits for `/ownership/admit-0.json` and checks
the matched readiness digest before a model request or start marker.
The PID and time namespace checks align the native recorder and
in-container observer. For host-side proc or TID data, the parent should
carry the original host PID, `NSpid` chain and namespace links when joining
records. The helper supplies no per-expert CPU job timings.

The exact three trace variables are added only at the guarded
`StrataEngine` native exec. The reviewed guard checks the complete
expected child environment and refuses automatic restart. The frontend,
observer and helper environment stay clear of injection settings.
Use one collector during this phase. The intended mounts, pins and
marker schema are described in [the recorder contract](README.md#capture-interface).

## Workload and evidence

After the acknowledgment, run the literal R5 96-token prompt three times
with the same 64-token generation cap, seed, lookup policy and
checkpoint disabled. The first request warms the route. The second is
the trace-off control with injection loaded and unarmed. The third is
sent once inside the acknowledged interval if at least 4.5 seconds
remain immediately before dispatch. The same Model stays loaded
through all three cases.

Raw HTTP, SSE, IPC and stderr evidence stays in the private arm
directory. The receipts include request/output and target-token digests,
native counter accounting and monotonic send/drain stamps. The helper
requires zero request-cache reuse and zero expert movement. Prior
lookup and load history still differ across adjacent requests. The
control is labeled `injection_loaded_unarmed`, and the phase does not
qualify as a matched uninstrumented overhead estimate. Keep fully
uninstrumented throughput qualification and DSpark full-model correctness
in their own parent-owned runs.

The helper records STOP after the native drain when the interval is still
open. If a trace was started, it waits for the recorder’s authoritative
terminal acknowledgment or records a partial outcome at the bounded
wait. The phase saves the online receipt digest and its acceptance
time separately from the R5 teardown receipt and completion time.
`RECORDED_AWAITING_COVERAGE` is provisional even when the phase process
exits zero. The parent keeps nonzero exits as diagnostic evidence and
uses its existing restore path.

Export after the phase using the cleared analyzer:

```sh
python -IB /trace-runner/capture_phase.py export /evidence /private-export/timeline
```

The helper selects recorder source
`0d4879e4f672346049018adf31335b922e843e86` for the raw header and uses analyzer
source `33832f1e6253cae70b7cd7158e8d6a6dcdf6b8a3`. Exports include the normal
structured timeline and SVGs along with a request coverage receipt that
checks dispatch through native drain against the observed trace interval.
It records online, teardown and analyzer outcomes separately. Final success
requires the same terminal receipt accepted online before its deadline,
a timely clean R5 teardown, actual CUDA coverage and an enclosed request.
An incomplete or out-of-interval capture returns 2 with the available
evidence. Raw request bodies and model weights stay out of the exports.
